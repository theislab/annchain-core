"""Steps: functions that declare the fields they read and write.

.. code-block:: python

    @step("scanpy:pca", reads={"adata": ["use"]}, writes={"adata": ["out"]})
    def pca(adata: ad.AnnData, *, use, out, n_comps: int = 50):
        "PCA of ``use`` into ``out``."
        adata.obsm[out[1]] = sc.pp.pca(adata.X, n_comps=n_comps)

A step's positional parameters are its data inputs, typed by their annotations; its keyword-only parameters are its
parameters, and one annotated :class:`~annchain.OutputPath` is a path it writes. ``reads`` and ``writes`` list per input
the fields it reads and adds; ``outputs`` are new objects: a class, ``(class, fields)``, or
:class:`~annchain.fields.same_fields_as` an input, alone or after a class. A field list holds parameter names (the value is a field, ``None``
for none, or for a parameter annotated ``list[Field]`` several), literal fields formatted with the parameters
(``["varm", "{out[1]}"]``), or ``ALL_FIELDS``.
"""

from __future__ import annotations

import functools
import inspect
import sys
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import NoneType, UnionType
from typing import Any, TypedDict

from annchain._types import FORMS, OutputPath, RegisteredType, load_entry_points, type_of
from annchain.fields import ALL_FIELDS, Field, ReadOnlyFieldHandler, same_fields_as
from annchain.fields.utils import EVERY_MEMBER, fields_under, format_field

STEPS: dict[str, Step] = {}


def _signature(fn: Callable) -> inspect.Signature:
    """``fn``'s signature without evaluating its annotations (which Python 3.14 defers)."""
    if sys.version_info >= (3, 14):
        return inspect.signature(fn, annotation_format=inspect.Format.FORWARDREF)  # type: ignore[call-arg,attr-defined]
    return inspect.signature(fn)


@dataclass(eq=False)
class Step:
    """A registered step; calling it runs it on in-memory values, as a plan of this one step."""

    name: str
    fn: Callable
    input_names: tuple[str, ...]
    reads: dict[str, Any]
    writes: dict[str, Any]
    outputs: dict[str, tuple[Any, Any]]
    validate_params: Callable[[dict[str, Any]], None] | None = None
    check: Check | None = None

    @functools.cached_property
    def _hints(self) -> dict[str, Any]:
        """The annotations, evaluated when the step is first checked, so they may name types imported later."""
        try:
            return typing.get_type_hints(self.fn)
        except Exception as e:
            raise TypeError(f"step {self.name!r}: cannot evaluate its annotations: {e}") from e

    @functools.cached_property
    def inputs(self) -> dict[str, Any]:
        """Input name -> its type, from the annotations; checked against ``reads``, ``writes`` and ``outputs``."""
        out = {}
        for n in self.input_names:
            if n not in self._hints:
                raise TypeError(f"step {self.name!r}: {n!r} is a data input, so a positional parameter with a type")
            out[n] = self._hints[n]
        for what, given in (("reads", self.reads), ("writes", self.writes)):
            for n in given:
                if type_of(out[n]).handler is None:
                    raise TypeError(
                        f"step {self.name!r}: {what} names {n!r}, but {type_of(out[n]).name} has no registered "
                        "fields; is the package that registers it installed?"
                    )
        if read_only := [n for n in self.writes if not hasattr(type_of(out[n]).handler, "put")]:
            raise TypeError(
                f"step {self.name!r}: writes names {read_only}, whose types are read-only; files are written with an "
                "OutputPath"
            )
        for o, (cls, e) in self.outputs.items():
            if isinstance(e, same_fields_as):
                if (source := type_of(out[e.name])).handler is None:
                    raise TypeError(
                        f"step {self.name!r}: new output {o!r} is same_fields_as({e.name!r}), but {source.name} has "
                        "no fields; give (class, [ALL_FIELDS]) for fields known once the step runs"
                    )
                continue
            if type_of(cls).handler is not None and e is None:
                raise TypeError(f"step {self.name!r}: new output {o!r} is a {type_of(cls).name}; give (class, fields)")
            if type_of(cls).handler is None and e is not None:
                raise TypeError(f"step {self.name!r}: new output {o!r} is a {type_of(cls).name}, which has no fields")
        return out

    def bind(self, params: Mapping[str, Any] | None = None) -> BoundStepJSON:
        """The step bound to ``params``, as plain data: its parameters, reads, writes and outputs.

        Raises as a plan would on parameters it refuses.
        """
        return bind(self, params or {}).to_json()

    @functools.cached_property
    def targets(self) -> tuple[str, ...]:
        """Parameters annotated :class:`~annchain.OutputPath`: paths the step writes."""
        return tuple(p.name for p in self._params if self._annotation(p.name) is OutputPath)

    @functools.cached_property
    def typed_as_fields(self) -> tuple[str, ...]:
        """Parameters annotated ``list[Field]``: parsed as fields of the fielded input, read or written or not."""
        return tuple(
            p.name
            for p in self._params
            if typing.get_origin(a := self._annotation(p.name)) is list and typing.get_args(a) == (tuple,)
        )

    @functools.cached_property
    def lists(self) -> tuple[str, ...]:
        """Parameters annotated ``list[...]`` or ``tuple[...]``: several fields."""
        return tuple(p.name for p in self._params if typing.get_origin(self._annotation(p.name)) in (list, tuple))

    def _annotation(self, name: str) -> Any:
        """A parameter's annotation, ``X | None`` as ``X``."""
        a = self._hints.get(name)
        if typing.get_origin(a) in (typing.Union, UnionType) and NoneType in (args := typing.get_args(a)):
            rest = [x for x in args if x is not NoneType]
            return rest[0] if len(rest) == 1 else a
        return a

    @functools.cached_property
    def _params(self) -> list[inspect.Parameter]:
        """The keyword-only parameters."""
        return [p for p in _signature(self.fn).parameters.values() if p.kind is p.KEYWORD_ONLY]

    def __call__(self, *args, **kwargs):
        from annchain._plan import Plan, PlanStep

        if len(args) > len(self.input_names):
            raise TypeError(
                f"{self.name} takes the inputs {list(self.input_names)} positionally, got {len(args)} arguments"
            )
        values = dict(zip(self.input_names, args, strict=False))
        values |= {k: kwargs.pop(k) for k in list(kwargs) if k in self.input_names}
        if missing := [n for n in self.input_names if n not in values]:
            raise TypeError(f"{self.name} needs the inputs {missing}")
        state = Plan(values, [PlanStep(self, inputs={n: n for n in values}, params=kwargs)]).run()
        new = {o: state[o] for o in self.outputs}
        return None if not new else next(iter(new.values())) if len(new) == 1 else new


Check = Callable[[dict[str, Any], dict[str, dict[Field, Any]]], Mapping[str, Mapping[Field, Any]] | None]
"""``check(params, inputs)``: see :func:`step`."""


def step(
    name: str,
    *,
    reads: Mapping[str, Any] | None = None,
    writes: Mapping[str, Any] | None = None,
    outputs: Mapping[str, Any] | None = None,
    validate_params: Callable[[dict[str, Any]], None] | None = None,
    check: Check | None = None,
) -> Callable[[Callable], Step]:
    """Declare and register a step; see the module docs. The function's body is what runs.

    ``validate_params`` gets the bound parameters and raises on a bad combination, so the planner reports it before any
    data is read.

    ``check`` gets the bound parameters and the forms of the fields the step reads, ``{input: {field: forms}}`` (forms
    ``None`` while unknown; of a path input, how its files hold each field). It raises to refuse them, and returns the
    forms of what the step writes, ``{input or new output: {field: forms}}``, or nothing, so later checks see them. The
    planner calls it once every input is bound, and the engine again on the values. A step without one takes and makes
    any form.
    """
    if ":" not in name:
        raise ValueError(f"step {name!r}: use a namespaced name, such as 'annchain:select'")

    def register(fn: Callable) -> Step:
        params = _signature(fn).parameters.values()
        names = tuple(p.name for p in params if p.kind is not p.KEYWORD_ONLY)
        keywords = {p.name for p in params if p.kind is p.KEYWORD_ONLY}
        if reserved := sorted({p.name for p in params} & {"step", "inputs", "outputs"}):
            raise TypeError(f"step {name!r}: {reserved} name what a plan step binds; call the parameters otherwise")
        for what, given in (("reads", reads), ("writes", writes)):
            if extra := set(given or {}) - set(names):
                raise TypeError(f"step {name!r}: {what} names {sorted(extra)}, which are not inputs")
            for entries in (given or {}).values():
                _check_entries(entries, keywords, f"step {name!r}: {what}")
        outs = {}
        for o, d in (outputs or {}).items():
            if o in names:
                raise TypeError(f"step {name!r}: output {o!r} is an input; add fields to an input with writes=")
            outs[o] = d if isinstance(d, tuple) else (None, d) if isinstance(d, same_fields_as) else (d, None)
            if isinstance(e := outs[o][1], same_fields_as):
                if e.name not in names:
                    raise TypeError(f"step {name!r}: output {o!r} is same_fields_as({e.name!r}), which is not an input")
            elif e is not None:
                _check_entries(e, keywords, f"step {name!r}: output {o!r}")
        if name in STEPS:  # a name is a key: running its definition again is refused too
            old = STEPS[name].fn
            raise ValueError(f"step {name!r} is already registered by {old.__module__}.{old.__qualname__}")
        s = Step(name, fn, names, dict(reads or {}), dict(writes or {}), outs, validate_params, check)
        functools.update_wrapper(s, fn)  # type: ignore[arg-type]
        STEPS[name] = s
        return s

    return register


def _check_entries(entries: Any, keywords: set[str], where: str) -> None:
    for e in [entries] if entries == ALL_FIELDS or isinstance(entries, str) else entries:
        if not isinstance(e, str | list | tuple):
            raise TypeError(f"{where} names fields by parameter names, template lists or ALL_FIELDS, not {e!r}")
        if isinstance(e, str) and e not in keywords:
            raise TypeError(f"{where} names {e!r}, which is not a parameter")


class BoundOutputJSON(TypedDict):
    """A new output in a :class:`BoundStepJSON`."""

    type: str
    """The registered type's name."""
    fields: list[list[Any]] | dict[str, str] | None
    """Its fields as JSON lists, ``{"same_fields_as": input}``, or ``None`` for a type without fields."""


class BoundStepJSON(TypedDict):
    """A step bound to its parameters, as plain data: what :meth:`Step.bind` and the plans' ``check`` return."""

    step: str
    """The step's name."""
    params: dict[str, Any]
    """Every parameter, defaults included, as a plan file holds it."""
    reads: dict[str, list[list[Any]]]
    """Input -> the fields it reads, as JSON lists."""
    writes: dict[str, list[list[Any]]]
    """Input -> the fields it writes in place, as JSON lists."""
    outputs: dict[str, BoundOutputJSON]
    """New output -> its type and fields."""


@dataclass(frozen=True)
class BoundStep:
    """A step bound to its parameters.

    ``params`` are filled in, field parameters parsed and targets as paths; ``reads`` / ``writes`` per input the fields
    it reads and adds; ``outputs`` per new output its class and fields (``None`` for an opaque one, or a
    :class:`~annchain.fields.same_fields_as`); ``produces`` the forms its ``check`` gives per field.
    """

    step: Step
    params: dict[str, Any]
    reads: dict[str, tuple[Field, ...]]
    writes: dict[str, tuple[Field, ...]]
    outputs: dict[str, tuple[Any, Any]]
    overwrite_targets: frozenset[str] = frozenset()
    """The targets whose existing path is removed just before the step runs."""
    produces: dict[str, dict[Field, tuple[str, ...]]] = field(default_factory=dict)
    """Empty until :meth:`with_input_forms` runs the step's ``check``."""

    def with_input_forms(self, inputs: Mapping[str, Mapping[Field, Any]]) -> BoundStep:
        """The step checked on inputs of these forms (input -> field -> forms, ``None`` unknown), with what it makes.

        Of a path input, each field's element instead, such as how it is stored: files have no forms.
        """
        if self.step.check is None:
            return self
        made = self.step.check(self.params, {n: fields_under(have, self.reads[n]) for n, have in inputs.items()})
        if not isinstance(made := made or {}, Mapping) or not all(isinstance(fs, Mapping) for fs in made.values()):
            raise TypeError(f"check returns {{input or new output: {{field: forms}}}}, got {made!r}")
        if extra := set(made) - {*self.writes, *self.outputs}:
            raise ValueError(f"check gives forms of {sorted(extra)}, which the step does not write")
        return replace(
            self,
            produces={
                o: {f: _form_ids(ids, f"check: {o}{format_field(f)}") for f, ids in fs.items()}
                for o, fs in made.items()
            },
        )

    @property
    def name(self) -> str:
        return self.step.name

    @property
    def targets(self) -> dict[str, Path]:
        return {k: self.params[k] for k in self.step.targets if self.params[k] is not None}

    def to_json(self) -> BoundStepJSON:
        fields = lambda fs: (
            {"same_fields_as": fs.name} if isinstance(fs, same_fields_as) else None if fs is None else _plain(fs)
        )
        return {
            "step": self.name,
            "params": {
                k: {"path": _plain(v), "overwrite": True} if k in self.overwrite_targets else _plain(v)
                for k, v in self.params.items()
            },
            "reads": {k: _plain(v) for k, v in self.reads.items()},
            "writes": {k: _plain(v) for k, v in self.writes.items()},
            "outputs": {k: {"type": type_of(cls).name, "fields": fields(fs)} for k, (cls, fs) in self.outputs.items()},
        }


def _target(v: Any) -> tuple[Any, bool]:
    """A target as given (a path, an :class:`OutputPath` or ``{path:, overwrite:}``): its path and ``overwrite``."""
    if isinstance(v, Mapping):
        if "path" not in v or set(v) - {"path", "overwrite"}:
            raise ValueError(f"a target is a path or {{path:, overwrite:}}, got {dict(v)!r}")
        if not isinstance(overwrite := v.get("overwrite", False), bool):
            raise TypeError(f"a target's overwrite is true or false, got {overwrite!r}")
        return v["path"], overwrite
    return v, isinstance(v, OutputPath) and v.overwrite


def _path(p: str | Path | OutputPath, folder: str | Path | None) -> Path:
    """``p`` as an absolute path, a relative one taken relative to ``folder`` (else the working directory)."""
    p = p.path if isinstance(p, OutputPath) else Path(p)
    return (p if folder is None or p.is_absolute() else Path(folder) / p).resolve()


def _form_ids(ids: Any, where: str) -> tuple[str, ...]:
    ids = (ids,) if isinstance(ids, str) else ids
    if not isinstance(ids, tuple | list) or not ids or any(not isinstance(i, str) for i in ids):
        raise TypeError(f"{where} must be one or more form IDs")
    if unknown := set(ids) - FORMS.keys():
        raise ValueError(f"{where}: unknown form IDs {sorted(unknown)}")
    return tuple(ids)


def bind(step: str | Step, params: Mapping[str, Any], *, folder: str | Path | None = None) -> BoundStep:
    """Bind ``step`` to ``params``; unknown or missing parameters raise.

    Output paths are relative to ``folder``.
    """
    s = get_step(step)
    sig = s._params
    if unknown := set(params) - {p.name for p in sig}:
        raise TypeError(f"{s.name} takes no parameter {sorted(unknown)}; it takes {[p.name for p in sig]}")
    if missing := [p.name for p in sig if p.default is p.empty and p.name not in params]:
        raise TypeError(f"{s.name} needs the parameters {missing}")
    params = {**{p.name: p.default for p in sig if p.default is not p.empty}, **params}

    entries: list[tuple[Any, ReadOnlyFieldHandler | None]] = [
        (e, type_of(s.inputs[n]).handler) for n, e in (*s.reads.items(), *s.writes.items())
    ]
    entries += [
        (e, type_of(cls).handler)
        for cls, e in s.outputs.values()
        if e is not None and not isinstance(e, same_fields_as)
    ]
    entries = [([e] if e == ALL_FIELDS or isinstance(e, str) else e, fs) for e, fs in entries]
    parsers: dict[str, ReadOnlyFieldHandler] = {}
    for e, fs in ((e, fs) for es, fs in entries for e in es if isinstance(e, str) and fs is not None):
        if parsers.setdefault(e, fs) is not fs:
            raise TypeError(f"{s.name}: {e} names fields of two types; give each its own parameter")
    fielded = list(dict.fromkeys(h for a in s.inputs.values() if (h := type_of(a).handler) is not None))
    for k in (k for k in s.typed_as_fields if k not in parsers):
        if len(fielded) != 1:
            raise TypeError(f"{s.name}: {k} is typed as fields, of inputs of two types; list it in reads or writes")
        parsers[k] = fielded[0]
    by_param: dict[str, list[Field]] = {}
    for k, fs in parsers.items():
        v = params[k]
        if k in s.lists and v is not None and not isinstance(v, list | tuple):
            raise TypeError(f"{s.name}: {k} is a list of fields, got {v!r}")
        by_param[k] = [] if v is None else [fs.parse(f) for f in v] if k in s.lists else [fs.parse(v)]
        member = [f[1:] if len(f) > 0 and f[0] is EVERY_MEMBER else f for f in by_param[k]]  # members are not named
        params[k] = None if v is None else tuple(member) if k in s.lists else member[0]
    overwrite_targets = set()
    for k in s.targets:
        if params[k] is not None:
            path, overwrite = _target(params[k])
            params[k] = _path(path, folder)
            if overwrite:
                overwrite_targets.add(k)
    if s.validate_params is not None:  # before fields are formatted with the parameters
        s.validate_params(params)

    def resolve(entries: Any, fs: Any) -> tuple[Field, ...]:
        out: list[Field] = []
        for e in [entries] if entries == ALL_FIELDS or isinstance(entries, str) else entries:
            if e == ALL_FIELDS:
                out.append(ALL_FIELDS)
            elif isinstance(e, str):
                out += by_param[e]
            else:
                out.append(fs.parse([k.format(**params) if isinstance(k, str) else k for k in e]))
        return tuple(dict.fromkeys(out))

    types: dict[str, RegisteredType] = {n: type_of(a) for n, a in s.inputs.items()}
    reads = {
        n: resolve(s.reads.get(n, ALL_FIELDS), t.handler) if t.handler is not None else (ALL_FIELDS,)
        for n, t in types.items()
    }
    writes = {n: resolve(e, types[n].handler) for n, e in s.writes.items()}
    new = {
        o: (s.inputs[e.name] if cls is None else cls, e)
        if isinstance(e, same_fields_as)
        else (cls, e if e is None else resolve(e, type_of(cls).handler))
        for o, (cls, e) in s.outputs.items()
    }
    return BoundStep(s, params, reads, writes, new, frozenset(overwrite_targets))


def get_step(name_or_step: str | Step) -> Step:
    """A registered step by name (loading the ``annchain.steps`` entry points), or a step itself."""
    if isinstance(name_or_step, Step):
        return name_or_step
    if callable(name_or_step):
        raise TypeError(f"{name_or_step!r} is not declared with @annchain.step")
    if name_or_step not in STEPS:
        load_entry_points("annchain.steps")  # an entry point may register any steps, whatever its name
    if name_or_step not in STEPS:
        raise KeyError(f"no step {name_or_step!r}; installed: {sorted(STEPS)}")
    return STEPS[name_or_step]


def installed_steps() -> list[str]:
    """The names of every registered step, the ``annchain.steps`` entry points loaded."""
    load_entry_points("annchain.steps")
    return sorted(STEPS)


def _plain(v: Any) -> Any:
    """A parameter as YAML holds it: tuples as lists, paths as strings, every member of a collection as ``*``."""
    if v is EVERY_MEMBER:
        return "*"
    if isinstance(v, list | tuple):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, Path):
        return str(v)
    if hasattr(v, "tolist"):  # numpy scalars and arrays
        return _plain(v.tolist())
    if v is None or isinstance(v, str | int | float | bool):
        return v
    raise ValueError(f"{v!r} cannot be written to a plan file")
