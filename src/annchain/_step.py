"""Steps: functions that declare the fields they read and write.

.. code-block:: python

    @step("scanpy:pca", reads={"adata": ["use"]}, writes={"adata": ["out"]})
    def pca(adata: ad.AnnData, *, use, out, n_comps: int = 50):
        "PCA of ``use`` into ``out``."
        adata.obsm[out[1]] = sc.pp.pca(adata.X, n_comps=n_comps)

A step's positional parameters are its data inputs, typed by their annotations; its keyword-only parameters are its
parameters, and one annotated :class:`~annchain.OutputPath` is a path it writes. ``reads`` and ``writes`` list per input
the fields it reads and adds, and ``reads_all`` the inputs it reads whole (the fields ``reads`` names must still be
there); an input in neither is read whole. ``outputs`` are new objects: a class (a class made of fields: its fields are
known once the step runs), ``(class, fields)``, or :class:`~annchain.fields.SameFieldsAs` an input, alone or after a
class. A field list holds parameter names and literal fields formatted with the parameters (``["varm", "{out[1]}"]``).
A field parameter is annotated with its type's field classes, alone, ``| None`` or ``list[...]`` (``list[tuple]`` for a
type whose fields are tuple paths). Its value is a field, ``None`` for none, or for a list a list of fields; for
``list[...] | None``, ``None`` is every field.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import sys
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import NoneType, UnionType
from typing import Any, TypedDict

from annchain._types import Field, OutputPath, load_entry_points, parse_path, path_of, type_of
from annchain.fields import ReadOnlyFieldHandler, SameFieldsAs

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
    validate_params: Callable[..., None] | None = None
    reads_all: frozenset[str] = frozenset()

    @functools.cached_property
    def _hints(self) -> dict[str, Any]:
        """The annotations, evaluated when the step is first checked, so they may name types imported later."""
        try:
            return typing.get_type_hints(self.fn)
        except Exception as e:
            raise TypeError(f"step {self.name!r}: cannot evaluate its annotations: {e}") from e

    @functools.cached_property
    def collections(self) -> frozenset[str]:
        """Inputs annotated ``dict[str, T]``: several objects of type ``T``, each a member, named in the plan."""
        return frozenset(n for n in self.input_names if _member(self._hints.get(n)) is not None)

    @functools.cached_property
    def inputs(self) -> dict[str, Any]:
        """Input name -> its type (of each member, for a collection), from the annotations.

        Checked against ``reads``, ``writes`` and ``outputs``.
        """
        out = {}
        for n in self.input_names:
            if n not in self._hints:
                raise TypeError(f"step {self.name!r}: {n!r} is a data input, so a positional parameter with a type")
            out[n] = _member(self._hints[n]) or self._hints[n]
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
            if isinstance(e, SameFieldsAs):
                if e.name in self.collections:
                    raise TypeError(
                        f"step {self.name!r}: new output {o!r} is SameFieldsAs({e.name!r}), of several objects"
                    )
                if e.drop is not None and (
                    e.drop not in self.typed_as_fields or e.drop not in self.lists or e.drop in self.nullable
                ):
                    raise TypeError(
                        f"step {self.name!r}: new output {o!r} drops {e.drop!r}, which is not a list field parameter "
                        "(without None)"
                    )
                if (source := type_of(out[e.name])).handler is None:
                    raise TypeError(
                        f"step {self.name!r}: new output {o!r} is SameFieldsAs({e.name!r}), but {source.name} has "
                        "no fields; give the class alone for fields known once the step runs"
                    )
                continue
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
        """Field parameters by their annotation, read or written or not.

        Annotated with the field classes of a fielded input's handler (alone, ``| None`` or ``list[...]``), or
        ``list[tuple]`` for a type whose fields are tuple paths.
        """
        return tuple(
            p.name
            for p in self._params
            if p.name in self.field_handlers
            or (typing.get_origin(a := self._annotation(p.name)) is list and typing.get_args(a) == (tuple,))
        )

    @functools.cached_property
    def field_handlers(self) -> dict[str, ReadOnlyFieldHandler | None]:
        """Parameter -> the handler whose ``field_types`` its annotation names; ``None`` if several handlers' do."""
        handlers = {
            h: tuple(getattr(h, "field_types", ()))
            for n in self.input_names
            if (h := type_of(_member(a := self._hints.get(n)) or a).handler) is not None
        }
        out: dict[str, ReadOnlyFieldHandler | None] = {}
        for p in self._params:
            if not (classes := _field_classes(self._annotation(p.name))):
                continue
            if found := [h for h, types in handlers.items() if types and all(issubclass(c, types) for c in classes)]:
                out[p.name] = found[0] if len(found) == 1 else None
        return out

    @functools.cached_property
    def lists(self) -> tuple[str, ...]:
        """Parameters annotated ``list[...]`` or ``tuple[...]``: several fields."""
        return tuple(p.name for p in self._params if typing.get_origin(self._annotation(p.name)) in (list, tuple))

    @functools.cached_property
    def nullable(self) -> tuple[str, ...]:
        """Parameters annotated ``X | None``."""
        return tuple(
            p.name
            for p in self._params
            if typing.get_origin(a := self._hints.get(p.name)) in (typing.Union, UnionType)
            and NoneType in typing.get_args(a)
        )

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
        inputs: dict[str, Any] = {}
        objects: dict[str, Any] = {}
        for n, v in values.items():
            if n in self.collections and isinstance(v, Mapping):  # each member an object
                inputs[n] = {k: f"{n}[{k}]" for k in v}
                objects |= {f"{n}[{k}]": x for k, x in v.items()}
            else:
                inputs[n], objects[n] = n, v
        new = Plan(objects, [PlanStep(self, inputs=inputs, params=kwargs)], returns=dict.fromkeys(self.outputs)).run()
        return None if not new else next(iter(new.values())) if len(new) == 1 else new


def step(
    name: str,
    *,
    reads: Mapping[str, Any] | None = None,
    writes: Mapping[str, Any] | None = None,
    outputs: Mapping[str, Any] | None = None,
    reads_all: tuple[str, ...] = (),
    validate_params: Callable[..., None] | None = None,
) -> Callable[[Callable], Step]:
    """Declare and register a step; see the module docs. The function's body is what runs.

    ``validate_params`` takes, as keywords, the bound parameters it names, as the step does (all of them with
    ``**kwargs``), and raises on a bad combination, so the planner reports it before any data is read. Anything that
    depends on the data, such as an array's type, the body checks when it runs.
    """
    if ":" not in name:
        raise ValueError(f"step {name!r}: use a namespaced name, such as 'annchain:select'")

    def register(fn: Callable) -> Step:
        params = _signature(fn).parameters.values()
        names = tuple(p.name for p in params if p.kind is not p.KEYWORD_ONLY)
        keywords = {p.name for p in params if p.kind is p.KEYWORD_ONLY}
        if validate_params is not None and (
            unknown := [
                q.name
                for q in inspect.signature(validate_params).parameters.values()
                if q.kind is not q.VAR_KEYWORD and q.name not in keywords
            ]
        ):
            raise TypeError(f"step {name!r}: validate_params takes {unknown}, which are not parameters of the step")
        if reserved := sorted({p.name for p in params} & {"step", "inputs", "outputs"}):
            raise TypeError(f"step {name!r}: {reserved} name what a plan step binds; call the parameters otherwise")
        for what, given in (("reads", reads), ("writes", writes), ("reads_all", dict.fromkeys(reads_all))):
            if extra := set(given or {}) - set(names):
                raise TypeError(f"step {name!r}: {what} names {sorted(extra)}, which are not inputs")
            for entries in (given or {}).values() if what != "reads_all" else ():
                _check_entries(entries, keywords, f"step {name!r}: {what}")
        outs = {}
        for o, d in (outputs or {}).items():
            if o in names:
                raise TypeError(f"step {name!r}: output {o!r} is an input; add fields to an input with writes=")
            outs[o] = d if isinstance(d, tuple) else (None, d) if isinstance(d, SameFieldsAs) else (d, None)
            if isinstance(e := outs[o][1], SameFieldsAs):
                if e.name not in names:
                    raise TypeError(f"step {name!r}: output {o!r} is SameFieldsAs({e.name!r}), which is not an input")
            elif e is not None:
                _check_entries(e, keywords, f"step {name!r}: output {o!r}")
        if name in STEPS:  # a name is a key: running its definition again is refused too
            old = STEPS[name].fn
            raise ValueError(f"step {name!r} is already registered by {old.__module__}.{old.__qualname__}")
        s = Step(name, fn, names, dict(reads or {}), dict(writes or {}), outs, validate_params, frozenset(reads_all))
        functools.update_wrapper(s, fn)  # type: ignore[arg-type]
        STEPS[name] = s
        return s

    return register


def _check_entries(entries: Any, keywords: set[str], where: str) -> None:
    if not isinstance(entries, list):
        raise TypeError(f"{where} is a list of parameter names and template lists, not {entries!r}")
    for e in entries:
        if not isinstance(e, str | list | tuple) or len(e) == 0:
            raise TypeError(f"{where} names fields by parameter names or template lists, not {e!r}")
        if isinstance(e, str) and e not in keywords:
            raise TypeError(f"{where} names {e!r}, which is not a parameter")


class BoundOutputJSON(TypedDict):
    """A new output in a :class:`BoundStepJSON`."""

    type: str
    """The registered type's name."""
    fields: list[list[Any]] | dict[str, str] | None
    """Its fields as JSON lists, ``{"same_fields_as": input}``, or ``None``: no fields, or known once the step runs."""


class BoundStepJSON(TypedDict):
    """A step bound to its parameters, as plain data: what :meth:`Step.bind` and the plans' ``check`` return."""

    step: str
    """The step's name."""
    params: dict[str, Any]
    """Every parameter, defaults included, as a plan file holds it."""
    reads: dict[str, list[list[Any]] | None]
    """Input -> the fields it reads, as JSON lists; ``None``: the whole input."""
    writes: dict[str, list[list[Any]]]
    """Input -> the fields it writes in place, as JSON lists."""
    outputs: dict[str, BoundOutputJSON]
    """New output -> its type and fields."""


@dataclass(frozen=True)
class BoundStep:
    """A step bound to its parameters.

    ``params`` are filled in, field parameters parsed and targets as paths; ``reads`` / ``writes`` per input the fields
    it reads (``reads_whole``: the inputs it reads whole, those fields still required) and adds; ``outputs`` per new output its
    class and fields (``None``: none, or known once the step runs; or a :class:`~annchain.fields.SameFieldsAs`).
    """

    step: Step
    params: dict[str, Any]
    reads: dict[str, tuple[Field, ...]]
    writes: dict[str, tuple[Field, ...]]
    outputs: dict[str, tuple[Any, Any]]
    overwrite_targets: frozenset[str] = frozenset()
    """The targets whose existing path is removed just before the step runs."""
    reads_whole: frozenset[str] = frozenset()
    """The inputs read whole."""
    field_paths: dict[str, Any] = dataclasses.field(default_factory=dict)
    """Field parameter -> its fields as tuple paths, as ``params`` holds them: one, a tuple of them, or ``None``."""

    @property
    def name(self) -> str:
        return self.step.name

    @property
    def targets(self) -> dict[str, Path]:
        return {k: self.params[k] for k in self.step.targets if self.params[k] is not None}

    def selected(self, inp: str) -> tuple[Field, ...] | None:
        """The fields of ``inp`` the step gets, for a handler's ``select``; ``None``: every field."""
        return None if inp in self.reads_whole else self.reads[inp]

    def dropped(self, spec: SameFieldsAs) -> tuple[Field, ...]:
        """The fields an output ``SameFieldsAs`` an input leaves out: those its ``drop`` parameter names."""
        return () if spec.drop is None else tuple(self.field_paths[spec.drop])

    def to_json(self) -> BoundStepJSON:
        fields = lambda fs: (
            {"same_fields_as": fs.name} | ({"drop": _plain(self.dropped(fs))} if fs.drop else {})
            if isinstance(fs, SameFieldsAs)
            else None
            if fs is None
            else _plain(fs)
        )
        return {
            "step": self.name,
            "params": {
                k: {"path": _plain(v), "overwrite": True}
                if k in self.overwrite_targets
                else _plain(self.field_paths.get(k, v))
                for k, v in self.params.items()
            },
            "reads": {k: None if k in self.reads_whole else _plain(v) for k, v in self.reads.items()},
            "writes": {k: _plain(v) for k, v in self.writes.items()},
            "outputs": {k: {"type": type_of(cls).name, "fields": fields(fs)} for k, (cls, fs) in self.outputs.items()},
        }


def _path(p: str | Path | OutputPath, folder: str | Path | None) -> Path:
    """``p`` as an absolute path, a relative one taken relative to ``folder`` (else the working directory)."""
    p = p.path if isinstance(p, OutputPath) else Path(p)
    return (p if folder is None or p.is_absolute() else Path(folder) / p).resolve()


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
        (e, type_of(cls).handler) for cls, e in s.outputs.values() if e is not None and not isinstance(e, SameFieldsAs)
    ]
    entries = [([e] if isinstance(e, str) else e, fs) for e, fs in entries]
    parsers: dict[str, ReadOnlyFieldHandler] = {}
    for e, fs in ((e, fs) for es, fs in entries for e in es if isinstance(e, str) and fs is not None):
        if parsers.setdefault(e, fs) is not fs:
            raise TypeError(f"{s.name}: {e} names fields of two types; give each its own parameter")
    fielded = list(dict.fromkeys(h for a in s.inputs.values() if (h := type_of(a).handler) is not None))
    for k in (k for k in s.typed_as_fields if k not in parsers):
        if (h := s.field_handlers.get(k)) is not None:
            parsers[k] = h
        elif len(fielded) != 1:
            raise TypeError(f"{s.name}: {k} is typed as fields, of inputs of two types; list it in reads or writes")
        else:
            parsers[k] = fielded[0]
    by_param: dict[str, list[Field] | None] = {}  # None: every field
    field_paths: dict[str, Any] = {}
    for k, fs in parsers.items():
        v = params[k]
        if k in s.lists and (v is None and k not in s.nullable or v is not None and not isinstance(v, list | tuple)):
            raise TypeError(f"{s.name}: {k} is a list of fields, got {v!r}")
        if v is None:  # every field of a list, no field of one
            by_param[k] = None if k in s.lists else []
            field_paths[k] = None
            continue
        parsed = [fs.parse(f) for f in v] if k in s.lists else [fs.parse(v)]
        paths = [path_of(fs, f) for f in parsed]
        if any(len(f) == 0 for f in paths):
            raise ValueError(f"{s.name}: {k} names [], which is no field; give None for every field")
        by_param[k] = paths
        params[k] = tuple(parsed) if k in s.lists else parsed[0]
        field_paths[k] = tuple(paths) if k in s.lists else paths[0]
    overwrite_targets = set()
    for k in s.targets:  # a path, an OutputPath or {path:, overwrite:}
        if (v := params[k]) is None:
            continue
        overwrite = isinstance(v, OutputPath) and v.overwrite
        if isinstance(v, Mapping):
            if "path" not in v or set(v) - {"path", "overwrite"}:
                raise ValueError(f"a target is a path or {{path:, overwrite:}}, got {dict(v)!r}")
            if not isinstance(overwrite := v.get("overwrite", False), bool):
                raise TypeError(f"a target's overwrite is true or false, got {overwrite!r}")
            v = v["path"]
        params[k] = _path(v, folder)
        if overwrite:
            overwrite_targets.add(k)
    if s.validate_params is not None:  # before fields are formatted with the parameters
        wanted = inspect.signature(s.validate_params).parameters.values()
        every = any(q.kind is q.VAR_KEYWORD for q in wanted)
        s.validate_params(**(params if every else {q.name: params[q.name] for q in wanted}))

    def resolve(entries: Any, fs: Any) -> tuple[Field, ...] | None:
        """The fields ``entries`` name; ``None`` if one is a list parameter that is ``None``: every field."""
        out: list[Field] = []
        formatted = params | field_paths  # a template formats a field parameter's path: "{out[1]}"
        for e in entries:
            if not isinstance(e, str):
                out.append(parse_path(fs, [k.format(**formatted) if isinstance(k, str) else k for k in e]))
            elif (named := by_param[e]) is None:
                return None
            else:
                out += named
        return tuple(dict.fromkeys(out))

    reads: dict[str, tuple[Field, ...]] = {}
    reads_whole = set()
    for n, a in s.inputs.items():
        handler = type_of(a).handler
        read = resolve(s.reads.get(n, []), handler) if handler is not None else ()
        if read is None or handler is None or n in s.reads_all or n not in s.reads:
            reads_whole.add(n)
        reads[n] = read or ()
    writes: dict[str, tuple[Field, ...]] = {}
    for n, e in s.writes.items():
        if (written := resolve(e, type_of(s.inputs[n]).handler)) is None:
            raise ValueError(f"{s.name}: writes to {n!r} name every field; give the fields it adds")
        writes[n] = written
    new = {
        o: (s.inputs[e.name] if cls is None else cls, e)
        if isinstance(e, SameFieldsAs)
        else (cls, e if e is None else resolve(e, type_of(cls).handler))
        for o, (cls, e) in s.outputs.items()
    }
    return BoundStep(s, params, reads, writes, new, frozenset(overwrite_targets), frozenset(reads_whole), field_paths)


def get_step(name_or_step: str | Step) -> Step:
    """A registered step by name (loading the ``annchain.steps`` entry points), or a step itself."""
    if isinstance(name_or_step, Step):
        return name_or_step
    if callable(name_or_step):
        raise TypeError(f"{name_or_step!r} is not declared with @annchain.step")
    if name_or_step not in STEPS:
        load_entry_points("annchain.steps")  # an entry point may register any steps, whatever its name
    if name_or_step not in STEPS:
        raise KeyError(
            f"no step {name_or_step!r}; installed: {sorted(STEPS)}. A step is found once its module is imported, or "
            "through an 'annchain.steps' entry point of its installed package"
        )
    return STEPS[name_or_step]


def _field_classes(annotation: Any) -> tuple[type, ...]:
    """The classes a field annotation names: ``A``, ``A | B``, ``list[A | B]`` (``| None`` already dropped); else ``()``."""
    annotation = getattr(annotation, "__value__", annotation)  # a `type X = ...` alias
    if typing.get_origin(annotation) is list:
        (annotation,) = typing.get_args(annotation) or (None,)
    members = (
        typing.get_args(annotation) if typing.get_origin(annotation) in (typing.Union, UnionType) else (annotation,)
    )
    classes = tuple(
        typing.get_origin(m) or m for m in members if m is not NoneType
    )  # a generic class by its origin: AdRef[...] -> AdRef
    return classes if all(isinstance(c, type) for c in classes) else ()


def _member(annotation: Any) -> Any:
    """``T`` of ``dict[str, T]``, an input of several objects; else ``None``."""
    args = typing.get_args(annotation)
    return args[1] if typing.get_origin(annotation) is dict and args[:1] == (str,) else None


def installed_steps() -> list[str]:
    """The names of every registered step, the ``annchain.steps`` entry points loaded."""
    load_entry_points("annchain.steps")
    return sorted(STEPS)


def _plain(v: Any) -> Any:
    """A parameter as YAML holds it: tuples as lists, paths as strings."""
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
