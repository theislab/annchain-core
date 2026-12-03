"""``@step``: a function that declares, per named input and output, the fields it reads and writes.

.. code-block:: python

    @step(
        "add_pca",
        inputs={"adata": anndata(reads=["use", "mask_var", "mask_obs"])},
        outputs={"adata": anndata(writes=["out", ["varm", "{out[1]}"], ["uns", "{out[1]}"]])},
    )
    def add_pca(adata, *, use, out, n_comps=50, mask_var=None, mask_obs=None): ...

An output named like an input adds fields to it; any other name is a new object (``anndata(fields=...)`` or
``dataframe(columns=...)``). An entry of ``reads`` / ``writes`` / ``fields`` / ``columns`` is a parameter name (its value
is a field, ``None`` for none), a template list formatted with the parameters (``["varm", "{out[1]}"]``), a callable
taking the parameters and returning fields, or ``ALL`` (every field of the input) / :class:`same_as` (a new object
with the fields of an input).
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any

from annchained._fields import afield, cfield, show

ATTR = "__annchain__"
ALL = "*"
"""``reads=ALL``: the step reads its whole input (operations that copy or reshape it). ``reads=[ALL, "mask"]`` also
names fields the input must have, so field-valued parameters are converted and checked as for any read."""

STEPS: dict[str, Callable] = {}


@dataclass(frozen=True)
class same_as:
    """A new AnnData output holding exactly the fields of input ``name``."""

    name: str


@dataclass(frozen=True)
class anndata:
    """An AnnData input (``reads``) or output (``writes`` into an input, or ``fields`` of a new object).

    ``backed=True`` on an input says the step streams what it reads: it may be handed arrays still on disk (a zarr
    array, a backed sparse dataset) and reads them chunk by chunk. A field read only by backed steps is not loaded.
    """

    reads: Any = ()
    writes: Any = ()
    fields: Any = ()
    backed: bool = False
    kind: str = field(default="anndata", init=False)


@dataclass(frozen=True)
class dataframe:
    """A DataFrame input (``reads`` columns) or new output (``columns``)."""

    reads: Any = ()
    columns: Any = ()
    kind: str = field(default="dataframe", init=False)


@dataclass(frozen=True)
class Spec:
    name: str
    fn: Callable
    inputs: dict[str, anndata | dataframe]
    outputs: dict[str, anndata | dataframe]
    check: Callable[[dict[str, Any]], None] | None = None


@dataclass(frozen=True)
class Declaration:
    """A step resolved with its parameters.

    ``spec`` is the step as declared; ``params`` its parameters, defaults filled in and field-valued ones as field
    tuples; ``reads`` per input the fields it reads (a tuple) or ``"*"`` for the whole input; ``writes`` per input
    written to the fields added; ``new`` per new output its kind and fields, or the input whose fields it has;
    ``requires`` per input read whole, the fields it must have.
    """

    spec: Any
    params: dict[str, Any]
    reads: dict[str, Any]
    writes: dict[str, Any]
    new: dict[str, tuple[str, Any]]
    requires: dict[str, tuple] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.spec.name

    def to_json(self) -> dict:
        def j(v):
            return [list(f) for f in v] if isinstance(v, tuple) else v if isinstance(v, str) else {"same_as": v.name}

        params = {k: _plain(v) for k, v in self.params.items()}
        return {
            "step": self.name,
            "params": params,
            "reads": {k: j(v) for k, v in self.reads.items()},
            "writes": {k: j(v) for k, v in self.writes.items()},
            "new": {k: {"kind": kind, "fields": j(v)} for k, (kind, v) in self.new.items()},
        }


def step(
    name: str, *, inputs: Mapping, outputs: Mapping | None = None, check: Callable[[dict[str, Any]], None] | None = None
) -> Callable:
    """Declare and register a step; see the module docs. Calling the result checks it like a chain would.

    ``check`` gets the resolved parameters and raises on a bad combination, so the planner reports it before any data
    is read (e.g. a mask of the wrong axis).
    """

    def register(fn: Callable) -> Callable:
        sig = inspect.signature(fn)
        positional = [p.name for p in sig.parameters.values() if p.kind is not p.KEYWORD_ONLY]
        if positional != list(inputs):
            raise TypeError(
                f"step {name!r}: the parameters before * must be the inputs {list(inputs)}, got {positional}"
            )
        outputs_ = dict(outputs or {})
        for out, decl in outputs_.items():
            if out in inputs and (decl.kind != inputs[out].kind or decl.kind != "anndata" or not decl.writes):
                raise TypeError(f"step {name!r}: output {out!r} is an input, so it is anndata(writes=...)")
            if out not in inputs and decl.kind == "anndata" and (decl.writes or not decl.fields):
                raise TypeError(f"step {name!r}: new output {out!r} is anndata(fields=...)")
        if name in STEPS:
            old = spec_of(STEPS[name]).fn
            if (old.__module__, old.__qualname__) != (fn.__module__, fn.__qualname__):  # a rerun notebook cell is fine
                raise ValueError(f"step {name!r} is already registered by {old.__module__}.{old.__qualname__}")

        @functools.wraps(fn)
        def call(*args, **kwargs):
            from annchained._run import apply

            if len(args) > len(inputs):
                raise TypeError(f"{name} takes the inputs {list(inputs)} positionally, got {len(args)} arguments")
            objects = dict(zip(inputs, args, strict=False))
            objects |= {k: kwargs.pop(k) for k in list(kwargs) if k in inputs}
            return apply(call, objects, kwargs)

        call.__dict__[ATTR] = Spec(name, fn, dict(inputs), outputs_, check)
        STEPS[name] = call
        return call

    return register


def get_step(name_or_fn: str | Callable) -> Callable:
    """A registered step by name (built-ins, then the ``annchained.steps`` entry points), or a step itself."""
    if callable(name_or_fn):
        if not hasattr(name_or_fn, ATTR):
            raise TypeError(f"{name_or_fn!r} is not declared with @annchained.step")
        return name_or_fn
    import annchained.steps  # noqa: F401  (registers the built-ins)

    if name_or_fn not in STEPS:
        for group in ("annchained.steps", "annchain.steps"):
            for ep in entry_points(group=group, name=name_or_fn):
                ep.load()
            if name_or_fn in STEPS:
                break
    if name_or_fn not in STEPS:
        raise KeyError(f"no step {name_or_fn!r}; installed: {installed()}")
    return STEPS[name_or_fn]


def spec_of(fn: Callable) -> Spec:
    """A step's declaration as the decorator recorded it."""
    return getattr(fn, ATTR)


def installed() -> list[str]:
    """The names of every step: the built-ins and those of the ``annchained.steps`` entry points."""
    import annchained.steps  # noqa: F401

    for group in ("annchained.steps", "annchain.steps"):
        for ep in entry_points(group=group):
            if ep.name not in STEPS:
                ep.load()
    return sorted(STEPS)


def declare(fn: str | Callable, params: Mapping[str, Any]) -> Declaration:
    """What ``fn`` reads and writes with these parameters; unknown or missing parameters raise."""
    spec = spec_of(get_step(fn))
    sig = [p for p in inspect.signature(spec.fn).parameters.values() if p.kind is p.KEYWORD_ONLY]
    if unknown := set(params) - {p.name for p in sig}:
        raise TypeError(f"{spec.name} takes no parameter {sorted(unknown)}; it takes {[p.name for p in sig]}")
    if missing := [p.name for p in sig if p.default is p.empty and p.name not in params]:
        raise TypeError(f"{spec.name} needs the parameters {missing}")
    params = {**{p.name: p.default for p in sig if p.default is not p.empty}, **params}

    convert: dict[str, Callable] = {}
    for d in (*spec.inputs.values(), *spec.outputs.values()):
        for entries in (d.reads, getattr(d, "writes", ()), getattr(d, "fields", ()), getattr(d, "columns", ())):
            if isinstance(entries, list | tuple):
                named = (e for e in entries if isinstance(e, str) and e != ALL)
                convert.update(dict.fromkeys(named, afield if d.kind == "anndata" else cfield))
    params = {k: (convert[k](v) if k in convert and v is not None else v) for k, v in params.items()}

    for name, axis in (("mask_obs", "obs"), ("mask_var", "var")):
        field = params.get(name)
        if convert.get(name) is afield and field is not None and field[0] != axis:
            raise ValueError(f"{name} is a {axis} field, got {show(field)}")

    def resolve(entries, as_field) -> Any:
        if entries == ALL or isinstance(entries, same_as):
            return entries
        entries = [e for e in entries if e != ALL]
        out = []
        for e in entries:
            if callable(e):
                out += [as_field(f) for f in e(params)]
            elif isinstance(e, str):
                if e not in params:
                    raise TypeError(f"{spec.name} declares {e!r}, which is not one of its parameters")
                if params[e] is not None:
                    out.append(params[e])
            else:
                out.append(as_field([k.format(**params) if isinstance(k, str) else k for k in e]))
        return tuple(dict.fromkeys(out))

    conv = {"anndata": afield, "dataframe": cfield}
    whole = {
        n for n, d in spec.inputs.items() if d.reads == ALL or (isinstance(d.reads, list | tuple) and ALL in d.reads)
    }
    requires = {
        n: resolve(spec.inputs[n].reads, conv[spec.inputs[n].kind]) for n in whole if spec.inputs[n].reads != ALL
    }
    reads = {n: ALL if n in whole else resolve(d.reads, conv[d.kind]) for n, d in spec.inputs.items()}
    writes = {n: resolve(getattr(d, "writes", ()), afield) for n, d in spec.outputs.items() if n in spec.inputs}
    new = {
        n: (d.kind, resolve(getattr(d, "fields" if d.kind == "anndata" else "columns"), conv[d.kind]))
        for n, d in spec.outputs.items()
        if n not in spec.inputs
    }
    if spec.check is not None:
        spec.check(params)
    return Declaration(spec, params, reads, writes, new, requires)


def _plain(v: Any) -> Any:
    """A parameter as YAML can hold it: tuples as lists, :mod:`anndata.acc` references as their JSON lists."""
    if isinstance(v, list | tuple):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if v is None or isinstance(v, str | int | float | bool):
        return v
    if hasattr(v, "tolist"):  # numpy scalars and arrays
        return _plain(v.tolist())
    from anndata.acc import A

    return A.to_json(v)
