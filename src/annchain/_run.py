"""Running one step on in-memory objects: give it only its reads, check what it wrote, keep only that."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from fast_array_utils import types as fau

from annchain._fields import RAW_ERROR, Field, columns_of, fields_of, get, put, show
from annchain._io import View, reading, taken
from annchain._step import ALL, Declaration, declare, same_as
from annchain.types import DASK_FORMS, accepts, field_satisfies, is_lazy, is_typed_source


def _read_only(value) -> Any:
    """``value`` shared, not copied, but read-only where it is an array; anything else is a copy."""
    if isinstance(value, np.ndarray):
        value = value.view()
        value.flags.writeable = False
    elif isinstance(value, fau.CSBase):
        shared = copy.copy(value)  # the same arrays, index dtypes included, and the same cached flags
        shared.data, shared.indices, shared.indptr = (_read_only(a) for a in (value.data, value.indices, value.indptr))
        value = shared
    elif isinstance(value, pd.DataFrame | dict | list):  # a change in place is lost rather than refused
        value = copy.deepcopy(value)
    return value


def _check_output_form(decl, name, f, value):
    forms = decl._forms("produces", name, f)
    if forms and not accepts(value, forms):
        raise TypeError(f"{decl.name}/{decl.implementation.name}: {name}.{show(f)} must match {forms}")
    if not forms and is_lazy(value):
        raise TypeError(
            f"{decl.name}/{decl.implementation.name}: {name}.{show(f)} is lazy or on-disk; declare its output form"
        )


def _check_inputs(decl: Declaration, objects: Mapping[str, Any]) -> None:
    """Validate the inputs' kinds, fields and forms before preparing the step."""
    mismatches = []
    for name, d in decl.spec.inputs.items():
        obj = objects[name]
        if d.kind == "typed":
            forms = decl._forms("accepts", name)
            if not accepts(obj, forms):
                mismatches.append(f"{name} is {type(obj).__name__}, expected {forms}")
            continue
        if (d.kind == "dataframe") != isinstance(obj, pd.DataFrame):
            raise TypeError(f"{decl.name}: input {name!r} is a {d.kind}, got {type(obj).__name__}")
        have = columns_of(obj) if isinstance(obj, pd.DataFrame) else fields_of(obj)
        reads = decl.requires.get(name, ()) if decl.reads[name] == ALL else decl.reads[name]
        if missing := [show(f) for f in reads if f not in have]:
            raise KeyError(f"{decl.name}: input {name!r} lacks {missing}")
        if clash := [show(f) for f in decl.writes.get(name, ()) if f in have]:
            raise ValueError(f"{decl.name} would overwrite {clash} of input {name!r}")
        if d.kind == "anndata":
            for f in have if decl.reads[name] == ALL else reads:
                forms = decl._forms("accepts", name, f)
                if not forms or accepts(value := get(obj, f), forms):
                    continue
                if accepts(value, tuple(form for form in DASK_FORMS if field_satisfies(form, forms))):
                    continue
                mismatches.append(f"{name}.{show(f)} is {type(value).__name__}, expected {forms}")
    if mismatches:
        raise TypeError(f"{decl.name}/{decl.implementation.name}: {'; '.join(mismatches)}")


def call(decl: Declaration, objects: Mapping[str, Any], *, cache=None):
    """Run a step against its restricted inputs and validate its outputs."""
    _check_inputs(decl, objects)
    chosen = decl.implementation

    def prepare(name, obj):
        if decl.spec.inputs[name].kind == "typed":
            return obj

        reads = decl.reads[name]
        if isinstance(obj, pd.DataFrame):
            return obj.copy() if reads == ALL else obj[[c for (c,) in reads]].copy()
        if reads == ALL and obj.raw is not None:
            raise ValueError(RAW_ERROR)

        def prepare_field(f, value):
            if not is_lazy(value):
                return value
            forms = decl._forms("accepts", name, f)
            if forms and accepts(value, forms):
                return value
            key = (id(obj), f)
            if cache is not None and key in cache:
                result = cache[key]
            else:
                if hasattr(value, "compute"):
                    result = value.compute()
                elif hasattr(value, "to_memory"):
                    result = value.to_memory()
                else:
                    result = value[...]
                if cache is not None:
                    cache[key] = result
            if forms and not accepts(result, forms):
                raise TypeError(f"{decl.name}/{chosen.name}: materialized {name}.{show(f)} must match {forms}")
            return result

        if reads == ALL:
            try:
                out = obj.copy()
            except NotImplementedError as error:
                raise TypeError(
                    f"{decl.name}: whole-object reads need a copyable AnnData; use field reads for backed arrays"
                ) from error
            for f in fields_of(out):
                value = get(obj, f)
                prepared = prepare_field(f, value)
                if prepared is not value:
                    put(out, f, prepared.copy())
            return out
        out = ad.AnnData(obs=pd.DataFrame(index=obj.obs_names), var=pd.DataFrame(index=obj.var_names))
        for f in reads:
            put(out, f, _read_only(prepare_field(f, get(obj, f))))
        return out

    inputs = {n: prepare(n, objects[n]) for n in decl.spec.inputs}
    given: dict[str, dict[Field, Any]] = {}
    for name, obj in inputs.items():
        if isinstance(obj, ad.AnnData):
            elements = given[name] = {}
            for f in fields_of(obj):
                value = get(obj, f)
                elements[f] = value.copy() if f[0] in ("obs", "var") else value
    with reading():  # a lazy input is read inside the step
        result = chosen.fn(**inputs, **decl.params)

    added: dict[str, dict[Field, Any]] = {}
    for name, elements in given.items():
        obj, before, writes = inputs[name], objects[name], decl.writes.get(name, [])
        have = fields_of(obj)
        if removed := sorted(map(show, elements.keys() - have)):
            raise ValueError(f"{decl.name} removed {removed} of {name!r}, which it read; a step only adds fields")
        extra, absent = have.difference(elements, writes), set(writes) - have
        if extra or absent:
            raise ValueError(
                f"{decl.name}: wrote undeclared {sorted(map(show, extra))}, did not write {sorted(map(show, absent))}"
            )
        if not (obj.obs_names.equals(before.obs_names) and obj.var_names.equals(before.var_names)):
            raise ValueError(
                f"{decl.name} changed the obs or var names of {name!r}; a step adds fields, select reshapes"
            )
        replaced = []
        for f, value in elements.items():
            now = get(obj, f)
            same = now.equals(value) if isinstance(value, pd.Series) else now is value
            if not same:
                replaced.append(show(f))
        if replaced:
            raise ValueError(
                f"{decl.name} replaced {sorted(replaced)} of {name!r}, which it read; a step only adds fields"
            )
        if writes:
            added[name] = {f: get(obj, f) for f in writes}
            for f, value in added[name].items():
                _check_output_form(decl, name, f, value)

    names = list(decl.new)
    if not names and result is not None:
        raise ValueError(f"{decl.name} returned a {type(result).__name__}; it declares no new outputs")
    new = {} if not names else ({names[0]: result} if len(names) == 1 else dict(result or {}))
    if undeclared := sorted(set(new) - set(names)):
        raise ValueError(f"{decl.name} returned undeclared outputs {undeclared}; its new outputs are {names}")
    for name, (kind, fields) in decl.new.items():
        obj = new.get(name)
        if kind == "typed":
            forms = decl._forms("produces", name)
            if not accepts(obj, forms):
                raise TypeError(f"{decl.name}: output {name!r} must match {forms}")
            continue
        if (kind == "dataframe") != isinstance(obj, pd.DataFrame) or (kind == "anndata") != isinstance(obj, ad.AnnData):
            raise TypeError(f"{decl.name}: output {name!r} is a {kind}, got {type(obj).__name__}")
        want = fields_of(objects[fields.name]) if isinstance(fields, same_as) else set(fields)
        have = columns_of(obj) if kind == "dataframe" else fields_of(obj)
        if kind == "anndata":
            for f in have:
                _check_output_form(decl, name, f, get(obj, f))
        if have != want:
            raise ValueError(
                f"{decl.name}: output {name!r} has {sorted(map(show, have - want))} undeclared, "
                f"lacks {sorted(map(show, want - have))}"
            )
    return added, new


def apply(fn, objects: Mapping[str, Any], params: Mapping[str, Any]):
    """Apply a step to in-memory objects.

    A step called directly on in-memory objects: added fields go into them (like scanpy), new outputs are returned
    (one object, or a dict for several, or ``None``).
    """
    decl = declare(fn, params).for_impl("reference")
    if missing := [n for n in decl.spec.inputs if n not in objects]:
        raise TypeError(f"{decl.name} needs the inputs {missing}")
    added, new = call(decl, objects)
    for name, fields in added.items():
        for f, value in fields.items():
            put(objects[name], f, value)
    return None if not new else next(iter(new.values())) if len(new) == 1 else new


def run_step(
    fn,
    inputs: Mapping[str, View | str | Path | list[str | Path] | Mapping[str, Any]],
    outputs: Mapping[str, str | Path],
    params: Mapping[str, Any],
    *,
    impl: str | None = None,
) -> None:
    """Run a one-step plan with a fresh target for each declared output.

    AnnData inputs can be views, paths, or lists of base and overlay paths.
    Typed inputs may name their source as ``{type, path, kwargs}`` with optional opener kwargs. A bare path uses
    the selected implementation's sole accepted type.
    """
    from annchain._plan import Plan, PlanStep

    decl = declare(fn, params).for_impl(impl)
    names = (*decl.writes, *decl.new)
    if missing := [name for name in names if name not in outputs]:
        raise TypeError(f"{decl.name}: give an output path for {missing}")
    if existing := [str(outputs[name]) for name in names if taken(outputs[name])]:
        raise FileExistsError(f"{decl.name}: {existing} exist; outputs are written once")

    sources: dict[str, Any] = {}
    for name, contract in decl.spec.inputs.items():
        src = inputs[name]
        if isinstance(src, View):
            src = [src.base, *src.stores]
        if contract.kind == "typed" and not is_typed_source(src):
            forms = decl._forms("accepts", name)
            if not isinstance(src, str | Path) or len(forms) != 1:
                raise ValueError(f"{decl.name}: input {name!r} needs a type and path; accepted types are {forms}")
            src = {"type": forms[0], "path": str(src)}
        if not (
            isinstance(src, str | Path)
            or (isinstance(src, list) and all(isinstance(path, str | Path) for path in src))
            or is_typed_source(src)
        ):
            raise TypeError(f"{decl.name}: input {name!r} needs a store path, [base, *stores] or a View")
        sources[name] = src
    step = PlanStep(fn, inputs={name: name for name in sources}, impl=impl)
    step.params.update(params)
    plan = Plan(sources, [step], {name: outputs[name] for name in names if name in decl.new or decl.writes[name]})
    decls, objs, _ = plan._checked(bound=[decl])
    record = decl.to_json() | {"read": plan._read_records(), "implementation": decl.implementation.name}
    plan._execute(decls, objs, record, project_tables=True)
