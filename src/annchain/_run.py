"""Running one step on in-memory objects: give it only its reads, check what it wrote, keep only that."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from annchain._fields import RAW_ERROR, Field, columns_of, fields_of, get, put, show
from annchain._io import (
    View,
    _fingerprint,
    check_field_write,
    read_dataframe,
    reading,
    remove_written,
    write_artifact,
    write_base,
    write_dataframe,
    write_store,
)
from annchain._step import ALL, Declaration, declare, get_step, same_as
from annchain.types import CPU_ARRAYS, DASK_FORMS, accepts, is_lazy, open_typed, writer_type


def _read_only(value) -> Any:
    """``value`` shared, not copied, but read-only where it is an array; anything else is a copy."""
    if isinstance(value, np.ndarray):
        value = value.view()
        value.flags.writeable = False
    elif isinstance(value, sp.csr_matrix | sp.csc_matrix | sp.csr_array | sp.csc_array):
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
                if accepts(value, DASK_FORMS) and accepts(
                    value._meta, tuple(form for form in forms if form in CPU_ARRAYS)
                ):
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
    inputs: Mapping[str, View | str | Path | Mapping[str, str | Path]],
    outputs: Mapping[str, str | Path],
    params: Mapping[str, Any],
    *,
    impl: str | None = None,
) -> None:
    """Execute one step on stores.

    One step on stores: AnnData inputs are views, DataFrame inputs paths. Writes one output store per input written
    to and every new output, at the paths ``outputs`` names. Typed inputs may name their source as
    ``{type, path}``. A bare path uses the selected implementation's sole accepted type.
    """
    decl = declare(get_step(fn), params).for_impl(impl)
    if missing := [n for n in (*decl.writes, *decl.new) if n not in outputs]:
        raise TypeError(f"{decl.name}: give an output path for {missing}")
    if exist := [str(outputs[n]) for n in (*decl.writes, *decl.new) if Path(outputs[n]).exists()]:
        raise FileExistsError(f"{decl.name}: {exist} exist; outputs are written once")
    artifacts = {}
    for name in (*decl.writes, *decl.new):
        if name in decl.new and decl.new[name][0] == "typed":
            artifacts[name] = writer_type(decl._forms("produces", name), f"{decl.name}: output {name!r}")
            continue
        for f, forms in decl._field_forms("produces", name):
            check_field_write(
                f"write: {str(outputs[name])!r} from {decl.name}/{decl.implementation.name}", f, forms=forms
            )
    objects: dict[str, Any] = {}
    views: dict[str, View] = {}
    typed_sources: dict[str, dict[str, str]] = {}
    for name, d in decl.spec.inputs.items():
        src = inputs[name]
        reads = decl.reads[name]
        if d.kind == "typed":
            forms = decl._forms("accepts", name)
            if isinstance(src, Mapping) and set(src) == {"type", "path"}:
                type_id, path = str(src["type"]), src["path"]
            elif isinstance(src, str | Path) and len(forms) == 1:
                type_id, path = forms[0], src
            else:
                raise ValueError(f"{decl.name}: input {name!r} needs a type and path; accepted types are {forms}")
            if type_id not in forms:
                raise ValueError(f"{decl.name}: input {name!r} has type {type_id!r}, expected {forms}")
            objects[name] = open_typed(type_id, path)
            typed_sources[name] = {"type": type_id, "path": str(path)}
            continue
        if d.kind == "dataframe":
            objects[name] = read_dataframe(src, None if reads == ALL else [c for (c,) in reads])  # type: ignore[arg-type]
            continue
        if isinstance(src, Mapping):
            raise TypeError(f"{decl.name}: input {name!r} needs an AnnData path or view")
        view = views[name] = src if isinstance(src, View) else View(src)
        if clash := [show(f) for f in decl.writes.get(name, ()) if f in view.fields]:
            raise ValueError(f"{decl.name} would overwrite {clash} of {view}")
        requirements = {
            f: [(f"{decl.name}/{decl.implementation.name}", forms)] for f, forms in decl._field_forms("accepts", name)
        }
        objects[name] = view._read(reads, modes=view._load_modes(requirements, whole=reads == ALL))
    added, new = call(decl, objects)
    read = {
        n: [typed_sources[n]]
        if n in typed_sources
        else [_fingerprint(str(s)) for s in ([v.base, *v.stores] if isinstance(v, View) else [v])]
        for n, v in inputs.items()
    }
    step, written = (
        decl.to_json() | {"read": read, "implementation": decl.implementation.name},
        [],
    )  # what wrote the outputs, and from what (resume, §8.4)
    try:  # none of the outputs existed (checked above): on failure, remove those written
        for name, fields in added.items():
            view = views[name]
            write_store(outputs[name], view.obs_names, view.var_names, fields, base=view.hash, step=step)
            written.append(outputs[name])
        for name, obj in new.items():
            if name in artifacts:
                write_artifact(outputs[name], obj, artifacts[name])
            else:
                write = write_dataframe if isinstance(obj, pd.DataFrame) else write_base
                write(outputs[name], obj, step=step)
            written.append(outputs[name])
    except BaseException:
        for path in written:
            remove_written(path)
        raise
