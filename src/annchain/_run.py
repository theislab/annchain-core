"""Running one step on in-memory objects: give it only its reads, check what it wrote, keep only that."""

from __future__ import annotations

import copy
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from annchain._fields import RAW_ERROR, Field, columns_of, fields_of, get, put, show
from annchain._io import View, _fingerprint, read_dataframe, reading, write_base, write_dataframe, write_store
from annchain._step import ALL, Declaration, declare, get_step, same_as
from annchain.types import CPU_ARRAYS, DASK_FORMS, accepts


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


def _lazy(value) -> bool:
    import dask.array as da
    import zarr

    return isinstance(value, da.Array | zarr.Array | ad.abc.CSRDataset | ad.abc.CSCDataset)


def _in_memory(value) -> Any:
    """A lazy or on-disk element, loaded, for a step that takes only the in-memory form."""
    if not _lazy(value):
        return value
    if hasattr(value, "compute"):
        return value.compute()
    return value.to_memory() if hasattr(value, "to_memory") else value[...]


def _restrict(obj, reads, keep_lazy, materialize) -> Any:
    """Give the step only its reads, sharing read-only arrays."""
    if isinstance(obj, pd.DataFrame):
        return obj.copy() if reads == ALL else obj[[c for (c,) in reads]].copy()
    if reads == ALL:
        if isinstance(obj, ad.AnnData) and obj.raw is not None:
            raise ValueError(RAW_ERROR)
        out = obj.copy()
        for f in fields_of(out):
            if not keep_lazy(f) and _lazy(value := get(obj, f)):
                put(out, f, materialize(f, value).copy())
        return out
    out = ad.AnnData(obs=pd.DataFrame(index=obj.obs_names), var=pd.DataFrame(index=obj.var_names))
    for f in reads:
        value = get(obj, f)
        put(out, f, _read_only(value if keep_lazy(f) else materialize(f, value)))
    return out


def _cpu_transition(value, forms):
    return accepts(value, DASK_FORMS) and accepts(value._meta, tuple(f for f in forms if f in CPU_ARRAYS))


def _select(decl, objects, name, candidates=None):
    failures = []
    eager_fallback = []
    for impl in decl.spec.candidates(name) if candidates is None else candidates:
        mismatches, needs_eager = [], False
        for port_name, obj in objects.items():
            kind = decl.spec.inputs[port_name].kind
            if kind == "typed":
                forms = decl.port_forms(impl, "accepts", port_name)
                if not accepts(obj, forms):
                    mismatches.append(f"{port_name} is {type(obj).__name__}, expected {forms}")
            if kind != "anndata":
                continue
            fields = decl.reads[port_name]
            for f in fields_of(obj) if fields == ALL else fields:
                value = get(obj, f)
                forms = decl.forms(impl, "accepts", port_name, f)
                if forms and not accepts(value, forms):
                    if _cpu_transition(value, forms):
                        needs_eager = True
                        continue
                    mismatches.append(f"{port_name}.{show(f)} is {type(value).__name__}, expected {forms}")
                elif not forms and _lazy(value):
                    needs_eager = True
        if not mismatches:
            if not needs_eager:
                return impl
            eager_fallback.append(impl)
        else:
            failures.append(f"{impl.name}: {', '.join(mismatches)}")
    if eager_fallback:
        return eager_fallback[0]
    raise TypeError(f"{decl.name}: no compatible implementation ({'; '.join(failures)})")


def lazy_fields(decl, name, port_name):
    if decl.reads[port_name] == ALL:
        return ()
    return tuple(
        f
        for f in decl.reads[port_name]
        if any(
            set(decl.forms(impl, "accepts", port_name, f)).intersection(DASK_FORMS)
            for impl in decl.spec.candidates(name)
        )
    )


def _check_output_form(decl, impl, name, f, value):
    forms = decl.forms(impl, "produces", name, f)
    if forms:
        if not accepts(value, forms):
            raise TypeError(f"{decl.name}/{impl.name}: {name}.{show(f)} must match {forms}")
    elif _lazy(value):
        raise TypeError(f"{decl.name} wrote {show(f)} as lazy or on-disk arrays; written elements are in memory")


def check_inputs(decl: Declaration, objects: Mapping[str, Any]) -> None:
    """The bound objects have the right kinds and fields, and no write would overwrite one."""
    for name, d in decl.spec.inputs.items():
        obj = objects[name]
        if d.kind == "typed":
            if not accepts(obj, d.types):
                raise TypeError(f"{decl.name}: input {name!r} must match {d.types}")
            continue
        if (d.kind == "dataframe") != isinstance(obj, pd.DataFrame):
            raise TypeError(f"{decl.name}: input {name!r} is a {d.kind}, got {type(obj).__name__}")
        have = columns_of(obj) if isinstance(obj, pd.DataFrame) else fields_of(obj)
        reads = decl.requires.get(name, ()) if decl.reads[name] == ALL else decl.reads[name]
        if missing := [show(f) for f in reads if f not in have]:
            raise KeyError(f"{decl.name}: input {name!r} lacks {missing}")
        if clash := [show(f) for f in decl.writes.get(name, ()) if f in have]:
            raise ValueError(f"{decl.name} would overwrite {clash} of input {name!r}")


def call(decl: Declaration, objects: Mapping[str, Any], *, impl=None, cache=None, selected=None, candidates=None):
    """Run a step against its restricted inputs and validate its outputs."""
    check_inputs(decl, objects)
    chosen = _select(decl, objects, impl, candidates)
    if selected is not None:
        selected.append(chosen.name)

    def prepare(name, obj):
        if decl.spec.inputs[name].kind == "typed":
            return obj

        def materialize(f, value):
            if cache is None or not _lazy(value):
                result = _in_memory(value)
            else:
                key = (id(obj), f)
                if key not in cache:
                    cache[key] = _in_memory(value)
                result = cache[key]
            if (forms := decl.forms(chosen, "accepts", name, f)) and not accepts(result, forms):
                raise TypeError(f"{decl.name}/{chosen.name}: materialized {name}.{show(f)} must match {forms}")
            return result

        return _restrict(
            obj,
            decl.reads[name],
            lambda f: bool(forms := decl.forms(chosen, "accepts", name, f)) and accepts(get(obj, f), forms),
            materialize,
        )

    inputs = {n: prepare(n, objects[n]) for n in decl.spec.inputs}
    given = {n: _elements(obj) for n, obj in inputs.items() if isinstance(obj, ad.AnnData)}
    with reading():  # a lazy input is read inside the step
        result = chosen.fn(**inputs, **decl.params)

    added: dict[str, dict[Field, Any]] = {}
    for name, elements in given.items():
        obj, before, writes = inputs[name], objects[name], decl.writes.get(name, [])
        if removed := sorted(show(f) for f in elements if f not in fields_of(obj)):
            raise ValueError(f"{decl.name} removed {removed} of {name!r}, which it read; a step only adds fields")
        extra, absent = fields_of(obj) - set(elements) - set(writes), set(writes) - fields_of(obj)
        if extra or absent:
            raise ValueError(
                f"{decl.name}: wrote undeclared {sorted(map(show, extra))}, did not write {sorted(map(show, absent))}"
            )
        if not (obj.obs_names.equals(before.obs_names) and obj.var_names.equals(before.var_names)):
            raise ValueError(
                f"{decl.name} changed the obs or var names of {name!r}; a step adds fields, select reshapes"
            )
        if replaced := sorted(show(f) for f, value in elements.items() if not _same(get(obj, f), value)):
            raise ValueError(f"{decl.name} replaced {replaced} of {name!r}, which it read; a step only adds fields")
        if writes:
            added[name] = {f: get(obj, f) for f in writes}
            for f, value in added[name].items():
                _check_output_form(decl, chosen, name, f, value)

    names = list(decl.new)
    if not names and result is not None:
        raise ValueError(f"{decl.name} returned a {type(result).__name__}; it declares no new outputs")
    new = {} if not names else ({names[0]: result} if len(names) == 1 else dict(result or {}))
    if undeclared := sorted(set(new) - set(names)):
        raise ValueError(f"{decl.name} returned undeclared outputs {undeclared}; its new outputs are {names}")
    for name, (kind, fields) in decl.new.items():
        obj = new.get(name)
        if kind == "typed":
            forms = decl.port_forms(chosen, "produces", name)
            if not accepts(obj, forms):
                raise TypeError(f"{decl.name}: output {name!r} must match {forms}")
            continue
        if (kind == "dataframe") != isinstance(obj, pd.DataFrame) or (kind == "anndata") != isinstance(obj, ad.AnnData):
            raise TypeError(f"{decl.name}: output {name!r} is a {kind}, got {type(obj).__name__}")
        want = fields_of(objects[fields.name]) if isinstance(fields, same_as) else set(fields)
        have = columns_of(obj) if kind == "dataframe" else fields_of(obj)
        if kind == "anndata":
            for f in have:
                value = get(obj, f)
                if _lazy(value) and not decl.forms(chosen, "produces", name, f):
                    raise TypeError(f"{decl.name}: output {name!r} holds {show(f)} lazy or on disk")
                _check_output_form(decl, chosen, name, f, value)
        if have != want:
            raise ValueError(
                f"{decl.name}: output {name!r} has {sorted(map(show, have - want))} undeclared, "
                f"lacks {sorted(map(show, want - have))}"
            )
    return added, new


def _elements(adata: ad.AnnData) -> dict[Field, Any]:
    """What a step was given, to tell afterwards whether it replaced any of it."""
    return {f: (get(adata, f).copy() if f[0] in ("obs", "var") else get(adata, f)) for f in fields_of(adata)}


def _same(now, given) -> bool:
    return now.equals(given) if isinstance(given, pd.Series) else now is given


def apply(fn, objects: Mapping[str, Any], params: Mapping[str, Any]):
    """Apply a step to in-memory objects.

    A step called directly on in-memory objects: added fields go into them (like scanpy), new outputs are returned
    (one object, or a dict for several, or ``None``).
    """
    decl = declare(fn, params)
    if missing := [n for n in decl.spec.inputs if n not in objects]:
        raise TypeError(f"{decl.name} needs the inputs {missing}")
    added, new = call(decl, objects)
    for name, fields in added.items():
        for f, value in fields.items():
            put(objects[name], f, value)
    return None if not new else next(iter(new.values())) if len(new) == 1 else new


def run_step(
    fn,
    inputs: Mapping[str, View | str | Path],
    outputs: Mapping[str, str | Path],
    params: Mapping[str, Any],
    *,
    impl: str | None = None,
) -> None:
    """Execute one step on stores.

    One step on stores: AnnData inputs are views, DataFrame inputs paths. Writes one output store per input written
    to and every new output, at the paths ``outputs`` names.
    """
    decl = declare(get_step(fn), params)
    if missing := [n for n in (*decl.writes, *decl.new) if n not in outputs]:
        raise TypeError(f"{decl.name}: give an output path for {missing}")
    if exist := [str(outputs[n]) for n in (*decl.writes, *decl.new) if Path(outputs[n]).exists()]:
        raise FileExistsError(f"{decl.name}: {exist} exist; outputs are written once")
    if any(d.kind == "typed" for d in (*decl.spec.inputs.values(), *decl.spec.outputs.values())):
        raise TypeError(f"{decl.name}: standalone store execution does not stage typed ports")
    objects: dict[str, Any] = {}
    views: dict[str, View] = {}
    for name, d in decl.spec.inputs.items():
        src = inputs[name]
        reads = decl.reads[name]
        if d.kind == "dataframe":
            objects[name] = read_dataframe(src, None if reads == ALL else [c for (c,) in reads])  # type: ignore[arg-type]
            continue
        view = views[name] = src if isinstance(src, View) else View(src)
        if clash := [show(f) for f in decl.writes.get(name, ()) if f in view.fields]:
            raise ValueError(f"{decl.name} would overwrite {clash} of {view}")
        lazy = lazy_fields(decl, impl, name)
        objects[name] = obj = view.read("*" if reads == ALL else [f for f in reads if f not in lazy])
        if lazy:
            streamed = view.read(lazy, backed="dask")
            for f in lazy:
                put(obj, f, get(streamed, f))
    selected: list[str] = []
    added, new = call(decl, objects, impl=impl, selected=selected)
    for name, fields in added.items():
        if any(_lazy(value) for value in fields.values()):
            raise TypeError(f"{decl.name}: materialize lazy output {name!r} before writing it")
    for name, obj in new.items():
        if isinstance(obj, ad.AnnData) and any(_lazy(get(obj, f)) for f in fields_of(obj)):
            raise TypeError(f"{decl.name}: materialize lazy output {name!r} before writing it")
    read = {
        n: [_fingerprint(str(s)) for s in ([v.base, *v.stores] if isinstance(v, View) else [v])]
        for n, v in inputs.items()
    }
    step, written = (
        decl.to_json() | {"read": read, "implementation": selected[0]},
        [],
    )  # what wrote the outputs, and from what (resume, §8.4)
    try:  # none of the outputs existed (checked above): on failure, remove those written
        for name, fields in added.items():
            view = views[name]
            write_store(outputs[name], view.obs_names, view.var_names, fields, base=view.hash, step=step)
            written.append(outputs[name])
        for name, obj in new.items():
            write = write_dataframe if isinstance(obj, pd.DataFrame) else write_base
            write(outputs[name], obj, step=step)
            written.append(outputs[name])
    except BaseException:
        for path in written:
            shutil.rmtree(path, ignore_errors=True)
        raise
