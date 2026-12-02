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
from annchain._io import View, read_dataframe, reading, write_base, write_dataframe, write_store
from annchain._step import ALL, Declaration, declare, get_step, same_as


def _read_only(value) -> Any:
    """``value`` shared, not copied, but read-only: a step changing an array it reads, in place, fails."""
    if isinstance(value, np.ndarray):
        value = value.view()
        value.flags.writeable = False
    elif isinstance(value, sp.csr_matrix | sp.csc_matrix | sp.csr_array | sp.csc_array):
        parts = [_read_only(a) for a in (value.data, value.indices, value.indptr)]
        value = type(value)(tuple(parts), shape=value.shape, copy=False)
    elif isinstance(value, dict):  # uns: a copy, so a change in place is lost rather than refused
        value = copy.deepcopy(value)
    return value


def _restrict(obj, reads) -> Any:
    """``obj`` holding only ``reads``, its arrays shared read-only (a whole-object read is a copy)."""
    if reads == ALL:
        if isinstance(obj, ad.AnnData) and obj.raw is not None:
            raise ValueError(RAW_ERROR)
        return obj.copy()
    if isinstance(obj, pd.DataFrame):
        return obj[[c for (c,) in reads]].copy()
    out = ad.AnnData(obs=pd.DataFrame(index=obj.obs_names), var=pd.DataFrame(index=obj.var_names))
    for f in reads:
        put(out, f, _read_only(get(obj, f)))
    return out


def check_inputs(decl: Declaration, objects: Mapping[str, Any]) -> None:
    """The bound objects have the right kinds and fields, and no write would overwrite one."""
    for name, d in decl.spec.inputs.items():
        obj = objects[name]
        if (d.kind == "dataframe") != isinstance(obj, pd.DataFrame):
            raise TypeError(f"{decl.name}: input {name!r} is a {d.kind}, got {type(obj).__name__}")
        have = columns_of(obj) if isinstance(obj, pd.DataFrame) else fields_of(obj)
        reads = decl.requires.get(name, ()) if decl.reads[name] == ALL else decl.reads[name]
        if missing := [show(f) for f in reads if f not in have]:
            raise KeyError(f"{decl.name}: input {name!r} lacks {missing}")
        if clash := [show(f) for f in decl.writes.get(name, ()) if f in have]:
            raise ValueError(f"{decl.name} would overwrite {clash} of input {name!r}")


def call(decl: Declaration, objects: Mapping[str, Any]) -> tuple[dict[str, dict[Field, Any]], dict[str, Any]]:
    """Run ``decl`` on ``objects`` (one per input). Returns the fields added per input and the new outputs."""
    check_inputs(decl, objects)
    inputs = {n: _restrict(objects[n], decl.reads[n]) for n in decl.spec.inputs}
    with reading():  # a backed input is read inside the step
        result = decl.spec.fn(**inputs, **decl.params)

    added: dict[str, dict[Field, Any]] = {}
    for name, writes in decl.writes.items():
        obj, before = inputs[name], objects[name]
        reads = fields_of(before) if decl.reads[name] == ALL else set(decl.reads[name])
        have = fields_of(obj)
        extra, absent = have - reads - set(writes), set(writes) - have
        if extra or absent:
            raise ValueError(
                f"{decl.name}: wrote undeclared {sorted(map(show, extra))}, did not write {sorted(map(show, absent))}"
            )
        if not (obj.obs_names.equals(before.obs_names) and obj.var_names.equals(before.var_names)):
            raise ValueError(
                f"{decl.name} changed the obs or var names of {name!r}; a step adds fields, select reshapes"
            )
        added[name] = {f: get(obj, f) for f in writes}

    names = list(decl.new)
    new = {} if not names else ({names[0]: result} if len(names) == 1 else dict(result or {}))
    for name, (kind, fields) in decl.new.items():
        obj = new.get(name)
        if (kind == "dataframe") != isinstance(obj, pd.DataFrame) or (kind == "anndata") != isinstance(obj, ad.AnnData):
            raise TypeError(f"{decl.name}: output {name!r} is a {kind}, got {type(obj).__name__}")
        want = fields_of(objects[fields.name]) if isinstance(fields, same_as) else set(fields)
        have = columns_of(obj) if kind == "dataframe" else fields_of(obj)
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
        objects[name] = view.read(
            "*" if reads == ALL else reads, backed="dask" if getattr(d, "backed", False) else False
        )
    added, new = call(decl, objects)
    for name, fields in added.items():
        view = views[name]
        write_store(outputs[name], view.obs_names, view.var_names, fields, base=view.hash, step=decl.to_json())
    for name, obj in new.items():
        write_dataframe(outputs[name], obj) if isinstance(obj, pd.DataFrame) else write_base(outputs[name], obj)
