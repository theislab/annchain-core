"""Chains: steps over named objects, checked as a whole before anything runs, then run in memory in one process."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import pandas as pd
import yaml

from annchain._fields import RAW_ERROR, Field, columns_of, fields_of, get, put, show
from annchain._io import View, dataframe_columns, kind_of, read_dataframe, write_base, write_dataframe, write_store
from annchain._run import call
from annchain._step import ALL, Declaration, declare, get_step, same_as, spec_of

MASK_AXES = {"mask_obs": "obs", "mask_var": "var"}
"""Parameters the planner checks are fields of the right axis."""


class PlanError(ValueError):
    """Every problem the planner found, one per line."""


class PlanStep:
    """Bind a step to named inputs and outputs.

    One step of a chain: which step, which objects it takes (``inputs``: step input -> object name), what its new
    outputs are called (``outputs``, default their own names), and its parameters.
    """

    def __init__(self, step, *, inputs: Mapping[str, str], outputs: Mapping[str, str] | None = None, **params):
        self.step, self.inputs, self.outputs, self.params = step, dict(inputs), dict(outputs or {}), params

    @property
    def name(self) -> str:
        return self.step if isinstance(self.step, str) else spec_of(get_step(self.step)).name

    def to_dict(self) -> dict:
        if callable(self.step) and spec_of(get_step(self.step)).fn.__module__ == "__main__":
            raise ValueError(f"step {self.name!r} is defined in __main__; a chain using it cannot rerun elsewhere")
        out = {"step": self.name, "inputs": self.inputs}
        if self.outputs:
            out["outputs"] = self.outputs
        return out | {k: _plain(v) for k, v in self.params.items()}

    @classmethod
    def from_dict(cls, d: Mapping) -> PlanStep:
        d = dict(d)
        return cls(d.pop("step"), inputs=d.pop("inputs"), outputs=d.pop("outputs", None), **d)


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


@dataclass
class _Obj:
    kind: str
    fields: set[Field]
    has_raw: bool = False


class Plan:
    """A chain.

    Parameters
    ----------
    inputs
        Object name -> a store path (AnnData base or DataFrame), ``[base, *output stores]``, or an in-memory AnnData
        or DataFrame.
    steps
        :class:`PlanStep` objects, or their dicts as in ``chain.yml``.
    write
        Object name -> where it goes. An AnnData input on disk gets one output store with the fields the chain added;
        a new AnnData or an in-memory one is written whole; a DataFrame as a zarr DataFrame.
    """

    def __init__(self, inputs: Mapping[str, Any], steps, write: Mapping[str, str | Path] | None = None) -> None:
        self.inputs = dict(inputs)
        self.steps = [s if isinstance(s, PlanStep) else PlanStep.from_dict(s) for s in steps]
        self.write = dict(write or {})

    @classmethod
    def load(cls, path: str | Path) -> Plan:
        """A chain from YAML; relative paths are relative to the file."""
        path = Path(path)
        d = yaml.safe_load(path.read_text())
        rel = lambda p: str(p) if Path(p).is_absolute() else str(path.parent / p)
        inputs = {k: [rel(p) for p in v] if isinstance(v, list) else rel(v) for k, v in d["inputs"].items()}
        return cls(inputs, d["steps"], {k: rel(v) for k, v in (d.get("write") or {}).items()})

    def to_dict(self, relative_to: str | Path | None = None) -> dict:
        """Serialize the chain as plain data.

        The chain as plain data; paths absolute, or relative to ``relative_to`` (what :meth:`load` expects of a
        file in that folder).
        """
        for name, src in self.inputs.items():
            if not isinstance(src, str | Path | list):
                raise ValueError(f"input {name!r} is an in-memory {type(src).__name__}; write it to a store first")

        def where(p) -> str:
            p = Path(p).resolve()
            return str(p) if relative_to is None else os.path.relpath(p, Path(relative_to).resolve())

        inputs = {k: [where(p) for p in v] if isinstance(v, list) else where(v) for k, v in self.inputs.items()}
        out = {"inputs": inputs, "steps": [s.to_dict() for s in self.steps]}
        return out | ({"write": {k: where(v) for k, v in self.write.items()}} if self.write else {})

    def to_yaml(self, path: str | Path) -> None:
        """Write the chain to ``path``, its paths relative to the file, so :meth:`load` reads it back as it was."""
        Path(path).write_text(yaml.safe_dump(self.to_dict(relative_to=Path(path).parent), sort_keys=False))

    def _meta(self, src) -> _Obj:
        if isinstance(src, ad.AnnData):
            return _Obj("anndata", fields_of(src), src.raw is not None)
        if isinstance(src, pd.DataFrame):
            return _Obj("dataframe", columns_of(src))
        base, *stores = src if isinstance(src, list) else [src]
        if kind_of(base) == "dataframe":
            return _Obj("dataframe", dataframe_columns(base))
        view = View(base, stores)
        return _Obj("anndata", view.fields, view.has_raw)

    def check(self) -> list[Declaration]:
        """Validate the chain using metadata and declarations.

        Check the whole chain from metadata and declarations; no data is read. Raises :class:`PlanError` listing
        every problem, else returns the resolved steps.
        """
        errors: list[str] = []
        objs: dict[str, _Obj] = {}
        for name, src in self.inputs.items():
            try:
                objs[name] = self._meta(src)
            except (OSError, ValueError, KeyError) as e:
                errors.append(f"input {name!r}: {e}")
        decls = []
        for i, s in enumerate(self.steps, 1):
            where = f"step {i} ({s.name})"
            try:
                decl = declare(s.step, s.params)
            except (KeyError, TypeError, ValueError) as e:
                errors.append(f"{where}: {e}")
                continue
            decls.append(decl)
            errors += [f"{where}: {e}" for e in self._check_step(s, decl, objs)]
        errors += [f"write: no object {n!r}" for n in self.write if n not in objs]
        errors += [f"write: {p} exists; outputs are written once" for p in self.write.values() if Path(p).exists()]
        if errors:
            raise PlanError("\n".join(errors))
        return decls

    @staticmethod
    def _check_step(s: PlanStep, decl: Declaration, objs: dict[str, _Obj]) -> list[str]:
        spec, errors = decl.spec, []
        if extra := set(s.inputs) - set(spec.inputs):
            errors.append(f"has no inputs {sorted(extra)}; its inputs are {list(spec.inputs)}")
        if extra := set(s.outputs) - set(decl.new):
            errors.append(f"has no new outputs {sorted(extra)}; they are {list(decl.new)}")
        for k, axis in MASK_AXES.items():
            if decl.params.get(k) is not None and decl.params[k][0] != axis:
                errors.append(f"{k} is a {axis} field, got {show(decl.params[k])}")
        bound: dict[str, _Obj] = {}
        for inp, d in spec.inputs.items():
            name = s.inputs.get(inp)
            if name is None:
                errors.append(f"input {inp!r} is not bound to an object")
            elif name not in objs:
                errors.append(f"input {inp!r}: no object {name!r} (have {sorted(objs)})")
            elif objs[name].kind != d.kind:
                errors.append(f"input {inp!r}: {name!r} is a {objs[name].kind}, the step takes a {d.kind}")
            else:
                bound[inp] = objs[name]
                if decl.reads[inp] == ALL and objs[name].has_raw:
                    errors.append(RAW_ERROR)
                reads = decl.requires.get(inp, ()) if decl.reads[inp] == ALL else decl.reads[inp]
                if missing := [show(f) for f in reads if f not in objs[name].fields]:
                    errors.append(f"reads {missing} of {name!r}, which no input or earlier step provides")
        for inp, writes in decl.writes.items():
            if inp in bound:
                if clash := [show(f) for f in writes if f in bound[inp].fields]:
                    errors.append(f"would overwrite {clash} of {s.inputs[inp]!r}")
                bound[inp].fields |= set(writes)
        for out, (kind, fields) in decl.new.items():
            if isinstance(fields, same_as):
                fields = bound[fields.name].fields if fields.name in bound else set()
            objs[s.outputs.get(out, out)] = _Obj(kind, set(fields))
        return errors

    def run(self) -> dict[str, Any]:
        """Check, then run every step in memory in one process; write ``write``. Returns the objects by name.

        In-memory inputs are written into, as a step called directly writes into its AnnData; pass copies to keep the
        originals.
        """
        decls = self.check()
        needed = self._needed(decls)
        state: dict[str, Any] = {}
        bases: dict[str, View] = {}
        for name, src in self.inputs.items():
            if isinstance(src, ad.AnnData | pd.DataFrame):
                state[name] = src
                continue
            base, *stores = src if isinstance(src, list) else [src]
            if kind_of(base) == "dataframe":
                state[name] = read_dataframe(base)
            else:
                view = bases[name] = View(base, stores)
                want = needed.get(name, [])  # what steps read, minus what earlier steps make
                state[name] = view.read(want if want == "*" else [f for f in want if f in view.fields])
        added: dict[str, set[Field]] = {n: set() for n in state}
        for s, decl in zip(self.steps, decls, strict=True):
            new_fields, new = call(decl, {inp: state[name] for inp, name in s.inputs.items()})
            for inp, values in new_fields.items():
                for f, value in values.items():
                    put(state[s.inputs[inp]], f, value)
                added[s.inputs[inp]] |= set(values)
            for out, obj in new.items():
                name = s.outputs.get(out, out)
                state[name], added[name] = obj, set()
                bases.pop(name, None)
        chain = self._provenance()
        for name, path in self.write.items():
            obj = state[name]
            if isinstance(obj, pd.DataFrame):
                write_dataframe(path, obj)
            elif name in bases:
                values = {f: get(obj, f) for f in sorted(added[name], key=show)}
                write_store(path, obj.obs_names, obj.var_names, values, base=bases[name].hash, step={"chain": chain})
            else:
                write_base(path, obj)
        return state

    def _needed(self, decls: list[Declaration]) -> dict[str, list[Field] | str]:
        """Per AnnData input on disk: the fields steps read before anything replaces it (``"*"`` for all)."""
        needed: dict[str, Any] = {n: set() for n in self.inputs}
        replaced: set[str] = set()
        for s, decl in zip(self.steps, decls, strict=True):
            for inp, name in s.inputs.items():
                if name in replaced or name not in needed or needed[name] == ALL:
                    continue
                reads = decl.reads[inp]
                needed[name] = ALL if reads == ALL else needed[name] | set(reads)  # type: ignore[operator]
            replaced |= {s.outputs.get(o, o) for o in decl.new}
        return {n: "*" if v == ALL else sorted(v, key=show) for n, v in needed.items()}

    def _provenance(self) -> dict | None:
        try:
            return self.to_dict()
        except (ValueError, TypeError):  # in-memory inputs, __main__ steps, unwritable parameters: nothing to record
            return None
