"""Plans and chains.

A :class:`Plan` is steps over named objects, checked as a whole before anything runs, then run in memory in one
process; its ``write`` is where data leaves memory, field by field. A :class:`Chain` is plans in order: a later plan
reads what an earlier one wrote, so data passes between steps in memory and between plans through stores.

A name means one object throughout: a step's new output takes a name no object has yet, and a later plan refers to an
earlier plan's object by that same name.
"""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anndata as ad
import pandas as pd
import yaml

from annchain._anndata import field_satisfies
from annchain._fields import RAW_ERROR, Field, afield, columns_of, fields_of, get, put, show
from annchain._io import (
    View,
    _fingerprint,
    _paths,
    _recorded,
    base_hash,
    dataframe_columns,
    kind_of,
    read_dataframe,
    remove_written,
    taken,
    write_artifact,
    write_base,
    write_dataframe,
    write_store,
)
from annchain._run import call
from annchain._step import ALL, Declaration, _plain, declare, get_step, same_as, spec_of
from annchain.types import forms_of, is_typed_source, open_typed, opener_of, writer_type


class PlanError(ValueError):
    """Every problem the planner found, one per line."""


class PlanStep:
    """Bind a step to named inputs and outputs.

    One step of a plan: which step, which objects it takes (``inputs``: step input -> object name), what its new
    outputs are called (``outputs``, default their own names; names no object has yet), and its parameters.
    """

    def __init__(
        self,
        step,
        *,
        inputs: Mapping[str, str],
        outputs: Mapping[str, str] | None = None,
        impl: str | None = None,
        **params,
    ):
        self.step, self.inputs, self.outputs, self.params = step, dict(inputs), dict(outputs or {}), params
        self.impl = impl

    @property
    def name(self) -> str:
        return self.step if isinstance(self.step, str) else spec_of(get_step(self.step)).name

    def to_dict(self) -> dict:
        if callable(self.step) and spec_of(get_step(self.step)).fn.__module__ == "__main__":
            raise ValueError(f"step {self.name!r} is defined in __main__; a chain using it cannot rerun elsewhere")
        out = {"step": self.name, "inputs": self.inputs}
        if self.outputs:
            out["outputs"] = self.outputs
        if self.impl is not None:
            out["impl"] = self.impl
        return out | {k: _plain(v) for k, v in self.params.items()}

    @classmethod
    def from_dict(cls, d: Mapping) -> PlanStep:
        d = dict(d)
        return cls(d.pop("step"), inputs=d.pop("inputs"), outputs=d.pop("outputs", None), **d)


@dataclass(frozen=True)
class Target:
    """Where an object goes: ``path``, holding ``fields`` (``None``: every field the plan added, or the whole object)."""

    path: str
    fields: tuple[Field, ...] | None = None


def _targets(spec: Any) -> list[Target]:
    """``write`` values: a path, ``{path, fields}``, or a list of either."""
    out = []
    for t in spec if isinstance(spec, list) else [spec]:
        if isinstance(t, str | Path):
            out.append(Target(str(t)))
        elif isinstance(t, Target):
            out.append(t)
        elif isinstance(t, Mapping) and "path" in t and set(t) <= {"path", "fields"}:
            fields = t.get("fields")
            out.append(Target(str(t["path"]), None if fields is None else tuple(afield(f) for f in fields)))
        else:
            raise ValueError(f"a write target is a path or {{path, fields}}, got {t!r}")
    return out


def _is_ref(src: Any) -> bool:
    """An input that is the object of the same name an earlier plan of the chain writes: ``{plan: prep}``."""
    return isinstance(src, Mapping) and not is_typed_source(src)


def _opener_kwargs(src: Mapping) -> Mapping[str, Any]:
    kwargs = src.get("kwargs", {})
    if not isinstance(kwargs, Mapping) or any(not isinstance(key, str) for key in kwargs):
        raise ValueError("typed input kwargs must be a mapping with string keys")
    return kwargs


@dataclass
class _Obj:
    """What the planner knows of an object: its kind and fields, and where it lives."""

    kind: str
    fields: set[Field]
    has_raw: bool = False
    added: set[Field] = field(default_factory=set)
    forms: tuple[str, ...] = ()
    view: View | None = None
    reads: set[Field] | str = field(default_factory=set)
    modes: dict[Field, str | bool] = field(default_factory=dict)
    artifact_type: str | None = None


class Plan:
    """Steps over named objects, run in memory in one process.

    Parameters
    ----------
    inputs
        Object name -> a store path (AnnData base or DataFrame), ``[base, *output stores]``, an in-memory AnnData or
        DataFrame, or, in a :class:`Chain`, ``{plan: <name>}``: the object of the same name an earlier plan writes.
    steps
        :class:`PlanStep` objects, or their dicts as in ``chain.yml``.
    write
        Object name -> a path, ``{path, fields}``, or a list of them. An AnnData input on disk gets output stores:
        each target holds its ``fields`` (fields the plan added), or every added field no other target names; added
        fields no target takes are intermediates, never written. A new AnnData or a DataFrame is written whole.
        A plan whose targets all exist, recording this same plan and the same inputs, is done: running it again
        does nothing.
    """

    def __init__(self, inputs: Mapping[str, Any], steps, write: Mapping[str, Any] | None = None) -> None:
        self.inputs = dict(inputs)
        self.steps = [s if isinstance(s, PlanStep) else PlanStep.from_dict(s) for s in steps]
        self.write = {name: _targets(spec) for name, spec in (write or {}).items()}

    @classmethod
    def from_dict(cls, d: Mapping, folder: str | Path | None = None) -> Plan:
        """A plan from its dict; relative paths are relative to ``folder``."""
        if extra := set(d) - {"inputs", "steps", "write"}:
            raise ValueError(f"a plan has inputs, steps and write, not {sorted(extra)}")

        def rel(p):
            return str(p) if folder is None or Path(p).is_absolute() else str(Path(folder) / p)

        def src(v):
            if is_typed_source(v):
                return {**v, "path": rel(v["path"])}
            return dict(v) if _is_ref(v) else [rel(p) for p in v] if isinstance(v, list) else rel(v)

        write = {k: [Target(rel(t.path), t.fields) for t in _targets(v)] for k, v in (d.get("write") or {}).items()}
        return cls({k: src(v) for k, v in d["inputs"].items()}, d["steps"], write)

    @classmethod
    def load(cls, path: str | Path) -> Plan:
        """A plan from YAML; relative paths are relative to the file. A file of several plans is a :class:`Chain`."""
        d = yaml.safe_load(Path(path).read_text())
        if "plans" in d:
            raise ValueError(f"{path} holds several plans; load it with annchain.Chain.load")
        return cls.from_dict(d, Path(path).parent)

    def to_dict(self, relative_to: str | Path | None = None) -> dict:
        """Serialize the plan as plain data.

        Paths are absolute, or relative to ``relative_to`` (what :meth:`load` expects of a file in that folder).
        """
        for name, src in self.inputs.items():
            if not (isinstance(src, str | Path | list) or _is_ref(src) or is_typed_source(src)):
                raise ValueError(f"input {name!r} is an in-memory {type(src).__name__}; write it to a store first")

        def where(p) -> str:
            p = Path(p).resolve()
            return str(p) if relative_to is None else os.path.relpath(p, Path(relative_to).resolve())

        def place(v):
            if is_typed_source(v):
                return {**v, "path": where(v["path"])}
            return dict(v) if _is_ref(v) else [where(p) for p in v] if isinstance(v, list) else where(v)

        def target(t: Target):
            return where(t.path) if t.fields is None else {"path": where(t.path), "fields": [list(f) for f in t.fields]}

        out = {"inputs": {k: place(v) for k, v in self.inputs.items()}, "steps": [s.to_dict() for s in self.steps]}
        write = {k: target(ts[0]) if len(ts) == 1 else [target(t) for t in ts] for k, ts in self.write.items()}
        return out | ({"write": write} if write else {})

    def to_yaml(self, path: str | Path) -> None:
        """Write the plan to ``path``, its paths relative to the file, so :meth:`load` reads it back as it was."""
        Path(path).write_text(yaml.safe_dump(self.to_dict(relative_to=Path(path).parent), sort_keys=False))

    @staticmethod
    def _meta(src) -> _Obj:
        """What the planner sees of an input."""
        if is_typed_source(src):
            _opener_kwargs(src)
            opener_of(src["type"])
            if not Path(src["path"]).exists():
                raise ValueError(f"{src['path']} does not exist")
            return _Obj("typed", set(), forms=(src["type"],))
        if _is_ref(src):
            raise ValueError(f"is plan {src.get('plan')!r}'s; run this plan within an annchain.Chain")
        if isinstance(src, ad.AnnData):
            return _Obj("anndata", fields_of(src), src.raw is not None)
        if isinstance(src, pd.DataFrame):
            return _Obj("dataframe", columns_of(src))
        if not isinstance(src, str | Path | list):
            if found := forms_of(src):
                return _Obj("typed", set(), forms=found)
            raise ValueError(f"unsupported input value {type(src).__name__}")
        base, *stores = src if isinstance(src, list) else [src]
        if kind_of(base) == "dataframe":
            return _Obj("dataframe", dataframe_columns(base))
        view = View(base, stores)
        return _Obj("anndata", view.fields, view.has_raw, view=view)

    def done(self) -> bool:
        """Whether every target exists and records this plan, run on the same inputs.

        Raises :class:`PlanError` if only some exist, or some were written by something else, or by this plan from
        inputs that have changed since: outputs are written once.
        """
        paths = [t.path for ts in self.write.values() for t in ts]
        existing = [p for p in paths if taken(p)]
        if not existing:
            return False
        record = self._provenance()
        recorded = {p: _recorded(p) for p in existing}
        if record is not None and all(
            isinstance(r, dict) and {k: v for k, v in r.items() if k != "implementations"} == record
            for r in recorded.values()
        ):
            if len(existing) == len(paths):
                return True
            raise PlanError(f"write: only {existing} of this plan's targets exist; remove them to run it again")
        problems = []
        for p, r in recorded.items():
            if record is not None and isinstance(r, dict) and r.get("plan") == record["plan"]:
                problems.append(
                    f"write: {p} was written by this plan from inputs that changed since; remove it to rerun"
                )
            else:
                problems.append(f"write: {p} exists; outputs are written once")
        raise PlanError("\n".join(problems))

    def check(self) -> list[Declaration]:
        """Check the whole plan from metadata and declarations; no data is read.

        Raises :class:`PlanError` listing every problem, else returns the resolved steps.
        """
        return self._checked()[0]

    def _checked(self, *, bound: list[Declaration] | None = None) -> tuple[list[Declaration], dict[str, _Obj], bool]:
        decls, errors, objs, done = self._simulate(bound=bound)
        if errors:
            raise PlanError("\n".join(errors))
        return decls, objs, done

    def _simulate(
        self, metas: Mapping[str, _Obj] | None = None, *, bound: list[Declaration] | None = None
    ) -> tuple[list[Declaration], list[str], dict[str, _Obj], bool]:
        """Walk the plan on what is known of its inputs.

        ``metas`` stand in for looking some up. Returns the resolved steps, every problem, and the objects as the plan
        leaves them, and whether existing targets can be reused.
        """
        errors: list[str] = []
        objs: dict[str, _Obj] = {}
        if bound is None and any(is_typed_source(src) for src in self.inputs.values()):
            for step in self.steps:
                try:
                    get_step(step.step)
                except (KeyError, TypeError, ValueError):
                    continue  # Report step errors with their context below.
        for name, src in self.inputs.items():
            try:
                objs[name] = metas[name] if metas and name in metas else self._meta(src)
            except (OSError, ValueError, KeyError) as e:
                errors.append(f"input {name!r}: {e}")
        decls = []
        for i, s in enumerate(self.steps, 1):
            where = f"step {i} ({s.name})"
            try:
                decl = bound[i - 1] if bound is not None else declare(s.step, s.params).for_impl(s.impl)
            except (KeyError, TypeError, ValueError) as e:
                errors.append(f"{where}: {e}")
                continue
            decls.append(decl)
            errors += [f"{where}: {e}" for e in self._check_step(s, decl, objs)]
        errors += self._check_write(objs)
        done = False
        try:
            done = self.done()
        except PlanError as error:
            errors.extend(str(error).splitlines())
        if not errors:
            errors.extend(self._check_loads(decls, objs))
            steps = list(enumerate(zip(self.steps, decls, strict=True)))
            readers: dict[tuple, list[tuple[int, Declaration, str]]] = defaultdict(list)
            for index, (step, decl) in steps:
                for port, obj in step.inputs.items():
                    reads = decl.reads[port]
                    fields = (None,) if decl.spec.inputs[port].kind == "typed" else (ALL,) if reads == ALL else reads
                    for f in fields:
                        readers[obj, f].append((index, decl, port))
            for index, (step, decl) in steps:
                try:
                    self._compatible_outputs(index, step, decl, objs, readers)
                except PlanError as error:
                    errors.append(str(error))
        return decls, errors, objs, done

    @staticmethod
    def _check_step(s: PlanStep, decl: Declaration, objs: dict[str, _Obj]) -> list[str]:
        spec, errors = decl.spec, []
        if extra := set(s.inputs) - set(spec.inputs):
            errors.append(f"has no inputs {sorted(extra)}; its inputs are {list(spec.inputs)}")
        if extra := set(s.outputs) - set(decl.new):
            errors.append(f"has no new outputs {sorted(extra)}; they are {list(decl.new)}")
        bound_names = [s.inputs[i] for i in spec.inputs if i in s.inputs]
        if len(set(bound_names)) != len(bound_names):
            errors.append("binds one object to two of its inputs")
        targets = [s.outputs.get(name, name) for name in decl.new]
        if len(set(targets)) != len(targets):
            errors.append("multiple outputs bind to the same object")
        if taken := sorted(set(targets) & set(objs)):
            errors.append(f"new objects {taken} would take names in use; a name means one object, give it another")
        bound: dict[str, _Obj] = {}
        for inp, d in spec.inputs.items():
            name = s.inputs.get(inp)
            if name is None:
                errors.append(f"input {inp!r} is not bound to an object")
            elif name not in objs:
                errors.append(f"input {inp!r}: no object {name!r} (have {sorted(objs)})")
            elif objs[name].kind != d.kind:
                errors.append(f"input {inp!r}: {name!r} is a {objs[name].kind}, the step takes a {d.kind}")
            elif d.kind == "typed" and not set(objs[name].forms).intersection(accepted := decl._forms("accepts", inp)):
                errors.append(f"input {inp!r}: {name!r} has types {objs[name].forms}, expected {accepted!r}")
            else:
                bound[inp] = objs[name]
                if decl.reads[inp] == ALL and objs[name].has_raw:
                    errors.append(RAW_ERROR)
                reads = decl.requires.get(inp, ()) if decl.reads[inp] == ALL else decl.reads[inp]
                if missing := [show(f) for f in reads if f not in objs[name].fields]:
                    errors.append(f"reads {missing} of {name!r}, which no input or earlier step provides")
        for out, (kind, fields) in decl.new.items():
            if isinstance(fields, same_as):
                fields = bound[fields.name].fields if fields.name in bound else set()
            objs.setdefault(
                s.outputs.get(out, out),
                _Obj(
                    kind,
                    set() if kind == "typed" else set(fields),
                    forms=decl._forms("produces", out) if kind == "typed" else (),
                ),
            )
        for inp, writes in decl.writes.items():
            if inp in bound:
                if clash := [show(f) for f in writes if f in bound[inp].fields]:
                    errors.append(f"would overwrite {clash} of {s.inputs[inp]!r}")
                bound[inp].fields |= set(writes)
                bound[inp].added |= set(writes)
        return errors

    def _write_targets(self, name: str, added: set[Field]) -> list[Target]:
        """Resolve catch-all output stores. Only whole-object targets retain fields=None."""
        targets = self.write[name]
        if name not in self.inputs:
            return targets
        if not isinstance(self.inputs[name], str | Path | list) and all(t.fields is None for t in targets):
            return targets
        named = {f for t in targets for f in t.fields or ()}
        return [t if t.fields is not None else Target(t.path, tuple(sorted(added - named, key=show))) for t in targets]

    def _check_write(self, objs: dict[str, _Obj]) -> list[str]:
        errors: list[str] = []
        paths = [str(Path(t.path).resolve()) for ts in self.write.values() for t in ts]
        if repeated := sorted(p for p, count in Counter(paths).items() if count > 1):
            errors.append(f"write: {repeated} are targets more than once")
        for name, targets in self.write.items():
            if name not in objs:
                errors.append(f"write: no object {name!r}")
                continue
            if not targets:
                errors.append(f"write: {name!r} has no targets; omit the entry or supply a path")
                continue
            obj = objs[name]
            if obj.kind == "typed":
                if name in self.inputs or len(targets) != 1 or targets[0].fields is not None:
                    errors.append(f"write: {name!r} must be a new typed output written whole to one path")
                else:
                    try:
                        obj.artifact_type = writer_type(obj.forms, f"write: {name!r}")
                    except ValueError as error:
                        errors.append(str(error))
                continue
            named = [t for t in targets if t.fields is not None]
            if obj.kind == "dataframe" and name in self.inputs:
                errors.append(
                    f"write: {name!r} is a DataFrame input; steps add nothing to it, there is nothing to write"
                )
                continue
            if name not in self.inputs and (named or len(targets) > 1):
                errors.append(f"write: {name!r} is a new object, written whole to one path without fields")
                continue
            if len(targets) - len(named) > 1:
                errors.append(f"write: only one target of {name!r} may take every added field")
            listed = [f for t in named for f in t.fields or ()]
            if repeated_fields := sorted(show(f) for f, count in Counter(listed).items() if count > 1):
                errors.append(f"write: {repeated_fields} of {name!r} go to more than one target")
            if not_added := sorted({show(f) for f in listed if f not in obj.added}):
                errors.append(f"write: {not_added} of {name!r} are not made by this plan")
        return errors

    def run(self) -> dict[str, Any]:
        """Check, then run every step in memory in one process, and write ``write``.

        Returns the objects by name (none when the plan is done already).

        In-memory inputs are written into, as a step called directly writes into its AnnData; pass copies to keep the
        originals.
        """
        decls, objs, done = self._checked()
        if done:
            return {}
        record = self._provenance()
        if record is not None and any(
            decl.spec.alternatives or s.impl for s, decl in zip(self.steps, decls, strict=True)
        ):
            record["implementations"] = [decl.implementation.name for decl in decls]
        return self._execute(decls, objs, record)

    def _execute(
        self, decls: list[Declaration], objs: dict[str, _Obj], record: dict | None, *, project_tables: bool = False
    ) -> dict[str, Any]:
        """Load, execute and publish a checked plan."""
        state: dict[str, Any] = {}
        bases: dict[str, View] = {}
        for name, src in self.inputs.items():
            if is_typed_source(src):
                state[name] = open_typed(src["type"], src["path"], **_opener_kwargs(src))
                continue
            if not isinstance(src, str | Path | list):
                state[name] = src
                continue
            info = objs[name]
            if info.view is None:
                columns = sorted(f[0] for f in info.reads) if project_tables and isinstance(info.reads, set) else None
                state[name] = read_dataframe(src[0] if isinstance(src, list) else src, columns)
            else:
                view = bases[name] = info.view
                want = ALL if info.reads == ALL else sorted(view.fields.intersection(info.reads), key=show)
                state[name] = view._read(want, modes=info.modes)
        added: dict[str, set[Field]] = {n: set() for n in state}
        cache: dict[tuple[int, Field], Any] = {}
        for s, decl in zip(self.steps, decls, strict=True):
            new_fields, new = call(
                decl,
                {inp: state[name] for inp, name in s.inputs.items()},
                cache=cache,
            )
            for inp, values in new_fields.items():
                for f, value in values.items():
                    put(state[s.inputs[inp]], f, value)
                added[s.inputs[inp]] |= set(values)
            for out, obj in new.items():
                name = s.outputs.get(out, out)
                state[name], added[name] = obj, set()
        written = []
        destinations = {name: self._write_targets(name, added[name]) for name in self.write}

        try:
            for name, targets in destinations.items():
                obj = state[name]
                artifact_type = objs[name].artifact_type
                base = None
                for target in targets:
                    if artifact_type is not None:
                        write_artifact(target.path, obj, artifact_type)
                    elif isinstance(obj, pd.DataFrame):
                        write_dataframe(target.path, obj, step=record)
                    elif target.fields is None:
                        write_base(target.path, obj, step=record)
                    else:
                        if base is None:
                            base = bases[name].hash if name in bases else base_hash(obj.obs_names, obj.var_names)
                        write_store(
                            target.path,
                            obj.obs_names,
                            obj.var_names,
                            {f: get(obj, f) for f in target.fields},
                            base=base,
                            step=record,
                        )
                    written.append(target.path)
        except BaseException:  # leave nothing of this run behind
            for path in written:
                remove_written(path)
            raise
        return state

    def written(self, name: str) -> str | list[str] | dict[str, str]:
        """Where object ``name`` is once the plan has run, from the plan alone; nothing is read.

        ``[base, *stores]`` for an input on disk (its stores plus this plan's), or the one path a new object is written
        whole to. A typed artifact has a type and path.
        """
        targets = self.write.get(name)
        if not targets:
            raise ValueError(f"the plan does not write {name!r}")
        src = self.inputs.get(name)
        if isinstance(src, str | Path | list):
            return [*(src if isinstance(src, list) else [src]), *(t.path for t in targets)]
        if name in self.inputs and any(t.fields is not None for t in targets):
            raise ValueError(f"{name!r} came from memory and is written as stores without a base on disk")
        if type_id := self._artifact_type(name):
            return {"type": type_id, "path": targets[0].path}
        return targets[0].path

    def _artifact_type(self, name: str) -> str | None:
        if name not in self.inputs:
            for step in self.steps:
                try:
                    spec = spec_of(get_step(step.step))
                except (KeyError, TypeError):
                    continue  # The upstream plan check reports the unknown step.
                for port, output in spec.outputs.items():
                    if output.kind == "typed" and step.outputs.get(port, port) == name:
                        decl = declare(step.step, step.params).for_impl(step.impl)
                        return writer_type(decl._forms("produces", port), f"write: {name!r}")
        return None

    def _compatible_outputs(self, index, step, decl, objs, readers):
        """Check declared handoffs for the selected producer."""
        producer = decl.implementation.name
        writes = {(name, f): step.inputs[name] for name, fields in decl.writes.items() for f in fields}
        for name, (kind, fields) in decl.new.items():
            obj = step.outputs.get(name, name)
            if kind == "typed":
                writes[name, None] = obj
            elif kind == "anndata":
                original = objs[obj].fields - objs[obj].added if isinstance(fields, same_as) else fields
                writes.update({(name, f): obj for f in original})
        for (port, f), obj in writes.items():
            produced = decl._forms("produces", port, f)
            if not produced:
                continue
            edges = readers.get((obj, f), ())
            if f is not None and (whole := readers.get((obj, ALL), ())):
                edges = (*edges, *whole)
            possible = set(produced)
            for reader_index, read_decl, inp in edges:
                if reader_index <= index:
                    continue
                accepted = read_decl._forms("accepts", inp, f)
                if not accepted:
                    continue
                possible = {
                    form for form in possible if (form in accepted if f is None else field_satisfies(form, accepted))
                }
                if not possible:
                    raise PlanError(
                        f"{decl.name}/{producer}: {obj!r} output {f or port!r} declares {produced}, "
                        f"incompatible with later readers through {read_decl.name}/{read_decl.implementation.name} "
                        f"accepting {accepted}"
                    )

    def _check_loads(self, decls: list[Declaration], objs: dict[str, _Obj]) -> list[str]:
        """Resolve the load of stored inputs once, including all their readers' requirements."""
        requirements: dict[str, dict[Field, list[tuple[str, tuple[str, ...]]]]] = defaultdict(lambda: defaultdict(list))
        for s, decl in zip(self.steps, decls, strict=True):
            for inp, name in s.inputs.items():
                info = objs[name]
                if info.view is None and info.kind != "dataframe":
                    continue
                reads = decl.reads[inp]
                if reads == ALL:
                    info.reads = ALL
                elif isinstance(info.reads, set):
                    info.reads.update(reads)
                if info.view is not None:
                    for f, forms in decl._field_forms("accepts", inp):
                        requirements[name][f].append((f"{decl.name}/{decl.implementation.name}", forms))
        errors = []
        for name, by_field in requirements.items():
            info = objs[name]
            assert info.view is not None
            try:
                info.modes = info.view._load_modes(by_field, whole=info.reads == ALL)
            except (OSError, ValueError, KeyError) as error:
                errors.append(f"input {name!r}: {error}")
        return errors

    def _provenance(self) -> dict | None:
        """What wrote a plan's targets: the plan, and what it read (see :func:`_fingerprint`)."""
        try:
            plan = self.to_dict()
        except (ValueError, TypeError):  # in-memory inputs, __main__ steps, unwritable parameters: nothing to record
            return None
        if any(is_typed_source(v) for v in self.inputs.values()):
            return None  # Typed inputs do not yet define resume fingerprints.
        try:
            for s in self.steps:
                spec_of(get_step(s.step)).resolve(s.impl)
        except (KeyError, TypeError, ValueError):
            return None  # The plan checker reports invalid implementation declarations.
        return {"plan": plan, "read": self._read_records()}

    def _read_records(self) -> dict[str, list[Any]]:
        return {
            name: [{**src, "path": str(src["path"])}]
            if is_typed_source(src)
            else [_fingerprint(path) for path in _paths(src)]
            for name, src in self.inputs.items()
        }


class Chain:
    """Plans in order, passing data between them through the stores they write.

    A plan's input ``{plan: prep}`` is the object of that same name plan ``prep`` writes: its base and stores, or the
    store it is written whole to. Steps pass data in memory within a plan; plans pass it through
    those stores, so each plan can be its own process.

    Parameters
    ----------
    plans
        Plan name -> :class:`Plan` or its dict, in the order they run.
    """

    def __init__(self, plans: Mapping[str, Plan | Mapping]) -> None:
        self.plans = {k: p if isinstance(p, Plan) else Plan.from_dict(p) for k, p in plans.items()}
        self.staged: dict[tuple[str, str], Any] = {}
        """``(plan, input) -> path or [base, *stores]``: where a reference is found instead, e.g. the copies a
        workflow engine staged; the reference still says whose object it is."""

    @classmethod
    def load(cls, path: str | Path) -> Chain:
        """Load a chain from YAML.

        ``plans: {name: {inputs, steps, write}, ...}``, or one plan's ``inputs, steps, write`` (a chain of that one
        plan, named ``main``). Relative paths are relative to the file.
        """
        d = yaml.safe_load(Path(path).read_text())
        folder = Path(path).parent
        if "plans" not in d:
            return cls({"main": Plan.from_dict(d, folder)})
        if extra := set(d) - {"plans"}:
            raise ValueError(f"a chain of several plans has only 'plans', not {sorted(extra)}")
        return cls({k: Plan.from_dict(p, folder) for k, p in d["plans"].items()})

    def to_yaml(self, path: str | Path) -> None:
        """Write the chain to ``path``, its paths relative to the file."""
        folder = Path(path).parent
        plans = {k: p.to_dict(relative_to=folder) for k, p in self.plans.items()}
        Path(path).write_text(yaml.safe_dump({"plans": plans}, sort_keys=False))

    def resolved(self, name: str) -> Plan:
        """Plan ``name`` with its references replaced by the paths the earlier plans write."""
        plan, order = self.plans[name], list(self.plans)
        inputs = {}
        for key, src in plan.inputs.items():
            if _is_ref(src):
                other = self._earlier(name, key, src, order)
                options = src.get("kwargs")
                upstream = self.resolved(other)
                staged = self.staged.get((name, key))
                if staged is None:
                    src = upstream.written(key)
                elif isinstance(staged, str | Path) and (type_id := upstream._artifact_type(key)):
                    src = {"type": type_id, "path": str(staged)}
                else:
                    src = staged
                if options is not None:
                    if not is_typed_source(src):
                        raise PlanError(f"plan {name!r}: input {key!r} can only use opener kwargs on a typed artifact")
                    src = {"kwargs": options, **src}
            inputs[key] = src
        return Plan(inputs, plan.steps, {k: list(ts) for k, ts in plan.write.items()})

    def _earlier(self, name: str, key: str, src: Mapping, order: list[str]) -> str:
        if not {"plan"} <= src.keys() <= {"plan", "kwargs"}:
            raise PlanError(f"plan {name!r}: input {key!r} is {{plan: <name>}}, the object of the same name; got {src}")
        try:
            _opener_kwargs(src)
        except ValueError as error:
            raise PlanError(f"plan {name!r}: input {key!r}: {error}") from error
        other = src["plan"]
        if other not in self.plans or order.index(other) >= order.index(name):
            raise PlanError(f"plan {name!r}: input {key!r} refers to {other!r}, which is not an earlier plan")
        if key not in self.plans[other].write:
            raise PlanError(f"plan {name!r}: input {key!r}: plan {other!r} does not write {key!r}")
        return other

    def check(self, only: str | None = None) -> dict[str, list[Declaration]]:
        """Check every plan before anything runs, or only plan ``only``.

        For the whole chain, references are checked against what the earlier plans will write, from their
        declarations, not from stores that may not exist yet; a plan depending on one with problems is not checked
        further. For one plan, its references must already be written (or staged), and are read like any input.
        """
        if only is not None:
            return {only: self._check_alone(only)}
        errors: list[str] = []
        out: dict[str, list[Declaration]] = {}
        after: dict[str, dict[str, _Obj]] = {}  # per plan: its objects as it leaves them
        defined: dict[str, str] = {}  # object name -> the plan that defines it
        broken: set[str] = set()  # plans with problems: what they leave is unknown
        written: dict[str, str] = {}  # target path -> the plan writing it
        order = list(self.plans)
        for name, plan in self.plans.items():
            for path in (str(Path(t.path).resolve()) for ts in plan.write.values() for t in ts):
                if path in written and written[path] != name:
                    errors.append(f"plan {name!r}: write: {path} is also plan {written[path]!r}'s target")
                written.setdefault(path, name)
            metas: dict[str, _Obj] = {}
            for key, src in plan.inputs.items():
                if not _is_ref(src):
                    continue
                try:
                    other = self._earlier(name, key, src, order)
                except PlanError as e:
                    errors.append(str(e))
                    broken.add(name)
                    continue
                if (name, key) in self.staged:
                    continue  # The staged source has its own metadata.
                if other in broken:
                    broken.add(name)  # its problems are reported; this plan can't be checked on top of them
                    continue
                try:
                    metas[key] = _written_meta(self.resolved(other), after[other][key], key)
                except ValueError as e:
                    errors.append(f"plan {name!r}: input {key!r}: {e}")
                    broken.add(name)
            if name in broken:
                continue
            decls, problems, objs, _ = self.resolved(name)._simulate(metas)
            errors += [f"plan {name!r}: {e}" for e in problems]
            for obj in objs:
                if obj in defined and not _is_ref(plan.inputs.get(obj)):
                    errors.append(
                        f"plan {name!r}: {obj!r} is plan {defined[obj]!r}'s object; refer to it as "
                        f"{{plan: {defined[obj]}}}, a later plan can't make its own"
                    )
                defined.setdefault(obj, name)
            if problems:
                broken.add(name)
            out[name], after[name] = decls, objs
        if errors:
            raise PlanError("\n".join(errors))
        return out

    def _check_alone(self, name: str) -> list[Declaration]:
        """Check plan ``name`` on its own, its references read from where the earlier plans wrote them (or staged)."""
        if name not in self.plans:
            raise PlanError(f"no plan {name!r}; the plans are {list(self.plans)}")
        plan = self.resolved(name)
        errors = [
            f"plan {name!r}: input {key!r} is plan {src['plan']!r}'s, which has not run: {missing} missing"
            for key, src in self.plans[name].inputs.items()
            if _is_ref(src)
            and (name, key) not in self.staged
            and (missing := [p for p in _paths(plan.inputs[key]) if not Path(p).exists()])
        ]
        if errors:
            raise PlanError("\n".join(errors))
        try:
            return plan.check()
        except PlanError as e:
            raise PlanError("\n".join(f"plan {name!r}: {line}" for line in str(e).splitlines())) from None

    def run(self, only: str | None = None) -> list[str]:
        """Check the chain (or only plan ``only``), then run each plan in order, skipping plans already done.

        Returns the plans that ran. A plan's objects are released when it ends, so each plan frees its memory.
        """
        self.check(only)
        return [name for name in self.plans if only in (None, name) and self.resolved(name).run()]


def _written_meta(plan: Plan, obj: _Obj, name: str) -> _Obj:
    """What a later plan sees of object ``name`` once ``plan`` has written it."""
    if obj.kind == "typed":
        assert obj.artifact_type is not None
        opener_of(obj.artifact_type)
        return _Obj("typed", set(), forms=(obj.artifact_type,))
    src = plan.inputs.get(name)
    if obj.kind == "dataframe" or not isinstance(src, str | Path | list):
        plan.written(name)  # raises for an in-memory input written as stores: no base on disk to read them with
        return _Obj(obj.kind, set(obj.fields), obj.has_raw)  # written whole: a new base
    selected = {f for t in plan._write_targets(name, obj.added) for f in t.fields or ()}
    return _Obj("anndata", (obj.fields - obj.added) | selected, obj.has_raw, view=obj.view)
