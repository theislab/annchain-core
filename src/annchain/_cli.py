"""``annchain``: steps and chains from a shell or a workflow engine.

  annchain run STEP --input NAME BASE [STORE ...] ... -o NAME=OUT.zarr ... [--set KEY=VALUE ...]
  annchain decl STEP [--set KEY=VALUE ...]
  annchain check CHAIN.yml
  annchain chain -f CHAIN.yml [--plan PLAN] [--input NAME=VALUE ...] [--write NAME=VALUE ...]
  annchain chain --input NAME=PATH ... [--write NAME=PATH ...] then STEP KEY=VALUE ... then STEP ...
  annchain fields BASE [STORE ...]
  annchain list

VALUEs are YAML, so a field is its JSON list: --set out='[obsm, pca]', use='[layers, null]' for X. In an inline chain, a
KEY naming one of the step's inputs binds it to an object: add_pca adata=hid use='[layers, null]' out='[obsm, pca]'.

A chain file holds one plan (inputs, steps, write) or several (plans: {name: {inputs, steps, write}}). --plan runs one
of them; --input and --write replace that plan's, e.g. with the files a workflow engine staged: --input takes a path or
[base, store, ...], --write a path (keeping the target's fields) or a list of {path, fields}.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from annchain._fields import show
from annchain._io import View
from annchain._plan import Chain, Plan, PlanError, PlanStep, Target, _is_ref, _targets
from annchain._run import run_step
from annchain._step import declare, get_step, installed, spec_of
from annchain.types import is_typed_source


def _pairs(items: list[str], what: str) -> dict:
    out = {}
    for s in items:
        key, sep, value = s.partition("=")
        if not sep or not key:
            raise SystemExit(f"{what} takes KEY=VALUE, got {s!r}")
        out[key] = value
    return out


def _inline(tokens: list[str]) -> list[PlanStep]:
    """``STEP k=v ... then STEP k=v ...`` as steps; a key naming one of the step's inputs binds it."""
    steps, segment = [], []
    for t in [*tokens, "then"]:
        if t != "then":
            segment.append(t)
            continue
        if not segment:
            raise SystemExit("an empty step between 'then's")
        name, *kv = segment
        inputs = set(spec_of(get_step(name)).inputs)
        pairs = _pairs(kv, name)
        steps.append(
            PlanStep(
                name,
                inputs={k: v for k, v in pairs.items() if k in inputs},
                outputs=yaml.safe_load(pairs.pop("outputs")) if "outputs" in pairs else None,
                **{k: yaml.safe_load(v) for k, v in pairs.items() if k not in inputs},
            )
        )
        segment = []
    return steps


def main(argv: list[str] | None = None) -> None:
    """Run the ``annchain`` command."""
    argv = sys.argv[1:] if argv is None else argv
    tokens = argv[argv.index("then") + 1 :] if "then" in argv else []
    argv = argv[: argv.index("then")] if "then" in argv else argv

    parser = argparse.ArgumentParser(
        prog="annchain", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sets = lambda p: p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p = sub.add_parser("run", help="run one step on stores")
    p.add_argument("step")
    p.add_argument("--impl", help="select an implementation")
    p.add_argument(
        "--input",
        nargs="+",
        action="append",
        default=[],
        metavar="NAME PATH",
        help="NAME BASE [STORE ...] for AnnData; NAME [TYPE] PATH or NAME '{type, path, kwargs}' for a typed artifact",
    )
    p.add_argument("-o", "--output", action="append", default=[], metavar="NAME=PATH")
    sets(p)
    p = sub.add_parser("decl", help="what a step reads and writes with these parameters, as JSON")
    p.add_argument("step")
    sets(p)
    p = sub.add_parser("check", help="check a chain, every problem at once")
    p.add_argument("chain", type=Path)
    p = sub.add_parser("chain", help="run a chain, from a file or inline (steps after 'then')")
    p.add_argument("-f", "--file", type=Path)
    p.add_argument("--plan", help="run only this plan of the file")
    p.add_argument("--input", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--write", action="append", default=[], metavar="NAME=PATH")
    p = sub.add_parser("fields", help="the fields of a base and its output stores, and where each is")
    p.add_argument("base")
    p.add_argument("stores", nargs="*")
    sub.add_parser("list", help="installed steps")
    a = parser.parse_args(argv)

    try:
        if a.command == "run":
            params = {k: yaml.safe_load(v) for k, v in _pairs(a.set, "--set").items()}
            kinds = spec_of(get_step(a.step)).inputs
            store_inputs: dict[str, list[str | Path] | str | dict] = {}
            for name, *paths in a.input:
                if name not in kinds or not paths:
                    parser.error(f"give a declared input name and path for {name!r}")
                kind = kinds[name].kind
                if kind == "anndata":
                    store_inputs[name] = paths
                elif kind == "typed" and len(paths) == 2:
                    store_inputs[name] = {"type": paths[0], "path": paths[1]}
                elif kind == "typed" and len(paths) == 1 and paths[0].lstrip().startswith("{"):
                    source = yaml.safe_load(paths[0])
                    if not is_typed_source(source):
                        parser.error(f"input {name!r} needs a typed source with type, path and optional kwargs")
                    store_inputs[name] = dict(source)
                elif len(paths) == 1:
                    store_inputs[name] = paths[0]
                else:
                    parser.error(f"input {name!r} needs one path, with an optional type for a typed input")
            run_step(a.step, store_inputs, _pairs(a.output, "-o"), params, impl=a.impl)
        elif a.command == "decl":
            params = {k: yaml.safe_load(v) for k, v in _pairs(a.set, "--set").items()}
            print(json.dumps(declare(a.step, params).to_json(), indent=2))
        elif a.command == "check":
            for plan, decls in Chain.load(a.chain).check().items():
                for d in decls:
                    out = d.to_json()
                    print(json.dumps({"plan": plan, "step": d.name, "reads": out["reads"], "writes": out["writes"]}))
        elif a.command == "chain":
            if bool(a.file) == bool(tokens):
                raise SystemExit("give a chain file (-f) or inline steps after 'then', not both")
            # values are YAML: a path, or [base, store, ...] for a view; a path, or a list of {path, fields}
            inputs = {k: yaml.safe_load(v) for k, v in _pairs(a.input, "--input").items()}
            write = {k: yaml.safe_load(v) for k, v in _pairs(a.write, "--write").items()}
            if not a.file:
                Plan(inputs, _inline(tokens), write).run()
                return
            chain = Chain.load(a.file)
            name = a.plan or (next(iter(chain.plans)) if len(chain.plans) == 1 else None)
            if (inputs or write) and name is None:
                raise SystemExit("--input and --write replace one plan's; name it with --plan")
            if name is not None and name not in chain.plans:
                raise SystemExit(f"no plan {name!r}; the plans are {list(chain.plans)}")
            if name is not None:
                target = chain.plans[name]
                if unknown := sorted(set(inputs) - set(target.inputs)):
                    raise SystemExit(f"plan {name!r} has no inputs {unknown}; they are {list(target.inputs)}")
                for key, src in inputs.items():  # a reference stays one, found where the engine staged it
                    old_source = target.inputs[key]
                    if _is_ref(old_source):
                        chain.staged[(name, key)] = src
                    elif is_typed_source(old_source) and isinstance(src, str):
                        target.inputs[key] = {**old_source, "path": src}
                    else:
                        target.inputs[key] = src
                for obj, spec in write.items():  # a plain path takes the place of the object's one target
                    old = target.write.get(obj, [])
                    if isinstance(spec, str) and len(old) > 1:
                        raise SystemExit(
                            f"{obj!r} has {len(old)} targets; give --write {obj}='[{{path, fields}}, ...]'"
                        )
                    target.write[obj] = (
                        [Target(spec, old[0].fields if old else None)] if isinstance(spec, str) else _targets(spec)
                    )
            chain.run(only=a.plan)
        elif a.command == "fields":
            view = View(a.base, a.stores)
            print("\n".join(f"{show(f)}\t{view.where[f]}" for f in sorted(view.fields, key=show)))
        else:
            print("\n".join(installed()))
    except PlanError as e:
        raise SystemExit(f"the chain has problems:\n{e}") from None


if __name__ == "__main__":
    main()
