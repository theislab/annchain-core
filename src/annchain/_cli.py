"""``annchain``: steps and chains from a shell or a workflow engine.

  annchain run STEP --input NAME BASE [STORE ...] ... -o NAME=OUT.zarr ... [--set KEY=VALUE ...]
  annchain decl STEP [--set KEY=VALUE ...]
  annchain check CHAIN.yml
  annchain chain -f CHAIN.yml [--input NAME=PATH ...] [--write NAME=PATH ...]
  annchain chain --input NAME=PATH ... [--write NAME=PATH ...] then STEP KEY=VALUE ... then STEP ...
  annchain fields BASE [STORE ...]
  annchain list

VALUEs are YAML, so a field is its JSON list: --set out='[obsm, pca]', use='[layers, null]' for X. In an inline chain, a
KEY naming one of the step's inputs binds it to an object: add_pca adata=hid use='[layers, null]' out='[obsm, pca]'.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from annchain._fields import show
from annchain._io import View
from annchain._plan import Plan, PlanError, PlanStep
from annchain._run import run_step
from annchain._step import declare, get_step, installed, spec_of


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
    p.add_argument("--input", nargs="+", action="append", default=[], metavar="NAME PATH", help="NAME BASE [STORE ...]")
    p.add_argument("-o", "--output", action="append", default=[], metavar="NAME=PATH")
    sets(p)
    p = sub.add_parser("decl", help="what a step reads and writes with these parameters, as JSON")
    p.add_argument("step")
    sets(p)
    p = sub.add_parser("check", help="check a chain, every problem at once")
    p.add_argument("chain", type=Path)
    p = sub.add_parser("chain", help="run a chain in memory, from a file or inline (steps after 'then')")
    p.add_argument("-f", "--file", type=Path)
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
            inputs = {i[0]: (View(i[1], i[2:]) if kinds[i[0]].kind == "anndata" else i[1]) for i in a.input}
            run_step(a.step, inputs, _pairs(a.output, "-o"), params)
        elif a.command == "decl":
            params = {k: yaml.safe_load(v) for k, v in _pairs(a.set, "--set").items()}
            print(json.dumps(declare(a.step, params).to_json(), indent=2))
        elif a.command == "check":
            for d in Plan.load(a.chain).check():
                print(json.dumps({"step": d.name, "reads": d.to_json()["reads"], "writes": d.to_json()["writes"]}))
        elif a.command == "chain":
            if bool(a.file) == bool(tokens):
                raise SystemExit("give a chain file (-f) or inline steps after 'then', not both")
            # values are YAML: a path, or [base, store, ...] for a view
            inputs = {k: yaml.safe_load(v) for k, v in _pairs(a.input, "--input").items()}
            write = _pairs(a.write, "--write")
            if a.file:  # --input / --write replace the file's, e.g. for the files a workflow engine staged
                plan = Plan.load(a.file)
                plan.inputs |= inputs
                plan.write |= write
            else:
                plan = Plan(inputs, _inline(tokens), write)
            plan.run()
        elif a.command == "fields":
            view = View(a.base, a.stores)
            print("\n".join(f"{show(f)}\t{view.where[f]}" for f in sorted(view.fields, key=show)))
        else:
            print("\n".join(installed()))
    except PlanError as e:
        raise SystemExit(f"the chain has problems:\n{e}") from None


if __name__ == "__main__":
    main()
