"""``annchain``: chains from a shell or a workflow engine.

  annchain decl STEP [--impl NAME] [--set KEY=VALUE ...]
  annchain check CHAIN.yml
  annchain chain -f CHAIN.yml [--plan PLAN] [--input NAME=PATH ...] [--target PATH=PATH ...]
  annchain chain --input NAME=PATH ... then STEP KEY=VALUE ... then STEP ...
  annchain list

VALUEs are YAML, so a field is its JSON list: --set out='[obsm, pca]'. In an inline chain, a KEY naming one of the
step's inputs binds it to an object, here the load's output: anndata:add_pca adata=adata use='[layers, null]'
out='[obsm, pca]'.

A chain file holds one plan (inputs, steps) or several (plans: {name: {inputs, steps}}). --plan runs one of them;
--input replaces one of its inputs and --target one of its target paths, e.g. with the paths a workflow engine staged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from annchain._plan import Chain, Plan, PlanError, PlanStep, _source
from annchain._step import _path, bind, get_step, installed


def _pairs(items: list[str], what: str) -> dict[str, str]:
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
        inputs = set(get_step(name).inputs)
        pairs = {k: yaml.safe_load(v) for k, v in _pairs(kv, name).items()}
        steps.append(
            PlanStep(
                name,
                inputs={k: v for k, v in pairs.items() if k in inputs},
                outputs=pairs.pop("outputs", None),
                impl=pairs.pop("impl", None),
                **{k: v for k, v in pairs.items() if k not in inputs},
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
    p = sub.add_parser("decl", help="what a step reads and writes with these parameters, as JSON")
    p.add_argument("step")
    p.add_argument("--impl")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p = sub.add_parser("check", help="check a chain, every problem at once")
    p.add_argument("chain", type=Path)
    p = sub.add_parser("chain", help="run a chain, from a file or inline (steps after 'then')")
    p.add_argument("-f", "--file", type=Path)
    p.add_argument("--plan", help="run only this plan of the file")
    p.add_argument("--input", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--target", action="append", default=[], metavar="PATH=PATH")
    sub.add_parser("list", help="installed steps")
    a = parser.parse_args(argv)

    try:
        if a.command == "decl":
            params = {k: yaml.safe_load(v) for k, v in _pairs(a.set, "--set").items()}
            try:
                decl = bind(a.step, params, a.impl)
            except (KeyError, TypeError, ValueError) as e:
                raise SystemExit(e.args[0] if e.args else str(e)) from None
            print(json.dumps(decl.to_json(), indent=2))
        elif a.command == "check":
            for plan_name, decls in Chain.load(a.chain).check().items():
                for d in decls:
                    out = d.to_json()
                    print(
                        json.dumps({"plan": plan_name, "step": d.label, "reads": out["reads"], "writes": out["writes"]})
                    )
        elif a.command == "chain":
            if a.file and tokens:
                raise SystemExit("give a chain file (-f) or inline steps after 'then', not both")
            if not a.file and not tokens:
                raise SystemExit("give a chain file (-f) or inline steps after 'then'")
            if not a.file and (a.plan or a.target):
                raise SystemExit("--plan and --target choose in a chain file; inline steps are one plan")
            inputs = {k: yaml.safe_load(v) for k, v in _pairs(a.input, "--input").items()}
            if not a.file:
                Plan.from_dict({"inputs": inputs, "steps": _inline(tokens)}, folder=Path.cwd()).run()
                return
            chain = Chain.load(a.file)
            name = a.plan or (next(iter(chain.plans)) if len(chain.plans) == 1 else None)
            if (inputs or a.target) and name is None:
                raise SystemExit("--input and --target replace one plan's; name it with --plan")
            if name is not None and name not in chain.plans:
                raise SystemExit(f"no plan {name!r}; the plans are {list(chain.plans)}")
            if name is not None:
                plan: Plan = chain.plans[name]
                if unknown := sorted(set(inputs) - set(plan.inputs)):
                    raise SystemExit(f"plan {name!r} has no inputs {unknown}; they are {list(plan.inputs)}")
                plan.inputs |= {k: _source(v, Path.cwd()) for k, v in inputs.items()}
                for old, new in _pairs(a.target, "--target").items():
                    found = [
                        (s, k)
                        for s in plan.steps
                        for k in get_step(s.step).targets
                        if s.params.get(k) is not None and _path(s.params[k], plan.folder) == _path(old, plan.folder)
                    ]
                    if not found:
                        raise SystemExit(f"plan {name!r} writes no target {old}")
                    for s, k in found:
                        s.params[k] = str(Path(new).resolve())
            chain.run(only=a.plan)
        else:
            print("\n".join(installed()))
    except PlanError as e:
        raise SystemExit(f"the chain has problems:\n{e}") from None


if __name__ == "__main__":
    main()
