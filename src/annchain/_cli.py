"""``annchain``: chains from a shell or a workflow engine.

  annchain bind STEP [--impl NAME] [--set KEY=VALUE ...]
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
from typing import Any

import yaml

from annchain import Chain, InputPaths, Plan, PlanError, PlanStep, get_step, installed_steps


def _pairs(items: list[str], what: str) -> dict[str, str]:
    out = {}
    for s in items:
        key, sep, value = s.partition("=")
        if not sep or not key:
            raise SystemExit(f"{what} takes KEY=VALUE, got {s!r}")
        out[key] = value
    return out


def _target_path(v: Any) -> Any:
    """The path of a target as a plan file gives it: a path, or ``{path:, overwrite:}``."""
    return v["path"] if isinstance(v, dict) else v


def _absolute(p: str | Path, folder: str | Path | None) -> Path:
    """``p``, if relative, under ``folder`` (else the working directory).

    As the private ``_step._path`` does; the CLI keeps to the public API.
    """
    return (Path(folder or ".") / p).resolve()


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
        given = {k: v for k, v in pairs.items() if k in inputs}
        steps.append(PlanStep(name, inputs=given, params={k: v for k, v in pairs.items() if k not in inputs}))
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
    p = sub.add_parser("bind", help="what a step reads and writes with these parameters, as JSON")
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
        if a.command == "bind":
            params = {k: yaml.safe_load(v) for k, v in _pairs(a.set, "--set").items()}
            try:
                described = get_step(a.step).describe(params, a.impl)
            except (KeyError, TypeError, ValueError) as e:
                raise SystemExit(e.args[0] if e.args else str(e)) from None
            print(json.dumps(described, indent=2))
        elif a.command == "check":
            for plan_name, steps in Chain.load(a.chain).check().items():
                for d in steps:
                    step = f"{d['step']}/{d['impl']}"
                    print(json.dumps({"plan": plan_name, "step": step, "reads": d["reads"], "writes": d["writes"]}))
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
            if name is not None:
                if name not in chain.plans:
                    raise SystemExit(f"no plan {name!r}; the plans are {list(chain.plans)}")
                plan: Plan = chain.plans[name]
                if unknown := sorted(set(inputs) - set(plan.inputs)):
                    raise SystemExit(f"plan {name!r} has no inputs {unknown}; they are {list(plan.inputs)}")
                for k, v in inputs.items():
                    paths = v if isinstance(v, list) else [v]
                    if len(paths) == 0 or not all(isinstance(p, str) for p in paths):
                        raise SystemExit(f"--input {k} takes a path or a list of them, got {v!r}")
                    plan.inputs[k] = InputPaths(_absolute(p, None) for p in paths)
                for old, new in _pairs(a.target, "--target").items():
                    found = [
                        (s, k)
                        for s in plan.steps
                        for k in get_step(s.step).targets
                        if s.params.get(k) is not None
                        and _absolute(_target_path(s.params[k]), plan.folder) == _absolute(old, plan.folder)
                    ]
                    if not found:
                        raise SystemExit(f"plan {name!r} writes no target {old}")
                    for s, k in found:  # an overwrite target stays one
                        path = str(Path(new).resolve())
                        s.params[k] = {**s.params[k], "path": path} if isinstance(s.params[k], dict) else path
            chain.run(only=a.plan)
        else:
            print("\n".join(installed_steps()))
    except PlanError as e:
        raise SystemExit(f"the chain has problems:\n{e}") from None
