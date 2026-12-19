# annchain-core

⚠️Warning: no stable api yet. Design is under process.

[![Tests][badge-tests]][tests]
[![Documentation][badge-docs]][documentation]

[badge-tests]: https://img.shields.io/github/actions/workflow/status/theislab/annchain-core/test.yaml?branch=main
[badge-docs]: https://app.readthedocs.org/projects/annchain/badge/

Chained steps that declare the fields they read and write, checked as a whole before anything runs.

- A step is a function that declares its data inputs and their types, the fields it reads and adds, and its new
  outputs. A step that needs, say, an array in memory checks it at the start of its body.
- A step borrows the fields it reads and returns its declared writes. The engine adds them to the plan’s objects.
- Data enters a **plan**, a list of steps over named objects, through a load step and leaves through a write step. The
  paths write steps write to, the **targets**, are written once, unless marked `overwrite`.
- A plan, or a **chain** of plans linked by paths, is checked as a whole before anything runs: every read provided
  by an input or an earlier step, nothing overwritten, and no unknown or invalid parameter.
- Run steps in a plan. In Python, `Plan.run()` leaves supplied objects unchanged and returns a dict of the results
  named by `returns`, or `{}` if none were requested.

A plugin registers types and steps: `register_type` names a class and gives its field handler, which lists, selects
and adds a value’s fields, and `@step` declares what a function reads and writes. A DataFrame whose fields are its
columns, and a step that adds one:

```python
import pandas as pd

from annchain_core import Plan, register_type, step


class Columns:
    """The field handler of a DataFrame: a field is one column, such as [hits]."""

    def parse(self, field):
        return tuple(field)

    def fields(self, frame):
        return {(c,): frame[c] for c in frame.columns}

    def select(self, frame, fields):
        return frame[[c for c in frame.columns if fields is None or (c,) in fields]].copy()

    def put(self, frame, field, column):
        frame[field[0]] = column


register_type(pd.DataFrame, name="example:frame", handler=Columns())


@step("example:add_ratio", reads={"frame": ["num", "den"]}, writes={"frame": ["out"]})
def add_ratio(frame: pd.DataFrame, *, num: tuple, den: tuple, out: tuple):
    """``num / den``, as column ``out``."""
    return {"out": frame[num[0]] / frame[den[0]]}


counts = pd.DataFrame({"hits": [1, 3], "total": [4, 4]})
ratio = {"step": add_ratio, "inputs": {"frame": "counts"}, "num": ["hits"], "den": ["total"], "out": ["ratio"]}
Plan({"counts": counts}, [ratio], returns={"counts": None}).run()["counts"]["ratio"]  # 0.25, 0.75; counts unchanged
Plan({"counts": counts}, [ratio | {"den": ["totl"]}]).check()
# PlanError: step 1 (example:add_ratio): reads ['[totl]'] of 'counts', which no input or earlier step provides
```

The [worked example][new type] adds a load and a write that keep frames in zarr stores. [annchain][] is the
plugin for AnnData: its fields are named by JSON lists (`[obsm, pca]`, `[layers, null]` for X), it has load, write,
reshaping and scanpy and squidpy steps, and it installs the `annchain` command that checks and runs plan files. This
engine has no command of its own. See the [quickstart][] and the [specification][].

## Getting started

Please refer to the [documentation][],
in particular, the [API documentation][].

## Installation

```bash
pip install annchain-core
```

installs the engine, imported as `annchain_core`. For AnnData, install [annchain][], which requires it.

For more details, see the [installation][] section in the docs.

## Release notes

See the [changelog][].

## Contact

For questions and help requests, you can reach out in the [scverse discourse][].
If you found a bug, please use the [issue tracker][].

## Citation

> t.b.a

[annchain]: https://github.com/theislab/annchain
[quickstart]: https://github.com/theislab/annchain-core/blob/main/docs/quickstart.md
[specification]: https://github.com/theislab/annchain-core/blob/main/docs/spec.md
[scverse discourse]: https://discourse.scverse.org/
[issue tracker]: https://github.com/theislab/annchain-core/issues
[tests]: https://github.com/theislab/annchain-core/actions/workflows/test.yaml
[documentation]: https://annchain.readthedocs.io
[installation]: https://annchain.readthedocs.io/page/installation.html
[new type]: https://annchain.readthedocs.io/page/new_type.html
[changelog]: https://annchain.readthedocs.io/page/changelog.html
[api documentation]: https://annchain.readthedocs.io/page/api.html
