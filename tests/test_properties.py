"""The contracts as properties, over random chains of toy steps.

The oracle is eager execution: the same steps called one after another on an in-memory AnnData, each checked as it
runs. The planner decides from declarations alone, before anything runs; these properties say the two always agree,
that what is written is what was asked for, next to a base that never changes, and that a later plan sees exactly
what an earlier one wrote and notices when that changes.
"""

import hashlib
import shutil
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import zarr
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from annchain import Chain, Plan, PlanError, PlanStep, View, anndata, get_step, step
from annchain._fields import fields_of, get, put

BASE = {("layers", None), ("obs", "o0"), ("obsm", "e0")}
UNIVERSE = sorted(BASE | {(s, f"{s[0]}{i}") for s in ("obs", "obsm", "uns") for i in range(4)}, key=str)
WRITABLE = [f for f in UNIVERSE if f[0] != "layers"]
SETTINGS = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
TOYS: dict[tuple, str] = {}


def toy(reads: tuple, writes: tuple) -> str:
    """A registered step reading ``reads`` and writing ``writes``, by name."""
    if (reads, writes) in TOYS:
        return TOYS[reads, writes]
    name = "toy_" + hashlib.sha1(repr((reads, writes)).encode()).hexdigest()[:12]

    def fn(adata):
        for slot, key in writes:
            if slot == "obs":
                adata.obs[key] = np.arange(adata.n_obs)
            elif slot == "obsm":
                adata.obsm[key] = np.zeros((adata.n_obs, 2))
            else:
                adata.uns[key] = {"v": 1}

    reads_, writes_ = [list(f) for f in reads], [list(f) for f in writes]
    step(name, inputs={"adata": anndata(reads=reads_)}, outputs={"adata": anndata(writes=writes_)})(fn)
    TOYS[reads, writes] = name
    return name


@st.composite
def chains(draw, start=frozenset(BASE), max_steps=6, fault_rate=8):
    """Steps that fit (they read what exists, write what doesn't), with a fault in ``fault_rate`` percent of steps: a
    read of a field nothing provides, or a write over one that exists."""
    have, out = set(start), []
    for _ in range(draw(st.integers(1, max_steps))):
        reads = draw(st.lists(st.sampled_from(sorted(have, key=str)), max_size=3, unique=True))
        fresh = [f for f in WRITABLE if f not in have]
        writes = draw(st.lists(st.sampled_from(fresh), min_size=1, max_size=2, unique=True)) if fresh else []
        fault = draw(st.integers(0, 99)) < fault_rate or not writes
        if fault and draw(st.booleans()) and (missing := [f for f in UNIVERSE if f not in have]):
            reads.append(draw(st.sampled_from(missing)))  # nothing provides it
        elif fault:
            writes.append(draw(st.sampled_from([f for f in sorted(have, key=str) if f[0] != "layers"])))  # an overwrite
        have |= set(writes)
        out.append((tuple(reads), tuple(dict.fromkeys(writes))))
    return out


@st.composite
def targets(draw, added: list, folder: Path):
    """Write targets for the added fields: named fields, a path taking the rest, or both. Returns the targets and the
    fields each store should hold."""
    named = draw(st.lists(st.sampled_from(added), unique=True, max_size=len(added)))
    split = draw(st.integers(0, len(named)))
    groups = [g for g in (named[:split], named[split:]) if g]
    rest = draw(st.booleans()) or not groups
    spec: list = []
    holds: dict[Path, set] = {}
    for i, g in enumerate(groups):
        spec.append({"path": str(folder / f"named{i}.zarr"), "fields": [list(f) for f in g]})
        holds[folder / f"named{i}.zarr"] = set(g)
    if rest:
        spec.append(str(folder / "rest.zarr"))
        holds[folder / "rest.zarr"] = set(added) - set(named)
    return spec, holds


def make_base(path: Path) -> ad.AnnData:
    a = ad.AnnData(np.ones((6, 3), np.float32), obs=pd.DataFrame({"o0": range(6)}, index=[f"c{i}" for i in range(6)]))
    a.var_names = ["g0", "g1", "g2"]
    a.obsm["e0"] = np.ones((6, 2))
    a.write_zarr(path)
    return a


def digest(path: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(path.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(path)).encode() + p.read_bytes())
    return h.hexdigest()


def eager(adata: ad.AnnData, names: list[str]) -> ad.AnnData | None:
    """The steps called one by one, each checked as it runs; ``None`` if one is refused."""
    adata = adata.copy()
    try:
        for name in names:
            get_step(name)(adata)
    except (KeyError, ValueError):
        return None
    return adata


def steps(names: list[str]) -> list[PlanStep]:
    return [PlanStep(n, inputs={"adata": "a"}) for n in names]


def accepted(check) -> bool:
    try:
        check()
    except PlanError:
        return False
    return True


def added_by(spec) -> list:
    return sorted({f for _, w in spec for f in w}, key=str)


@SETTINGS
@given(chains())
def test_the_planner_agrees_with_execution_and_writes_what_it_says(spec):
    names = [toy(r, w) for r, w in spec]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        base = make_base(d / "base.zarr")
        before = digest(d / "base.zarr")
        oracle = eager(base, names)
        plan = Plan({"a": str(d / "base.zarr")}, steps(names), {"a": d / "out.zarr"})
        ok = accepted(plan.check)
        assert ok == (oracle is not None)  # the static verdict is the dynamic one
        if not ok:
            try:
                plan.run()
            except PlanError:
                pass
            else:
                raise AssertionError("a refused plan ran")
            assert not (d / "out.zarr").exists()  # nothing was written
            return
        plan.run()
        view = View(d / "base.zarr", [d / "out.zarr"])
        assert view.fields == BASE | set(added_by(spec)) == fields_of(oracle)  # what the planner simulated ran
        assert digest(d / "base.zarr") == before  # the base never changes
        stamp = digest(d / "out.zarr")
        assert plan.run() == {} and digest(d / "out.zarr") == stamp  # resume does nothing


@SETTINGS
@given(chains(fault_rate=0), st.data())
def test_each_target_holds_exactly_its_fields(spec, data):
    names = [toy(r, w) for r, w in spec]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        make_base(d / "base.zarr")
        write, holds = data.draw(targets(added_by(spec), d))
        Plan({"a": str(d / "base.zarr")}, steps(names), {"a": write}).run()
        for path, fields in holds.items():
            assert {tuple(f) for f in zarr.open_group(path).attrs["annchain"]["fields"]} == fields
        written = set().union(*holds.values())
        assert View(d / "base.zarr", list(holds)).fields == BASE | written  # the rest stayed intermediate


def two_plans(d: Path, first: list[str], second: list[str], write) -> Chain:
    return Chain(
        {
            "first": Plan({"a": str(d / "base.zarr")}, steps(first), {"a": write}),
            "second": Plan({"a": {"plan": "first"}}, steps(second), {"a": str(d / "second.zarr")}),
        }
    )


@SETTINGS
@given(chains(fault_rate=0), st.data())
def test_a_later_plan_sees_exactly_what_the_earlier_one_wrote(first, data):
    a = [toy(r, w) for r, w in first]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        after_a = eager(make_base(d / "base.zarr"), a)
        added = added_by(first)
        write, holds = data.draw(targets(added, d))
        written = set().union(*holds.values())
        # the second plan's steps fit what is on disk after the first; half the time one of them, anywhere in the
        # plan, reads an intermediate the first plan made but did not write, which must be refused
        second = data.draw(chains(start=frozenset(BASE | written)))
        if (unwritten := [f for f in added if f not in written]) and data.draw(st.booleans()):
            i = data.draw(st.integers(0, len(second) - 1))
            reads, writes = second[i]
            second[i] = ((*reads, data.draw(st.sampled_from(unwritten))), writes)
        b = [toy(r, w) for r, w in second]
        on_disk = ad.AnnData(obs=pd.DataFrame(index=after_a.obs_names), var=pd.DataFrame(index=after_a.var_names))
        for f in BASE | written:
            put(on_disk, f, get(after_a, f))
        oracle = eager(on_disk, b)
        chain = two_plans(d, a, b, write)
        ok = accepted(chain.check)
        assert ok == (oracle is not None)  # checked before anything ran, from declarations alone
        if not ok:
            try:
                chain.run()
            except PlanError:
                pass
            else:
                raise AssertionError("a refused chain ran")
            assert not any(p.exists() for p in holds)  # the first plan did not run either
            return
        chain.run()
        assert View(d / "base.zarr", [*holds, d / "second.zarr"]).fields == fields_of(oracle)


@SETTINGS
@given(chains(fault_rate=0), st.data())
def test_a_later_plan_notices_the_earlier_one_was_rewritten(first, data):
    a = [toy(r, w) for r, w in first]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        make_base(d / "base.zarr")
        write, holds = data.draw(targets(added_by(first), d))
        written = set().union(*holds.values())
        second = data.draw(chains(start=frozenset(BASE | written), fault_rate=0))  # fits what is on disk
        fresh = [f for f in WRITABLE if f not in BASE | set(added_by(first)) | set(added_by(second))]
        assume(fresh)
        b = [toy(r, w) for r, w in second]
        two_plans(d, a, b, write).run()
        for p in holds:  # the first plan changes (one more step) and is run again
            shutil.rmtree(p)
        changed = two_plans(d, [*a, toy((), (data.draw(st.sampled_from(fresh)),))], b, write)
        changed.run(only="first")
        try:
            changed.run()
        except PlanError as e:
            assert "changed since" in str(e)
        else:
            raise AssertionError("the second plan was skipped although what it read was rewritten")
