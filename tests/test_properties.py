"""The contracts as properties, over random chains of toy steps.

The oracle is eager execution: the same steps called one after another on an in-memory AnnData, each checked as it
runs. The planner decides from declarations alone, before anything runs; these properties say the two always agree,
and that what is written is what was asked for, next to a base that never changes.
"""

import hashlib
import shutil
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from annchain import Chain, Plan, PlanError, PlanStep, View, anndata, step
from annchain._step import STEPS

BASE = {("layers", None), ("obs", "o0"), ("obsm", "e0")}
UNIVERSE = sorted(BASE | {(s, f"{s[0]}{i}") for s in ("obs", "obsm", "uns") for i in range(4)}, key=str)
WRITABLE = [f for f in UNIVERSE if f[0] != "layers"]
SETTINGS = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def toy(reads: tuple, writes: tuple) -> str:
    """A registered step reading ``reads`` and writing ``writes``, by name."""
    name = "toy_" + hashlib.sha1(repr((reads, writes)).encode()).hexdigest()[:12]
    if name in STEPS:
        return name

    def fn(adata):
        for slot, key in writes:
            if slot == "obs":
                adata.obs[key] = np.arange(adata.n_obs)
            elif slot == "obsm":
                adata.obsm[key] = np.zeros((adata.n_obs, 2))
            else:
                adata.uns[key] = {"v": 1}

    fn.__qualname__ = name
    reads_, writes_ = [list(f) for f in reads], [list(f) for f in writes]
    step(name, inputs={"adata": anndata(reads=reads_)}, outputs={"adata": anndata(writes=writes_)})(fn)
    return name


@st.composite
def chains(draw, start=frozenset(BASE), max_steps=6):
    """Steps that mostly fit (they read what exists, write what doesn't), with a fault now and then: a read of a field
    nothing provides, or a write over one that exists. Both verdicts get exercised."""
    have, out = set(start), []
    for _ in range(draw(st.integers(1, max_steps))):
        reads = draw(st.lists(st.sampled_from(sorted(have, key=str)), max_size=3, unique=True))
        fresh = [f for f in WRITABLE if f not in have]
        writes = draw(st.lists(st.sampled_from(fresh), min_size=1, max_size=2, unique=True)) if fresh else []
        fault = draw(st.integers(0, 99)) < 15 or not writes
        if fault and draw(st.booleans()) and (missing := [f for f in UNIVERSE if f not in have]):
            reads.append(draw(st.sampled_from(missing)))  # nothing provides it
        elif fault:
            writes.append(draw(st.sampled_from([f for f in sorted(have, key=str) if f[0] != "layers"])))  # an overwrite
        have |= set(writes)
        out.append((tuple(reads), tuple(dict.fromkeys(writes))))
    return out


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
            STEPS[name](adata)
    except (KeyError, ValueError):
        return None
    return adata


def fields_of(a: ad.AnnData) -> set:
    from annchain._fields import fields_of as f

    return {x for x in f(a) if x[1] != "_index"}


@SETTINGS
@given(chains())
def test_the_planner_agrees_with_execution_and_writes_what_it_says(spec):
    names = [toy(r, w) for r, w in spec]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        base = make_base(d / "base.zarr")
        before = digest(d / "base.zarr")
        oracle = eager(base, names)
        plan = Plan(
            {"a": str(d / "base.zarr")}, [PlanStep(n, inputs={"adata": "a"}) for n in names], {"a": d / "out.zarr"}
        )
        try:
            plan.check()
            accepted = True
        except PlanError:
            accepted = False
        assert accepted == (oracle is not None)  # the static verdict is the dynamic one
        if not accepted:
            return
        plan.run()
        added = {f for _, w in spec for f in w}
        view = View(d / "base.zarr", [d / "out.zarr"])
        assert view.fields == BASE | added == fields_of(oracle)  # what the planner simulated is what ran
        assert digest(d / "base.zarr") == before  # the base never changes
        stamp = digest(d / "out.zarr")
        assert plan.run() == {} and digest(d / "out.zarr") == stamp  # resume does nothing


@SETTINGS
@given(chains(), st.data())
def test_a_target_holds_exactly_its_fields(spec, data):
    names = [toy(r, w) for r, w in spec]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        base = make_base(d / "base.zarr")
        if eager(base, names) is None:
            return
        added = sorted({f for _, w in spec for f in w}, key=str)
        chosen = data.draw(st.lists(st.sampled_from(added), min_size=1, unique=True))
        write = {"a": {"path": d / "out.zarr", "fields": [list(f) for f in chosen]}}
        Plan({"a": str(d / "base.zarr")}, [PlanStep(n, inputs={"adata": "a"}) for n in names], write).run()
        assert View(d / "base.zarr", [d / "out.zarr"]).fields == BASE | set(chosen)  # the rest stayed intermediate


@SETTINGS
@given(chains(), st.data())
def test_a_later_plan_sees_exactly_what_the_earlier_one_wrote(first, data):
    a = [toy(r, w) for r, w in first]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        base = make_base(d / "base.zarr")
        after_a = eager(base, a)
        if after_a is None:
            return
        added = sorted({f for _, w in first for f in w}, key=str)
        chosen = data.draw(st.lists(st.sampled_from(added), min_size=1, unique=True))
        # the second plan's steps fit what is on disk after the first; half the time one reads an intermediate the
        # first plan made but did not write, which must be refused
        second = data.draw(chains(start=frozenset(BASE | set(chosen))))
        if (unwritten := [f for f in added if f not in chosen]) and data.draw(st.booleans()):
            reads, writes = second[0]
            second[0] = ((*reads, data.draw(st.sampled_from(unwritten))), writes)
        b = [toy(r, w) for r, w in second]
        # oracle: what is on disk after the first plan, then the second plan's steps run eagerly on it
        on_disk = ad.AnnData(obs=pd.DataFrame(index=after_a.obs_names), var=pd.DataFrame(index=after_a.var_names))
        from annchain._fields import get, put

        for f in BASE | set(chosen):
            put(on_disk, f, get(after_a, f))
        oracle = eager(on_disk, b)
        chain = Chain(
            {
                "first": Plan(
                    {"a": str(d / "base.zarr")},
                    [PlanStep(n, inputs={"adata": "a"}) for n in a],
                    {"a": {"path": str(d / "first.zarr"), "fields": [list(f) for f in chosen]}},
                ),
                "second": Plan(
                    {"a": {"plan": "first"}},
                    [PlanStep(n, inputs={"adata": "a"}) for n in b],
                    {"a": str(d / "second.zarr")},
                ),
            }
        )
        try:
            chain.check()
            accepted = True
        except PlanError:
            accepted = False
        assert accepted == (oracle is not None)  # checked before anything ran, from declarations alone
        if not accepted:
            assert not (d / "first.zarr").exists()
            return
        chain.run()
        view = View(d / "base.zarr", [d / "first.zarr", d / "second.zarr"])
        assert view.fields == fields_of(oracle)
        shutil.rmtree(d / "first.zarr")  # the first plan's output is gone: the second must not be skipped quietly
        try:
            chain.run()
        except PlanError as e:
            assert "changed since" in str(e) or "exists" in str(e)
        else:
            raise AssertionError("the second plan was skipped although what it read was rewritten")
