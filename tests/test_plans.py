"""Writes that name fields, plans that resume, names that mean one object, and chains of plans passing data through
the stores they write."""

import json
import shutil

import anndata as ad
import pytest
import zarr

from annchain import Chain, Plan, PlanError, PlanStep, View, X
from annchain._cli import main

FIT = ["obs", "is_fit"]


def prep_steps():
    return [
        PlanStep(
            "add_split_labels",
            inputs={"adata": "cells"},
            group_by=["drug"],
            shared={"drug": "control"},
            out=["obs", "split"],
            seed=1,
        ),
        PlanStep("add_mask", inputs={"adata": "cells"}, use=["obs", "split"], values=["train", "all"], out=FIT),
        PlanStep("add_normalized", inputs={"adata": "cells"}, use=X, out=["layers", "lognorm"]),
        PlanStep(
            "add_pca",
            inputs={"adata": "cells"},
            use=["layers", "lognorm"],
            mask_obs=FIT,
            out=["obsm", "pca"],
            n_comps=3,
        ),
    ]


def stored(path):
    return zarr.open_group(path).attrs["annchain"]["fields"]


def test_write_names_fields_and_the_rest_are_intermediates(base, tmp_path):
    write = {
        "cells": [
            {"path": tmp_path / "labels.zarr", "fields": [["obs", "split"]]},
            {"path": tmp_path / "pca.zarr", "fields": [["obsm", "pca"], ["varm", "pca"], ["uns", "pca"]]},
        ]
    }
    Plan({"cells": str(base)}, prep_steps(), write).run()
    assert stored(tmp_path / "labels.zarr") == [["obs", "split"]]
    assert stored(tmp_path / "pca.zarr") == [["obsm", "pca"], ["varm", "pca"], ["uns", "pca"]]
    view = View(base, [tmp_path / "labels.zarr", tmp_path / "pca.zarr"])
    assert ("layers", "lognorm") not in view.fields and ("obs", "is_fit") not in view.fields  # intermediates


def test_a_path_target_takes_every_added_field_the_others_do_not(base, tmp_path):
    write = {"cells": [tmp_path / "rest.zarr", {"path": tmp_path / "pca.zarr", "fields": [["obsm", "pca"]]}]}
    Plan({"cells": str(base)}, prep_steps(), write).run()
    assert stored(tmp_path / "pca.zarr") == [["obsm", "pca"]]
    assert ["obsm", "pca"] not in stored(tmp_path / "rest.zarr") and ["uns", "pca"] in stored(tmp_path / "rest.zarr")


def test_write_targets_are_checked(base, adata, tmp_path):
    t = lambda name, *fields: {"path": tmp_path / name, "fields": [list(f) for f in fields]}
    bad = {
        "cells": [
            t("a.zarr", ("obs", "drug")),
            t("b.zarr", ("obsm", "pca")),
            t("c.zarr", ("obsm", "pca")),
            tmp_path / "d.zarr",
            tmp_path / "e.zarr",
            tmp_path / "e.zarr",
        ],
        "sel": [t("f.zarr", ("obs", "drug"))],
    }
    steps = [
        *prep_steps(),
        PlanStep("select", inputs={"adata": "cells"}, outputs={"selected": "sel"}, axis="var", names=["m0"]),
    ]
    with pytest.raises(PlanError) as e:
        Plan({"cells": str(base)}, steps, bad).check()
    text = str(e.value)
    assert "are targets more than once" in text
    assert "only one target of 'cells' may take every added field" in text
    assert "go to more than one target" in text and '"obsm", "pca"' in text
    assert "are not made by this plan" in text and '"obs", "drug"' in text
    assert "'sel' is a new object, written whole" in text


def test_a_plan_resumes_when_done_and_refuses_anything_else(base, tmp_path):
    out = tmp_path / "prep.zarr"
    plan = Plan({"cells": str(base)}, prep_steps(), {"cells": out})
    plan.run()
    before = sorted((p, p.stat().st_mtime_ns) for p in out.rglob("*"))
    assert plan.run() == {}  # done: nothing runs, nothing is written
    assert sorted((p, p.stat().st_mtime_ns) for p in out.rglob("*")) == before
    changed = Plan({"cells": str(base)}, prep_steps()[:3], {"cells": out})
    with pytest.raises(PlanError, match="exists; outputs are written once"):
        changed.run()
    two = Plan(
        {"cells": str(base)}, prep_steps(), {"cells": [out, {"path": tmp_path / "x.zarr", "fields": [["obsm", "pca"]]}]}
    )
    with pytest.raises(PlanError, match="exists; outputs are written once"):
        two.check()


def test_a_partly_written_plan_is_refused(base, tmp_path):
    write = {"cells": [tmp_path / "rest.zarr", {"path": tmp_path / "pca.zarr", "fields": [["obsm", "pca"]]}]}
    Plan({"cells": str(base)}, prep_steps(), write).run()
    shutil.rmtree(tmp_path / "pca.zarr")
    with pytest.raises(PlanError, match="only .* of this plan's targets exist"):
        Plan({"cells": str(base)}, prep_steps(), write).run()


def test_a_name_means_one_object(base):
    steps = [PlanStep("select", inputs={"adata": "cells"}, outputs={"selected": "cells"}, axis="var", names=["m0"])]
    with pytest.raises(PlanError, match="would take names in use"):
        Plan({"cells": str(base)}, steps).check()


def two_plans(base, tmp_path, graphs_steps=None):
    return Chain(
        {
            "prep": {
                "inputs": {"cells": str(base)},
                "steps": [s.to_dict() for s in prep_steps()],
                "write": {
                    "cells": [
                        {
                            "path": str(tmp_path / "prep.zarr"),
                            "fields": [["obs", "split"], ["obs", "is_fit"], ["obsm", "pca"]],
                        }
                    ]
                },
            },
            "z": {
                "inputs": {"cells": {"plan": "prep"}},
                "steps": graphs_steps
                or [
                    {
                        "step": "add_zscore",
                        "inputs": {"adata": "cells"},
                        "use": ["obsm", "pca"],
                        "mask_obs": FIT,
                        "out": ["obsm", "z"],
                    }
                ],
                "write": {"cells": str(tmp_path / "z.zarr")},
            },
        }
    )


def test_a_chain_passes_data_between_plans_through_their_stores(base, tmp_path):
    chain = two_plans(base, tmp_path)
    assert chain.resolved("z").inputs["cells"] == [str(base), str(tmp_path / "prep.zarr")]
    chain.run()
    view = View(base, [tmp_path / "prep.zarr", tmp_path / "z.zarr"])
    assert view.where[("obsm", "z")] == tmp_path / "z.zarr" and view.where[("obsm", "pca")] == tmp_path / "prep.zarr"
    assert chain.run() == []  # both done: none ran


def test_a_chain_is_checked_whole_before_any_plan_runs(base, tmp_path):
    reads_an_intermediate = [
        {"step": "add_zscore", "inputs": {"adata": "cells"}, "use": ["layers", "lognorm"], "out": ["layers", "z"]}
    ]
    chain = two_plans(base, tmp_path, reads_an_intermediate)
    with pytest.raises(PlanError, match=r"plan 'z': step 1 \(add_zscore\): reads .*lognorm"):
        chain.run()
    assert not (tmp_path / "prep.zarr").exists()  # prep did not run either


def test_references_are_checked(base, tmp_path):
    chain = two_plans(base, tmp_path)
    chain.plans["prep"].inputs["other"] = {"plan": "z"}  # a later plan
    chain.plans["z"].inputs["ghost"] = {"plan": "prep"}  # prep writes no 'ghost'
    chain.plans["z"].inputs["odd"] = {"plan": "prep", "object": "cells"}  # no renaming
    with pytest.raises(PlanError) as e:
        chain.check()
    text = str(e.value)
    assert "'other' refers to 'z', which is not an earlier plan" in text
    assert "plan 'prep' does not write 'ghost'" in text
    assert "'odd' is {plan: <name>}, the object of the same name" in text


def test_a_later_plan_cannot_make_an_object_an_earlier_one_has(base, tmp_path):
    chain = two_plans(base, tmp_path)
    chain.plans["z"].inputs["cells"] = str(base)  # its own 'cells', not prep's
    with pytest.raises(PlanError, match="'cells' is plan 'prep''s object; refer to it as {plan: prep}"):
        chain.check()


def test_references_resolve_through_several_plans(base, tmp_path):
    chain = two_plans(base, tmp_path)
    chain.plans["last"] = Plan.from_dict(
        {
            "inputs": {"cells": {"plan": "z"}},
            "steps": [
                {
                    "step": "add_mask",
                    "inputs": {"adata": "cells"},
                    "use": ["obs", "drug"],
                    "values": ["d0"],
                    "out": ["obs", "is_d0"],
                }
            ],
            "write": {"cells": str(tmp_path / "last.zarr")},
        }
    )
    assert chain.resolved("last").inputs["cells"] == [str(base), str(tmp_path / "prep.zarr"), str(tmp_path / "z.zarr")]
    chain.run()
    assert View(base, chain.resolved("last").written("cells")[1:]).read([["obs", "is_d0"]]).obs["is_d0"].sum() == 20


def test_chain_yaml_and_the_cli_run_one_plan_at_a_time(base, tmp_path, capsys):
    two_plans(base, tmp_path).to_yaml(tmp_path / "chain.yml")
    main(["check", str(tmp_path / "chain.yml")])
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(p["plan"], p["step"]) for p in printed][-1] == ("z", "add_zscore")
    main(["chain", "-f", str(tmp_path / "chain.yml"), "--plan", "prep"])
    assert (tmp_path / "prep.zarr").exists() and not (tmp_path / "z.zarr").exists()
    # as a workflow task would: the staged view in, a path of its own out
    main(
        [
            "chain",
            "-f",
            str(tmp_path / "chain.yml"),
            "--plan",
            "z",
            "--input",
            f"cells=[{base}, {tmp_path / 'prep.zarr'}]",
            "--write",
            f"cells={tmp_path / 'task.zarr'}",
        ]
    )
    assert stored(tmp_path / "task.zarr") == [["obsm", "z"], ["uns", "z"]]
    with pytest.raises(SystemExit, match="name it with --plan"):
        main(["chain", "-f", str(tmp_path / "chain.yml"), "--write", f"cells={tmp_path / 'y.zarr'}"])


def test_a_plain_write_override_keeps_the_targets_fields(base, tmp_path):
    Plan(
        {"cells": str(base)}, prep_steps(), {"cells": {"path": str(tmp_path / "p.zarr"), "fields": [["obsm", "pca"]]}}
    ).to_yaml(tmp_path / "one.yml")
    main(["chain", "-f", str(tmp_path / "one.yml"), "--write", f"cells={tmp_path / 'staged.zarr'}"])
    assert stored(tmp_path / "staged.zarr") == [["obsm", "pca"]]


def test_in_memory_inputs_are_written_whole_or_as_named_fields(adata, make, tmp_path):
    Plan({"cells": adata}, prep_steps(), {"cells": tmp_path / "whole.zarr"}).run()
    assert "pca" in ad.read_zarr(tmp_path / "whole.zarr").obsm
    Plan({"cells": make()}, prep_steps(), {"cells": {"path": tmp_path / "f.zarr", "fields": [["obsm", "pca"]]}}).run()
    assert stored(tmp_path / "f.zarr") == [["obsm", "pca"]]


def test_resume_notices_that_what_a_plan_read_has_changed(base, tmp_path):
    two_plans(base, tmp_path).run()
    shutil.rmtree(tmp_path / "prep.zarr")  # prep changes and is rerun
    changed = two_plans(base, tmp_path)
    changed.plans["prep"].steps[-1].params["n_comps"] = 2
    with pytest.raises(PlanError, match=r"z.zarr was written by this plan from inputs that changed since"):
        changed.run()
    assert not (tmp_path / "prep.zarr").exists()  # checked before anything ran


def test_resume_notices_another_base(base, tmp_path, make):
    plan = Plan({"cells": str(base)}, prep_steps(), {"cells": tmp_path / "p.zarr"})
    plan.run()
    other = make()
    other.obs_names = [f"x{i}" for i in range(other.n_obs)]
    shutil.rmtree(base)
    other.write_zarr(base)
    with pytest.raises(PlanError, match="from inputs that changed since"):
        plan.run()


def test_a_new_object_written_whole_resumes(base, tmp_path):
    steps = [PlanStep("select", inputs={"adata": "cells"}, outputs={"selected": "few"}, axis="var", names=["m0", "m1"])]
    plan = Plan({"cells": str(base)}, steps, {"few": tmp_path / "few.zarr"})
    plan.run()
    assert plan.run() == {}


def test_two_plans_cannot_write_one_path(base, tmp_path):
    chain = two_plans(base, tmp_path)
    chain.plans["z"].write["cells"][0] = chain.plans["prep"].write["cells"][0].__class__(str(tmp_path / "prep.zarr"))
    with pytest.raises(PlanError, match="is also plan 'prep''s target"):
        chain.run()
    assert not (tmp_path / "prep.zarr").exists()


def test_a_broken_plan_is_reported_once_not_through_its_dependants(base, tmp_path):
    chain = two_plans(base, tmp_path)
    chain.plans["prep"].write["cells"] = Plan({}, [], {"cells": str(tmp_path / "prep.zarr")}).write["cells"]
    chain.plans["prep"].steps[-1].params["n_comp"] = 3  # a typo: prep makes no PCA, which z reads
    with pytest.raises(PlanError) as e:
        chain.check()
    lines = str(e.value).splitlines()
    assert lines and all(line.startswith("plan 'prep':") for line in lines)  # nothing about z's knock-on reads


def test_one_plan_runs_where_only_its_staged_inputs_are(base, tmp_path, monkeypatch):
    two_plans(base, tmp_path).to_yaml(tmp_path / "chain.yml")
    main(["chain", "-f", str(tmp_path / "chain.yml"), "--plan", "prep"])
    task = tmp_path / "task"  # a workflow task: the chain file and staged copies, nothing else of the chain's
    task.mkdir()
    shutil.copy(tmp_path / "chain.yml", task / "chain.yml")
    shutil.copytree(base, task / "a.zarr")
    shutil.copytree(tmp_path / "prep.zarr", task / "prep.zarr")
    shutil.rmtree(tmp_path / "prep.zarr")  # only the staged copy is left
    monkeypatch.chdir(task)
    main(
        ["chain", "-f", "chain.yml", "--plan", "z", "--input", "cells=[a.zarr, prep.zarr]", "--write", "cells=out.zarr"]
    )
    assert View(task / "a.zarr", [task / "prep.zarr", task / "out.zarr"]).read([["obsm", "z"]]).obsm["z"].shape == (
        220,
        3,
    )


def test_one_plan_before_its_earlier_plan_ran(base, tmp_path):
    two_plans(base, tmp_path).to_yaml(tmp_path / "chain.yml")
    with pytest.raises(SystemExit, match="input 'cells' is plan 'prep''s, which has not run"):
        main(["chain", "-f", str(tmp_path / "chain.yml"), "--plan", "z"])


def test_cli_overrides_are_checked(base, tmp_path):
    two_plans(base, tmp_path).to_yaml(tmp_path / "chain.yml")
    f = str(tmp_path / "chain.yml")
    with pytest.raises(SystemExit, match=r"has no inputs \['hidd'\]"):
        main(["chain", "-f", f, "--plan", "prep", "--input", f"hidd={base}"])
    with pytest.raises(SystemExit, match="no plan 'nope'"):
        main(["chain", "-f", f, "--plan", "nope"])
    write = {"cells": [str(tmp_path / "a.zarr"), {"path": str(tmp_path / "b.zarr"), "fields": [["obsm", "pca"]]}]}
    Plan({"cells": str(base)}, prep_steps(), write).to_yaml(tmp_path / "two.yml")
    with pytest.raises(SystemExit, match="'cells' has 2 targets"):
        main(["chain", "-f", str(tmp_path / "two.yml"), "--write", f"cells={tmp_path / 'c.zarr'}"])


def test_loading_and_targets_are_validated(base, tmp_path, adata):
    two_plans(base, tmp_path).to_yaml(tmp_path / "chain.yml")
    with pytest.raises(ValueError, match="holds several plans"):
        Plan.load(tmp_path / "chain.yml")
    with pytest.raises(ValueError, match="a write target is a path or"):
        Plan({"cells": str(base)}, [], {"cells": {"where": "x"}})
    memory = Chain(
        {
            "a": Plan(
                {"cells": adata},
                prep_steps(),
                {"cells": {"path": str(tmp_path / "f.zarr"), "fields": [["obsm", "pca"]]}},
            ),
            "b": {"inputs": {"cells": {"plan": "a"}}, "steps": [], "write": {}},
        }
    )
    with pytest.raises(PlanError, match="came from memory"):
        memory.check()


def test_one_plan_alone_reports_every_reference_that_has_not_run(base, tmp_path):
    chain = Chain(
        {
            "prep": Plan(
                {"a": str(base), "b": str(base)},
                [
                    PlanStep("add_normalized", inputs={"adata": o}, use=["layers", None], out=["layers", "n"])
                    for o in "ab"
                ],
                {"a": str(tmp_path / "a.zarr"), "b": str(tmp_path / "b.zarr")},
            ),
            "z": Plan({"a": {"plan": "prep"}, "b": {"plan": "prep"}}, []),
        }
    )
    with pytest.raises(PlanError) as e:
        chain.check(only="z")
    assert "input 'a'" in str(e.value) and "input 'b'" in str(e.value)


def test_a_dangling_link_is_an_existing_target(base, tmp_path):
    target = tmp_path / "out.zarr"
    target.symlink_to(tmp_path / "nowhere")
    step = PlanStep("add_normalized", inputs={"adata": "cells"}, use=X, out=["layers", "lognorm"])
    with pytest.raises(PlanError, match="exists"):
        Plan({"cells": base}, [step], write={"cells": str(target)}).check()
