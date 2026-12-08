import json

import numpy as np
import pytest
from toy import Bag

from annchain import installed_steps
from annchain._step import STEPS
from annchain._types import FORMS, TYPES, type_of

installed_steps(), type_of(object)  # every plugin's steps and types, before any test snapshots them


@pytest.fixture(autouse=True)
def registries():
    """What a test registers is gone after it: a name is registered once per process."""
    steps = {name: (s, dict(s._implementations)) for name, s in STEPS.items()}
    forms, types = dict(FORMS), dict(TYPES)
    yield
    STEPS.clear()
    for name, (s, implementations) in steps.items():
        STEPS[name] = s
        s._implementations.clear()
        s._implementations.update(implementations)
    FORMS.clear(), FORMS.update(forms)
    TYPES.clear(), TYPES.update(types)


@pytest.fixture
def bag():
    return Bag({("a",): np.arange(3.0), ("m", "x"): np.ones(3)})


@pytest.fixture
def stored(tmp_path):
    (path := tmp_path / "in.json").write_text(json.dumps({"a": [1.0, 2.0, 3.0], "m/x": [1.0, 1.0, 1.0]}))
    return path
