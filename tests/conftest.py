import json

import numpy as np
import pytest
from toy import Bag


@pytest.fixture
def bag():
    return Bag({("a",): np.arange(3.0), ("m", "x"): np.ones(3)})


@pytest.fixture
def stored(tmp_path):
    (path := tmp_path / "in.json").write_text(json.dumps({"a": [1.0, 2.0, 3.0], "m/x": [1.0, 1.0, 1.0]}))
    return path
