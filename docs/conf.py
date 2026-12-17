# Configuration file for the Sphinx documentation builder.
# `scverse_doc` sets the theme and shared defaults, see https://scverse-doc.readthedocs.io
# For the full list of options, see https://www.sphinx-doc.org/page/usage/configuration.html

import sys
from datetime import datetime
from importlib.metadata import metadata
from pathlib import Path

from scverse_doc.config import DEFAULTS

# NOTE: If you installed your project in editable mode, this might be stale.
#       If this is the case, reinstall it to refresh the metadata
info = metadata("annchain")
project = info["Name"]
author = info["Author"]
copyright = f"{datetime.now():%Y}, {author}."
version = release = info["Version"]
urls = dict(pu.split(", ") for pu in info.get_all("Project-URL"))
source_repository = urls["Source"]

extensions = [
    "scverse_doc",
    "scverse_misc.sphinx_ext",
    "sphinxcontrib.bibtex",
    "sphinx_autodoc_typehints",
    "IPython.sphinxext.ipython_console_highlighting",
    "annchain.sphinxext",
]

sys.path.insert(0, str(Path(__file__).parent.parent / "tests"))
import frames  # noqa: E402, F401  # registers the worked example's steps, which documenting_steps renders

annchain_fields_doc = "new_type"  # a Field parameter's type links to where the example's fields are explained

myst_enable_extensions = [*DEFAULTS.myst_enable_extensions, "substitution"]
myst_substitutions = {
    "requires_python": info["Requires-Python"],
}

bibtex_bibfiles = ["references.bib"]
typehints_defaults = "braces"
always_use_bars_union = True  # use `|` instead of `Union` in types even when building with Python ≤3.14

# `annchain.step` and `annchain.Step` would share a stub file on a case-insensitive filesystem.
autosummary_filename_map = {"annchain.Step": "annchain.Step-class"}

html_static_path = ["_static"]
html_css_files = ["css/custom.css"]

xref_overrides = {
    # If building the documentation fails because a type annotation links to a private path
    # (e.g. `igraph._igraph.GraphBase`), map it to the documented name here.
    # For a missing link that can’t be fixed this way, add it to `nitpick_ignore` instead.
    #     "igraph._igraph.GraphBase": "igraph.GraphBase",
    "annchain._step.Step": "annchain.Step",
}


def _skip_dict_methods(app, what, name, obj, skip, options):
    """Leave out the methods a TypedDict takes from dict: their docstrings are not reST."""
    return True if getattr(obj, "__qualname__", "").startswith("dict.") else None


def setup(app):
    """Hide dict's methods on the TypedDict pages."""
    app.connect("autodoc-skip-member", _skip_dict_methods)
