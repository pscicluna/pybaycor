"""Sphinx configuration for the pybaycor documentation."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import shutil
import sys
from pathlib import Path

project = "pybaycor"
author = "Peter Scicluna"
copyright = "Peter Scicluna"

try:
    release = importlib.metadata.version("pybaycor")
except importlib.metadata.PackageNotFoundError:  # docs built without the package installed
    release = "0.0.0"
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_nb",
    "autoapi.extension",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
# Shape descriptions such as "(n_points, n_dim)" in docstrings are not cross-references.
suppress_warnings = ["ref.python"]

# -- MyST --------------------------------------------------------------------
myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 3

# -- Example notebooks (MyST-NB) ---------------------------------------------
# The notebooks live in examples/, outside the Sphinx source directory, so they are
# copied into docs/examples/ (git-ignored) at build time. They are committed with
# their outputs and are not re-executed: a full run takes several minutes of MCMC.
nb_execution_mode = "off"
_examples_src = Path(__file__).parent.parent / "examples"
_examples_dst = Path(__file__).parent / "examples"
_examples_dst.mkdir(exist_ok=True)
for _notebook in _examples_src.glob("*.ipynb"):
    shutil.copy2(_notebook, _examples_dst / _notebook.name)

# -- Model diagram -----------------------------------------------------------
# The plate diagram on the model page is drawn at build time from its description in
# scripts/model_diagram.py (git-ignored output), so it cannot fall behind that file;
# tests/test_model_diagram.py checks the description against the model itself.


def _draw_model_diagram() -> None:
    script = Path(__file__).parent.parent / "scripts" / "model_diagram.py"
    spec = importlib.util.spec_from_file_location("model_diagram", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules["model_diagram"] = module  # needed while its dataclass is defined
    spec.loader.exec_module(module)
    module.draw(Path(__file__).parent / "_generated" / "model_dag.svg")


_draw_model_diagram()

# -- AutoAPI -----------------------------------------------------------------
autoapi_type = "python"
autoapi_dirs = ["../pybaycor"]
autoapi_root = "autoapi"
autoapi_options = [
    "members",
    "undoc-members",
    "show-inheritance",
    "show-module-summary",
]
autoapi_python_class_content = "class"
autoapi_keep_files = False

# -- Napoleon (NumPy-style docstrings) --------------------------------------
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_use_ivar = True  # avoid duplicate attribute descriptions with AutoAPI

# -- Intersphinx -------------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pymc": ("https://www.pymc.io/projects/docs/en/stable/", None),
    "arviz": ("https://python.arviz.org/en/stable/", None),
}

# -- HTML --------------------------------------------------------------------
html_theme = "furo"
html_title = f"{project} {release}"
html_static_path: list[str] = []
html_theme_options = {
    "source_repository": "https://github.com/pscicluna/pybaycor",
    "source_branch": "main",
    "source_directory": "docs/",
}

# -- sphinx-copybutton -------------------------------------------------------
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True


def _link_examples_to_repository(app, pagename, templatename, context, doctree):
    """Point the edit/view links of the copied notebooks at examples/ in the repository."""
    if pagename.startswith("examples/"):
        context["theme_source_directory"] = ""


def setup(app):
    """Register the page-context hook that fixes the example notebooks' source links."""
    app.connect("html-page-context", _link_examples_to_repository)
