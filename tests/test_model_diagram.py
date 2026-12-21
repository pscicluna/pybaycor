"""Keep the model diagram of the documentation in step with the model.

``scripts/model_diagram.py`` describes the plate diagram shown in ``docs/model.md`` as
data. These tests compare that description with the PyMC models that
:func:`pybaycor.build_model` builds, so that a change to the model which is not
reflected in the diagram fails here. No model is compiled or sampled.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import pytest
from pymc.model_graph import ModelGraph

from pybaycor import DEFAULT_PRIORS, CorrelationData, build_model

SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "model_diagram.py"
if not SCRIPT.is_file():  # e.g. testing from the sdist, which ships tests but not scripts
    pytest.skip("scripts/ is not available", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("model_diagram", SCRIPT)
diagram = importlib.util.module_from_spec(_spec)
sys.modules["model_diagram"] = diagram  # dataclasses look the module up while it is defined
_spec.loader.exec_module(diagram)

NODES = {node.key: node for node in diagram.NODES}
N, D = 12, 2


def _exact():
    return CorrelationData(np.random.default_rng(1).normal(size=(N, D)))


def _all_uncertain():
    return CorrelationData(np.random.default_rng(2).normal(size=(N, D)), sigma=0.3)


def _every_channel():
    """One data set that uses every observation channel of the model."""
    values = np.random.default_rng(3).normal(size=(N, D))
    s_lo = np.zeros((N, D))
    s_hi = np.zeros((N, D))
    lower = np.full((N, D), np.nan)
    upper = np.full((N, D), np.nan)
    s_lo[1, 0] = s_hi[1, 0] = 0.3  # symmetric uncertainty, observed
    s_lo[2, 0], s_hi[2, 0] = 0.2, 0.4  # asymmetric uncertainty, observed
    for row in (3, 4, 5):  # uncertain and censored: upper limit, lower limit, interval
        s_lo[row, 0] = s_hi[row, 0] = 0.3
        values[row, 0] = np.nan
    upper[3, 0] = 1.0
    lower[4, 0] = -1.0
    lower[5, 0], upper[5, 0] = -0.5, 0.5
    values[6:9, 1] = np.nan  # exact and censored: upper limit, lower limit, interval
    upper[6, 1] = 1.0
    lower[7, 1] = -1.0
    lower[8, 1], upper[8, 1] = -0.5, 0.5
    values[9, 0] = np.nan  # missing, in a row that is otherwise exact
    values[1, 1] = np.nan  # missing, in a row with an uncertain entry
    return CorrelationData(values, sigma_lower=s_lo, sigma_upper=s_hi, lower=lower, upper=upper)


def _exact_with_missing():
    """Exact data in which every missingness pattern of two variables occurs."""
    values = np.random.default_rng(4).normal(size=(N, D))
    values[:2, 0] = np.nan
    values[2:5, 1] = np.nan
    return CorrelationData(values)


# name: (data factory, build_model options)
CONFIGS = {
    "exact": (_exact, {}),
    "exact, robust": (_exact, {"robust": True}),
    "all uncertain, robust, error scale": (_all_uncertain, {"robust": True, "error_scale": True}),
    "every channel": (_every_channel, {}),
    "every channel, robust, error scale": (_every_channel, {"robust": True, "error_scale": True}),
    "every channel, missing sampled": (_every_channel, {"marginalise_missing": False}),
    "missing": (_exact_with_missing, {}),
    "missing, robust": (_exact_with_missing, {"robust": True}),
    "missing sampled": (_exact_with_missing, {"marginalise_missing": False}),
    "null model": (_exact, {"independent": True}),
    "null model, uncertain": (_all_uncertain, {"independent": True}),
    "null model, missing": (_exact_with_missing, {"independent": True}),
}


def _build(name, **extra):
    factory, options = CONFIGS[name]
    model, info = build_model(factory(), **options, **extra)
    return model, info, options


def _graph(model):
    """Map every named variable of the model to the named variables it depends on."""
    return {name: set(parents) for name, parents in ModelGraph(model).make_compute_graph().items()}


def _free_parents(graph, model, term):
    """Free random variables that ``term`` depends on, looking through deterministics."""
    deterministics = {var.name for var in model.deterministics}
    todo, found = set(graph[term]), set()
    while todo:
        name = todo.pop()
        if name in deterministics:
            todo |= graph[name]
        else:
            found.add(name)
    return found


def _terms(key, info, names):
    """Variables of this model that hold the conditional density of the node ``key``."""
    if info.case == "observed":
        # Every entry is exact, so the true values are the data and "obs_z" is their density.
        return ("obs_z",) if key == "theta" else ()
    node = NODES[key]
    return tuple(
        name for name in sorted(names) if name in node.terms or name.startswith(node.term_prefixes)
    )


def _active(key, options):
    node = NODES[key]
    if node.kind == "fixed":
        return False  # known inputs are constants of the model, not variables
    if key == "R" and options.get("independent"):
        return False  # the null model fixes the correlation matrix to the identity
    if node.option:
        return bool(options.get(node.option.split("=")[0]))
    return True


def test_description_is_consistent():
    assert len(NODES) == len(diagram.NODES), "node keys must be unique"
    for parent, child in diagram.EDGES:
        assert parent in NODES and child in NODES
    assert len(set(diagram.EDGES)) == len(diagram.EDGES)
    for node in diagram.NODES:
        assert node.kind in {"latent", "observed", "fixed"}
        assert node.note_side in {"above", "below", "left", "right"}
        if node.option:
            assert node.option.endswith("=True")


def test_every_model_variable_belongs_to_a_node():
    claimed = set()
    prefixes = ()
    for node in diagram.NODES:
        claimed |= {*node.sources, *node.terms, *node.reported}
        prefixes += node.term_prefixes

    def unclaimed(names):
        return {name for name in names - claimed if not name.startswith(prefixes)}

    seen = set()
    for name in CONFIGS:
        model, _, _ = _build(name)
        seen |= set(_graph(model))
    # The mask of integrated-out entries is constant data that enters no density.
    assert unclaimed(seen) == {diagram.MASK}, (
        "model variables missing from scripts/model_diagram.py"
    )
    assert claimed - seen == set(), "scripts/model_diagram.py names variables the model lacks"
    for prefix in prefixes:
        assert any(name.startswith(prefix) for name in seen), f"no variable named {prefix}*"

    # The data containers of the mutable models are the only other variables without a
    # node.
    mutable = set()
    for name in ("exact", "every channel", "missing"):
        model, _, _ = _build(name, mutable_values=True)
        mutable |= set(_graph(model))
    assert unclaimed(mutable) == set(diagram.NOT_SHOWN)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_edges_match_the_model(name):
    model, info, options = _build(name)
    graph = _graph(model)
    checked = 0
    for key in NODES:
        expected = {
            parent for parent, child in diagram.EDGES if child == key and _active(parent, options)
        }
        for term in _terms(key, info, set(graph)):
            actual = set()
            for rv in _free_parents(graph, model, term):
                owners = {node.key for node in diagram.NODES if rv in node.sources}
                assert owners, f"{rv} (a parent of {term}) belongs to no node"
                actual |= owners
            assert actual - {key} == expected, f"parents of {term} in the '{name}' model"
            checked += 1
    assert checked, "no density term was checked"


def test_every_channel_data_use_every_channel():
    model, info, _ = _build("every channel")
    assert info.case == "augmented"
    assert set(NODES["x"].terms) <= set(_graph(model))
    # One missing entry is integrated out, the other is sampled with its row.
    assert info.n_marginalised == 1
    assert "obs_marginal_01" in _graph(model)


def test_missing_data_cover_every_pattern():
    model, info, _ = _build("missing")
    assert info.case == "marginal"
    assert {"obs_marginal_01", "obs_marginal_10", "obs_marginal_11"} <= set(_graph(model))
    assert not {"theta_free", "latent_logp"} & set(_graph(model))
    sampled, info, _ = _build("missing sampled")
    assert info.case == "augmented"
    assert {"theta_free", "latent_logp"} <= set(_graph(sampled))


def test_quoted_priors_are_the_defaults():
    mu_mean, mu_sd = DEFAULT_PRIORS["mu"]
    expected = {
        "mu": f"Normal({mu_mean:g}, {mu_sd:g})",
        "s": f"HalfCauchy({DEFAULT_PRIORS['sigma']:g})",
        "R": f"LKJ({DEFAULT_PRIORS['eta']:g})",
        "nu": f"1 + Exponential(1/{1 / DEFAULT_PRIORS['nu_rate']:g})",
        "f": f"LogNormal(0, {DEFAULT_PRIORS['error_scale_sd']:g})",
    }
    for key, prior in expected.items():
        assert prior in NODES[key].note


def test_draw_writes_the_figure(tmp_path):
    out = diagram.draw(tmp_path / "figures" / "model_dag.svg")
    text = out.read_text(encoding="utf-8")
    assert text.lstrip().startswith("<?xml") and "</svg>" in text
