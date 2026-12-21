"""Rendering tests for the multi-variable plotting paths (3 variables, robust, error scale)."""

from __future__ import annotations

import re
import warnings

import matplotlib
import numpy as np
import pytest
import xarray as xr
from matplotlib.collections import LineCollection

from conftest import make_gaussian_data_3d, posterior_tree, unfitted
from pybaycor import BayesianCorrelation
from pybaycor.plotting import _GID_OBSERVED as GID_OBSERVED
from pybaycor.plotting import _GID_REPLICATE as GID_REPLICATE
from pybaycor.plotting import _ppc_per_variable, _ppc_pit_values, plot_ppc

matplotlib.use("Agg")

import matplotlib.pyplot as plt


@pytest.fixture(scope="module")
def fitted_3d():
    data, _ = make_gaussian_data_3d(30, seed=4)
    sig = np.zeros(data.shape)
    sig[:, 0] = np.linspace(0.1, 0.4, 30)  # uncertain first variable, exact others
    cens = np.zeros(data.shape, dtype=int)
    cens[:3, 2] = -1  # three upper limits on the third variable
    bc = BayesianCorrelation(
        data, sigma=sig, censoring=cens, robust=True, error_scale=True, names=["a", "b", "c"]
    )
    bc.fit(
        draws=60,
        tune=60,
        chains=1,
        nuts_sampler="pymc",
        progressbar=False,
        compute_convergence_checks=False,
        random_seed=4,
    )
    return bc


def test_plot_corner_pair_grid(fitted_3d):
    fig = fitted_3d.plot_corner()
    # 3 coefficients + nu + 3 error scales -> a 7x7 lower-triangular pair grid.
    assert len(fig.axes) >= 7
    plt.close(fig)
    fig = fitted_3d.plot_corner(point_estimate="median", marginal_kind="hist")
    plt.close(fig)


def test_plot_data_grid_and_legend(fitted_3d):
    fig = fitted_3d.plot_data(n_ellipses=3)
    axes = np.asarray(fig.axes)
    assert axes.size == 4  # (n_dim - 1) ** 2 panels
    legends = [ax.get_legend() for ax in axes if ax.get_legend() is not None]
    assert len(legends) == 1
    labels = {t.get_text() for t in legends[0].get_texts()}
    assert {"data", "censored (limit)", "inferred true values"} <= labels
    assert any("Gaussian approx" in lab for lab in labels)
    plt.close(fig)


def test_plot_data_into_user_axes(fitted_3d):
    fig, grid = plt.subplots(2, 2)
    out = fitted_3d.plot_data(axes=grid, plot_fitted=False)
    assert out is fig
    assert grid[0, 0].get_xlabel() == "" and grid[1, 0].get_xlabel() == "a"
    plt.close(fig)


def test_plot_data_colour_applies_to_error_bars_and_arrows(fitted_3d):
    fig = fitted_3d.plot_data(color="red", plot_fitted=False)
    ax = fig.axes[0]  # panel (0, 0): a vs b, with error bars on a
    lines = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert lines, "error bars expected"
    assert np.allclose(lines[0].get_color()[0][:3], [1.0, 0.0, 0.0])
    arrows = [a for a in fig.axes[2].get_children() if type(a).__name__ == "Annotation"]
    assert arrows and all(
        np.allclose(a.arrow_patch.get_edgecolor()[:3], [1.0, 0.0, 0.0]) for a in arrows
    )
    plt.close(fig)


# Only two rows have both coordinates, which triggers the identifiability warning.
@pytest.mark.filterwarnings("ignore:.*weakly identified:UserWarning")
def test_missing_coordinates_have_axis_rugs():
    from pybaycor import CorrelationData, Standardisation
    from pybaycor.model import ModelInfo
    from pybaycor.plotting import _draw_panel, _PosteriorSummary

    values = np.array([[np.nan, 0.5], [0.6, np.nan], [1.0, 1.2], [1.5, 1.0]])
    sigma = np.zeros(values.shape)
    sigma[2, 0] = 0.1
    data = CorrelationData(values, sigma=sigma)
    summary = _PosteriorSummary(
        mu=np.zeros(2),
        cov=np.eye(2),
        vals_mean=np.nan_to_num(values),
        vals_sd=np.zeros_like(values),
        mu_draws=None,
        cov_draws=None,
    )
    info = ModelInfo(
        transform=Standardisation.identity(2), robust=False, error_scale=False, case="augmented"
    )
    fig, ax = plt.subplots()
    _draw_panel(
        ax,
        data,
        summary,
        info,
        0,
        1,
        plot_input=True,
        plot_fitted=True,
        prob=0.95,
        color_input="black",
        color_fitted="blue",
        scatter_kwargs={},
    )
    # Tick markers that point into the panel, so the edge of the axes does not cut them:
    # TICKRIGHT (1) on the y axis where x is missing, TICKUP (2) on the x axis where y is.
    rugs = {line.get_marker(): line for line in ax.lines}
    assert {1, 2} <= set(rugs)
    assert rugs[1].get_clip_on() and rugs[2].get_clip_on()
    # One legend entry for both, with a label that does not depend on the panel.
    labels = [line.get_label() for line in ax.lines]
    assert labels.count("one coordinate missing") == 1
    for collection in ax.collections:
        if isinstance(collection, LineCollection):
            assert all(np.isfinite(segment).all() for segment in collection.get_segments())
    plt.close(fig)


@pytest.mark.filterwarnings("ignore:.*weakly identified:UserWarning")
@pytest.mark.filterwarnings("ignore:.*every variable missing:UserWarning")
def test_censored_or_empty_rows_with_missing_coordinates():
    from pybaycor import CorrelationData, Standardisation
    from pybaycor.model import ModelInfo
    from pybaycor.plotting import _draw_panel, _PosteriorSummary

    nan = np.nan
    values = np.array(
        [
            [1.0, 1.2],
            [1.5, 1.0],
            [nan, 0.5],  # x missing, y observed: tick on the y axis
            [nan, nan],  # x an upper limit, y missing: caret on the x axis
            [nan, nan],  # x missing, y interval-censored: dashed segment on the y axis
            [nan, nan],  # nothing observed: not drawn at all
        ]
    )
    lower = np.full(values.shape, nan)
    upper = np.full(values.shape, nan)
    upper[3, 0] = 0.8
    lower[4, 1], upper[4, 1] = 0.2, 0.9
    data = CorrelationData(values, lower=lower, upper=upper)
    assert data.is_missing.all(axis=1).sum() == 1
    summary = _PosteriorSummary(
        mu=np.zeros(2),
        cov=np.eye(2),
        vals_mean=np.nan_to_num(values),
        vals_sd=np.full(values.shape, 0.1),
        mu_draws=None,
        cov_draws=None,
    )
    info = ModelInfo(
        transform=Standardisation.identity(2), robust=False, error_scale=False, case="augmented"
    )
    fig, ax = plt.subplots()
    _draw_panel(
        ax,
        data,
        summary,
        info,
        0,
        1,
        plot_input=True,
        plot_fitted=True,
        prob=0.95,
        color_input="black",
        color_fitted="blue",
        scatter_kwargs={},
    )
    markers = [line.get_marker() for line in ax.lines]
    assert 1 in markers  # TICKRIGHT: the plain rug
    assert 4 in markers  # CARETLEFT: an upper limit on x, true value to the left
    dashed = [line for line in ax.lines if line.get_linestyle() == "--"]
    assert len(dashed) == 1
    np.testing.assert_allclose(dashed[0].get_ydata(), [0.2, 0.9])
    labels = [line.get_label() for line in ax.lines]
    assert labels.count("one coordinate missing") == 1
    assert labels.count("limit, other coordinate missing") == 1
    # The inferred values of rows 2, 3 and 4 are overlaid; the empty row 5 is not.
    (inferred,) = [c for c in ax.containers if c.get_label() == "inferred true values"]
    assert len(inferred.lines[0].get_xdata()) == 3
    plt.close(fig)


def test_plot_trace_rows(fitted_3d):
    fig = fitted_3d.plot_trace()
    # mu[a..c], corr[a~b], corr[a~c], corr[b~c], nu, error_scale[a..c] -> 10 rows x 2
    assert len(fig.axes) == 20
    plt.close(fig)


# ------------------------------------------------------------ posterior predictive
# Most tests below draw from synthetic arrays or from a posterior written directly
# (conftest.posterior_tree), so they need no fit.
THIS_FILE = __file__


def synthetic_ppc(
    n_rep=60,
    n=40,
    names=("a", "b"),
    *,
    seed=0,
    shift=0.0,
    missing=None,
    censored=None,
    recensor=True,
    limit=-0.5,
):
    """A tree like the result of ``sample_posterior_predictive``, from standard Normals.

    ``missing`` and ``censored`` map a column index to the rows that are missing or
    upper limits (at ``limit``) in the input. With ``recensor`` the replicates of the
    censored entries are censored whenever they fall below the limit.
    """
    rng = np.random.default_rng(seed)
    k = len(names)
    rep = rng.normal(size=(1, n_rep, n, k))
    obs = rng.normal(size=(n, k)) + shift
    obs_flags = np.zeros((n, k), dtype=bool)
    rep_flags = np.zeros(rep.shape, dtype=bool)
    for col, rows in (censored or {}).items():
        obs_flags[rows, col] = True
        obs[rows, col] = limit
        if recensor:
            below = np.zeros(rep.shape, dtype=bool)
            below[..., rows, col] = rep[..., rows, col] < limit
            rep_flags |= below
            rep[below] = limit
    for col, rows in (missing or {}).items():
        obs[rows, col] = np.nan
        rep[..., rows, col] = np.nan
    point = {"point": np.arange(n), "feature": list(names)}
    sample = {"chain": [0], "draw": np.arange(n_rep), **point}
    dims = ("chain", "draw", "point", "feature")
    return xr.DataTree.from_dict(
        {
            "posterior_predictive": xr.Dataset({"obs": (dims, rep)}, coords=sample),
            "observed_data": xr.Dataset({"obs": (dims[2:], obs)}, coords=point),
            "censoring": xr.Dataset(
                {"predictive": (dims, rep_flags), "observed": (dims[2:], obs_flags)},
                coords=sample,
                attrs={"recensor": int(recensor)},
            ),
        }
    )


def panels(fig):
    """The panels of a figure, in order (axes with a title)."""
    return [ax for ax in fig.axes if ax.get_title()]


def panel_titles(fig):
    return [ax.get_title() for ax in panels(fig)]


def artists(ax, gid):
    return [a for a in ax.get_children() if a.get_gid() == gid]


def x_values(artist):
    """The x coordinates an artist is drawn at (a line or a collection of dots)."""
    if hasattr(artist, "get_xdata"):
        return np.asarray(artist.get_xdata(), dtype=float)
    return np.asarray(artist.get_offsets(), dtype=float)[:, 0]


def curve_data(fig):
    """The coordinates of every replicate and input curve of a figure."""
    out = []
    for ax in panels(fig):
        for gid in (GID_REPLICATE, GID_OBSERVED):
            out.extend(np.asarray(line.get_xydata()) for line in artists(ax, gid))
    return out


def ppc_warnings(record):
    """The warnings pybaycor raises about a predictive check, among those recorded."""
    keys = ("censored entries", "recensor=False", "replicated data sets")
    return [w for w in record if any(key in str(w.message) for key in keys)]


def without_recensor_attribute(ppc, censoring=None):
    """A copy of a predictive tree whose censoring group does not say how it was made."""
    flags = ppc["censoring"].to_dataset() if censoring is None else censoring
    flags = flags.copy()
    flags.attrs.clear()
    groups = {name: ppc[name].to_dataset() for name in ("posterior_predictive", "observed_data")}
    return xr.DataTree.from_dict({**groups, "censoring": flags})


def unfitted_gaussian(n_chain=1, n_draw=1, *, n=30, names=("a", "b"), **kwargs):
    """A model of standard Normal data whose posterior is written directly (no fit)."""
    data = np.random.default_rng(3).normal(size=(n, len(names)))
    k = len(names)
    trace = posterior_tree(np.zeros(k), np.eye(k), n_chain=n_chain, n_draw=n_draw)
    return unfitted(data, trace, names=list(names), **kwargs)


class SimulationSpy:
    """Record the calls of ``sample_posterior_predictive`` and pass them on."""

    def __init__(self, monkeypatch):
        self.calls = []
        original = BayesianCorrelation.sample_posterior_predictive
        spy = self

        def wrapper(bc, *args, **kwargs):
            spy.calls.append(kwargs)
            return original(bc, *args, **kwargs)

        monkeypatch.setattr(BayesianCorrelation, "sample_posterior_predictive", wrapper)


@pytest.mark.parametrize("kind", [None, "kde", "hist", "ecdf", "dot", "auto", "KDE", " Ecdf "])
def test_plot_ppc_distribution_panels(kind):
    ppc = synthetic_ppc(names=("log M", "log L"))
    fig = plot_ppc(ppc, kind, num_samples=7)
    axes = panels(fig)
    assert [ax.get_title() for ax in axes] == ["log M", "log L"]
    assert [ax.get_xlabel() for ax in axes] == ["log M", "log L"]
    for ax in axes:
        assert len(artists(ax, GID_REPLICATE)) == 7
        assert len(artists(ax, GID_OBSERVED)) == 1
    # One legend, in the first panel, tells the input from the replicated data.
    legends = [ax.get_legend() for ax in axes]
    assert legends[0] is not None and legends[1] is None
    assert [t.get_text() for t in legends[0].get_texts()] == [
        "input data",
        "replicated data (7 sets)",
    ]
    plt.close(fig)


def test_plot_ppc_number_of_replicates():
    ppc = synthetic_ppc(n_rep=60)
    fig = plot_ppc(ppc)
    assert len(artists(panels(fig)[0], GID_REPLICATE)) == 50  # the default of ArviZ
    plt.close(fig)
    # More than there are: all of them, without the warning ArviZ would raise.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = plot_ppc(ppc, num_samples=200)
    assert not [w for w in record if "num_samples" in str(w.message)]
    assert len(artists(panels(fig)[0], GID_REPLICATE)) == 60
    plt.close(fig)
    one = synthetic_ppc(n_rep=1)
    fig = plot_ppc(one)
    assert len(artists(panels(fig)[0], GID_REPLICATE)) == 1
    assert panels(fig)[0].get_legend().get_texts()[1].get_text() == "replicated data (1 set)"
    plt.close(fig)


@pytest.mark.parametrize("kind", ["ecdf", "kde", "dot"])
def test_plot_ppc_does_not_swap_input_and_replicates(kind):
    ppc = synthetic_ppc(shift=100.0)  # the input lies far from every replicate
    fig = plot_ppc(ppc, kind, num_samples=5)
    for ax in panels(fig):
        (observed,) = artists(ax, GID_OBSERVED)
        assert np.nanmin(x_values(observed)) > 50.0
        for replicate in artists(ax, GID_REPLICATE):
            assert np.nanmax(x_values(replicate)) < 50.0
    plt.close(fig)


def test_plot_ppc_pit_panels(tmp_path):
    ppc = synthetic_ppc(n_rep=120, names=("a", "b", "c"))
    out = tmp_path / "pit.png"
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = plot_ppc(ppc, "pit", plotfile=str(out))
    assert not ppc_warnings(record)
    assert out.exists() and out.stat().st_size > 0
    axes = panels(fig)
    assert [ax.get_title() for ax in axes] == ["a", "b", "c"]
    assert all(ax.get_xlabel() == "PIT" for ax in axes)
    assert all(ax.get_legend() is None for ax in axes)
    for ax in axes:
        # ArviZ annotates each panel with the result of its test of uniformity. The
        # wording is ArviZ's; where it has the form "p=<number>" the number is a
        # probability.
        texts = [t.get_text() for t in ax.texts]
        assert any(text.strip() for text in texts)
        for text in texts:
            for number in re.findall(r"p\s*=\s*([0-9.]+(?:[eE][-+]?[0-9]+)?)", text):
                assert 0.0 <= float(number) <= 1.0
        # The curve itself: the PIT values lie between 0 and 1.
        assert ax.lines
        x = np.concatenate([np.asarray(line.get_xdata(), dtype=float) for line in ax.lines])
        assert np.nanmin(x) >= -1e-9 and np.nanmax(x) <= 1.0 + 1e-9
    plt.close(fig)
    fig = plot_ppc(ppc, "PIT", var_names="b")
    assert panel_titles(fig) == ["b"]
    plt.close(fig)


def test_plot_ppc_pit_needs_enough_replicates():
    with pytest.raises(ValueError, match="holds only 1") as err:
        plot_ppc(synthetic_ppc(n_rep=1), "pit")
    # The message names the remedy for both ways of calling.
    assert 'bc.plot_ppc("pit", draws=500)' in str(err.value)
    assert "sample_posterior_predictive(draws=500)" in str(err.value)
    with pytest.warns(UserWarning, match="only 60 replicated data sets") as record:
        fig = plot_ppc(synthetic_ppc(n_rep=60), "pit")
    plt.close(fig)
    (warning,) = ppc_warnings(record)
    assert 'bc.plot_ppc("pit", draws=500)' in str(warning.message)
    assert "sample_posterior_predictive(draws=500)" in str(warning.message)
    assert warning.filename == THIS_FILE


def test_plot_ppc_rejects_options_that_do_not_apply():
    ppc = synthetic_ppc(n_rep=120)
    with pytest.raises(ValueError, match="num_samples applies to the distribution kinds"):
        plot_ppc(ppc, "pit", num_samples=10)
    for method in ("envelope", "Envelope", " ENVELOPE "):
        with pytest.raises(ValueError, match="is not supported with the installed ArviZ") as err:
            plot_ppc(ppc, "pit", method=method)
        assert repr(method) in str(err.value)
        assert "prit_c" not in str(err.value)
    for option, value in (("sample_dims", ["draw"]), ("coords", {"point": [0, 1]})):
        for kind in (None, "pit"):
            with pytest.raises(ValueError, match=f"{option}= is not supported by plot_ppc"):
                plot_ppc(ppc, kind, **{option: value})
    # The PIT values reach ArviZ in a group of their own.
    for option, value in (("group", "prior_predictive"), ("filter_vars", "like")):
        with pytest.raises(ValueError, match=f"{option}= is not supported by the PIT check"):
            plot_ppc(ppc, "pit", **{option: value})
        fig = plot_ppc(ppc, "pit", **{option: None})
        plt.close(fig)
    with pytest.raises(ValueError, match=r"Unknown kind 'violin'.*'kde'.*'pit'"):
        plot_ppc(ppc, "violin")
    with pytest.raises(ValueError, match="Unknown kind 3"):
        plot_ppc(ppc, 3)
    for bad in (0, -1, 2.5, True, "10"):
        with pytest.raises(ValueError, match="num_samples must be a positive integer"):
            plot_ppc(ppc, num_samples=bad)
    with pytest.raises(ValueError, match="backend='bokeh'"):
        plot_ppc(ppc, backend="bokeh")


def test_plot_ppc_rejects_options_before_warning():
    # A tree that raises two warnings when drawn; an invalid option is reported first.
    ppc = synthetic_ppc(n_rep=60, censored={1: [0, 1, 2]}, recensor=False)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="is not supported with the installed ArviZ"):
            plot_ppc(ppc, "pit", method="Envelope")
        with pytest.raises(ValueError, match="coords= is not supported"):
            plot_ppc(ppc, coords={"point": [0]})
    assert not record


@pytest.mark.parametrize("kind", [None, "pit"])
@pytest.mark.parametrize("backend", [None, "matplotlib"])
def test_plot_ppc_accepts_the_default_backend(kind, backend):
    # None is how ArviZ spells "the default backend"; so are None for the two options
    # that are otherwise rejected.
    ppc = synthetic_ppc(n_rep=120)
    fig = plot_ppc(ppc, kind, backend=backend, coords=None, sample_dims=None)
    assert panel_titles(fig) == ["a", "b"]
    plt.close(fig)


def test_plot_ppc_too_many_variables():
    import arviz as az

    names = tuple(f"v{i}" for i in range(5))
    ppc = synthetic_ppc(n_rep=120, n=10, names=names)
    with az.rc_context(rc={"plot.max_subplots": 4}):
        for kind in (None, "pit"):
            with pytest.raises(ValueError, match=r"5 variables are more than.*var_names="):
                plot_ppc(ppc, kind)
        fig = plot_ppc(ppc, var_names=names[:4])
        assert panel_titles(fig) == list(names[:4])
        plt.close(fig)
    with az.rc_context(rc={"plot.max_subplots": None}):
        fig = plot_ppc(ppc)
        assert panel_titles(fig) == list(names)
        plt.close(fig)


@pytest.mark.parametrize("kind", ["ecdf", "pit"])
def test_plot_ppc_without_titles(kind):
    ppc = synthetic_ppc(n_rep=120)
    fig = plot_ppc(ppc, kind, visuals={"title": False})
    assert not panel_titles(fig)
    drawn = [ax for ax in fig.axes if ax.lines]
    assert len(drawn) == 2
    # The x label still names the variable.
    expected = ["a", "b"] if kind == "ecdf" else ["PIT of a", "PIT of b"]
    assert [ax.get_xlabel() for ax in drawn] == expected
    plt.close(fig)
    if kind == "pit":
        # Without the x label as well, nothing is added.
        fig = plot_ppc(ppc, kind, visuals={"title": False, "xlabel": False})
        assert not any(ax.get_xlabel() for ax in fig.axes)
        plt.close(fig)
        # With the titles, the label is ArviZ's.
        fig = plot_ppc(ppc, kind)
        assert all(ax.get_xlabel() == "PIT" for ax in panels(fig))
        plt.close(fig)


@pytest.mark.parametrize("kind", ["ecdf", "kde"])
def test_plot_ppc_legend_shows_the_curves_as_drawn(kind):
    ppc = synthetic_ppc()
    for visuals, expected in ((None, None), ({"predictive_dist": {"alpha": 0.8}}, 0.8)):
        kwargs = {} if visuals is None else {"visuals": visuals}
        fig = plot_ppc(ppc, kind, num_samples=5, **kwargs)
        ax = panels(fig)[0]
        (observed,) = artists(ax, GID_OBSERVED)
        replicate = artists(ax, GID_REPLICATE)[0]
        input_handle, replicate_handle = ax.get_legend().legend_handles
        assert replicate_handle.get_alpha() == replicate.get_alpha()
        assert input_handle.get_alpha() == observed.get_alpha()
        if expected is not None:
            assert replicate_handle.get_alpha() == pytest.approx(expected)
        from matplotlib.colors import to_rgba

        assert to_rgba(replicate_handle.get_color()) == to_rgba(replicate.get_color())
        assert to_rgba(input_handle.get_color()) == to_rgba(observed.get_color())
        plt.close(fig)


def test_plot_ppc_var_names():
    ppc = synthetic_ppc(names=("a", "b", "c"))
    fig = plot_ppc(ppc, var_names=["c", "a"])
    assert panel_titles(fig) == ["c", "a"]
    plt.close(fig)
    fig = plot_ppc(ppc, "hist", var_names="b")
    assert panel_titles(fig) == ["b"]
    plt.close(fig)
    with pytest.raises(ValueError, match="var_names is empty"):
        plot_ppc(ppc, var_names=[])
    with pytest.raises(KeyError, match="Unknown variable"):
        plot_ppc(ppc, var_names=["a", "nope"])
    with pytest.raises(ValueError, match="more than once"):
        plot_ppc(ppc, var_names=["a", "a"])


@pytest.mark.parametrize("kind", [None, "pit"])
@pytest.mark.parametrize(
    ("names", "missing"),
    [
        (("point", "sample", "chain", "draw"), None),
        (("point", "feature"), {0: [1, 2]}),
        (("a", "point_a"), {0: [1, 2]}),
        (("__pybaycor_var_1__", "obs"), {1: [0]}),
    ],
)
def test_plot_ppc_names_do_not_collide_with_internal_names(kind, names, missing):
    ppc = synthetic_ppc(n_rep=120, names=names, missing=missing)
    fig = plot_ppc(ppc, kind)
    assert panel_titles(fig) == list(names)
    plt.close(fig)


def test_plot_ppc_rejects_duplicate_names():
    ppc = synthetic_ppc(names=("a", "a", "b"))
    with pytest.raises(ValueError, match=r"not unique.*'a'"):
        plot_ppc(ppc)
    with pytest.raises(ValueError, match="not unique"):
        plot_ppc(ppc, "pit", var_names=["b"])


def test_plot_ppc_drops_missing_entries():
    ppc = synthetic_ppc(n_rep=30, n=25, names=("u", "v"), missing={1: [2, 7, 9]})
    tree, labels, columns = _ppc_per_variable(ppc, None)
    assert list(labels.values()) == ["u", "v"] and columns == [0, 1]
    key_u, key_v = labels
    predictive = tree["posterior_predictive"]
    observed = tree["observed_data"]
    assert observed[key_u].shape == (25,) and observed[key_v].shape == (22,)
    assert predictive[key_u].shape == (1, 30, 25) and predictive[key_v].shape == (1, 30, 22)
    assert predictive[key_u].dims[:2] == ("chain", "draw")
    assert predictive[key_u].dims[2] != predictive[key_v].dims[2]
    assert np.isfinite(predictive[key_v].values).all() and np.isfinite(observed[key_v].values).all()
    full = ppc["observed_data"]["obs"].values
    np.testing.assert_array_equal(observed[key_v].values, full[np.isfinite(full[:, 1]), 1])
    kept = np.isfinite(full[:, 1])
    np.testing.assert_array_equal(
        predictive[key_v].values, ppc["posterior_predictive"]["obs"].values[..., kept, 1]
    )
    for kind in (None, "ecdf"):
        fig = plot_ppc(ppc, kind)
        assert panel_titles(fig) == ["u", "v"]
        plt.close(fig)
    # ArviZ cannot draw dot plots of variables with different numbers of entries.
    with pytest.raises(ValueError, match="kind='dot' needs the same number"):
        plot_ppc(ppc, "dot")
    fig = plot_ppc(ppc, "dot", var_names="v")
    assert panel_titles(fig) == ["v"]
    plt.close(fig)


def test_plot_ppc_warns_about_censored_variables():
    ppc = synthetic_ppc(n_rep=120, names=("a", "b", "c"), censored={2: [0, 1, 2, 3]})
    with pytest.warns(UserWarning, match=r"\['c'\] have censored entries.*kind='pit'") as record:
        fig = plot_ppc(ppc)
    plt.close(fig)
    (warning,) = ppc_warnings(record)
    assert warning.filename == THIS_FILE  # attributed to the caller
    # Neither the panels of the other variables nor the PIT check are affected.
    for kwargs in ({"var_names": ["a", "b"]}, {"kind": "pit"}, {"kind": "pit", "var_names": "c"}):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            fig = plot_ppc(ppc, **kwargs)
        assert not ppc_warnings(record), kwargs
        plt.close(fig)


@pytest.mark.parametrize("kind", [None, "pit"])
@pytest.mark.parametrize("with_attribute", [True, False])
def test_plot_ppc_warns_about_trees_without_recensoring(kind, with_attribute):
    ppc = synthetic_ppc(n_rep=120, censored={1: [0, 1, 2, 3]}, recensor=False)
    if not with_attribute:  # e.g. a tree written by hand: the masks are the evidence
        ppc = without_recensor_attribute(ppc)
    with pytest.warns(UserWarning, match="recensor=False") as record:
        fig = plot_ppc(ppc, kind)
    plt.close(fig)
    messages = [str(w.message) for w in ppc_warnings(record)]
    if with_attribute:
        # The tree says how it was made.
        assert len(messages) == 1 and "was simulated with recensor=False" in messages[0]
    else:
        # The masks only suggest it, so the message says "may", and the warning about
        # the distribution panels of censored variables is raised as well.
        assert "may have been simulated with recensor=False" in messages[0]
        assert "['b']" in messages[0]
        assert len(messages) == (1 if kind == "pit" else 2)
        if kind != "pit":
            assert "['b'] have censored entries" in messages[1]
    # Without censored entries in the input, or in the panels shown, there is no issue.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = plot_ppc(ppc, kind, var_names="a")
        plt.close(fig)
        fig = plot_ppc(synthetic_ppc(n_rep=120, recensor=False), kind)
        plt.close(fig)
    assert not ppc_warnings(record)


@pytest.mark.parametrize("kind", [None, "pit"])
def test_plot_ppc_recensor_hint_can_be_a_false_alarm(kind):
    # Re-censored, but the one limit of 'b' lies 8 standard deviations below the mean
    # and there are few replicated data sets, so no replicate is censored.
    ppc = synthetic_ppc(n_rep=5 if kind is None else 120, censored={1: [0]}, limit=-8.0)
    assert not ppc["censoring"]["predictive"].values.any()
    ppc = without_recensor_attribute(ppc)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = plot_ppc(ppc, kind)
    plt.close(fig)
    messages = [str(w.message) for w in ppc_warnings(record)]
    assert "may have been simulated with recensor=False" in messages[0]
    assert "was simulated" not in messages[0]
    # The hint does not replace the warning about the distribution panels.
    if kind is None:
        assert len(messages) == 2 and "['b'] have censored entries" in messages[1]
    else:
        assert len(messages) == 1
    assert all(w.filename == THIS_FILE for w in ppc_warnings(record))


def test_plot_ppc_recensor_hint_looks_at_the_plotted_variables_only():
    # 'b' and 'c' both have upper limits in the input. The replicates of 'b' are
    # censored at times, those of 'c' never.
    ppc = synthetic_ppc(n_rep=120, names=("a", "b", "c"), censored={1: [0, 1, 2], 2: [0, 1]})
    flags = ppc["censoring"].to_dataset()
    assert flags["predictive"].sel(feature="b").values.any()
    predictive = flags["predictive"].copy(deep=True)
    predictive.loc[{"feature": "c"}] = False
    ppc = without_recensor_attribute(ppc, flags.assign(predictive=predictive))
    for var_names, hinted in ((["a", "b"], None), (["c"], "['c']"), (None, "['c']")):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            fig = plot_ppc(ppc, "pit", var_names=var_names)
        plt.close(fig)
        messages = [str(w.message) for w in ppc_warnings(record)]
        if hinted is None:
            assert not messages
        else:
            assert len(messages) == 1 and f"recensor=False: {hinted} have" in messages[0]


@pytest.mark.parametrize("with_labels", [True, False])
def test_plot_ppc_reads_the_censoring_flags_by_variable(with_labels):
    # Only 'c' (the last of three variables) has censored entries. There are more
    # points than variables, so a positional reading of a transposed mask would take
    # points for variables.
    ppc = synthetic_ppc(n_rep=120, n=12, names=("a", "b", "c"), censored={2: [0, 1, 2, 3]})
    flags = ppc["censoring"].to_dataset()
    transposed = flags.transpose("feature", "point", "draw", "chain")
    assert transposed["observed"].dims == ("feature", "point")
    variants = [transposed]
    if with_labels:  # the variables in another order as well
        variants.append(transposed.isel(feature=[2, 0, 1]))
        variants.append(flags.isel(feature=[1, 2, 0]))
    else:
        variants = [v.drop_vars("feature") for v in variants]
    groups = {name: ppc[name].to_dataset() for name in ("posterior_predictive", "observed_data")}
    for variant in variants:
        tree = xr.DataTree.from_dict({**groups, "censoring": variant})
        with pytest.warns(UserWarning, match=r"\['c'\] have censored entries"):
            fig = plot_ppc(tree)
        plt.close(fig)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            fig = plot_ppc(tree, var_names=["a", "b"])
        plt.close(fig)
        assert not ppc_warnings(record)


def test_plot_ppc_rejects_a_censoring_group_of_other_variables():
    ppc = synthetic_ppc(n_rep=120, names=("a", "b"), censored={1: [0, 1]})
    groups = {name: ppc[name].to_dataset() for name in ("posterior_predictive", "observed_data")}
    flags = ppc["censoring"].to_dataset()
    renamed = flags.assign_coords(feature=["a", "z"])
    with pytest.raises(ValueError, match="0 entries for the variable 'b'"):
        plot_ppc(xr.DataTree.from_dict({**groups, "censoring": renamed}))
    no_feature = flags.rename(feature="column")
    with pytest.raises(ValueError, match="no 'feature' dimension"):
        plot_ppc(xr.DataTree.from_dict({**groups, "censoring": no_feature}))


def test_plot_ppc_rejects_other_trees():
    ppc = synthetic_ppc()
    with pytest.raises(ValueError, match="posterior_predictive/obs"):
        plot_ppc(xr.DataTree.from_dict({"observed_data": ppc["observed_data"].to_dataset()}))
    only_predictive = {"posterior_predictive": ppc["posterior_predictive"].to_dataset()}
    with pytest.raises(ValueError, match="observed_data/obs"):
        plot_ppc(xr.DataTree.from_dict(only_predictive))
    # The trace of a fit is not a predictive tree.
    with pytest.raises(ValueError, match="sample_posterior_predictive"):
        plot_ppc(posterior_tree([0.0, 0.0], np.eye(2)))
    # A tree without the censoring group is drawn without the checks that need it.
    bare = {name: ppc[name].to_dataset() for name in ("posterior_predictive", "observed_data")}
    fig = plot_ppc(xr.DataTree.from_dict(bare))
    assert panel_titles(fig) == ["a", "b"]
    plt.close(fig)


# -- the method --------------------------------------------------------------------
@pytest.mark.parametrize(
    ("n_chain", "n_draw", "kwargs", "expected"),
    [
        (1, 1, {}, 50),  # a point estimate: as many as are drawn
        (1, 1, {"num_samples": 7}, 7),
        (1, 1, {"kind": "pit"}, 500),
        (2, 10, {}, 20),  # fewer posterior draws than curves: one data set per draw
        (2, 10, {"kind": "pit"}, 500),
        (4, 100, {}, 50),  # not one per posterior draw
        (4, 100, {"kind": "ecdf", "num_samples": 12}, 12),
        (4, 100, {"draws": 30}, 30),
        (4, 100, {"kind": "pit", "draws": 150}, 150),
    ],
)
def test_plot_ppc_default_number_of_simulations(monkeypatch, n_chain, n_draw, kwargs, expected):
    bc = unfitted_gaussian(n_chain, n_draw)
    spy = SimulationSpy(monkeypatch)
    fig = bc.plot_ppc(random_seed=1, **kwargs)
    assert [call["draws"] for call in spy.calls] == [expected]
    if kwargs.get("kind") != "pit":
        drawn = min(expected, kwargs.get("num_samples", 50))
        assert len(artists(panels(fig)[0], GID_REPLICATE)) == drawn
    plt.close(fig)


def test_plot_ppc_uses_a_given_simulation(monkeypatch):
    bc = unfitted_gaussian()
    ppc = bc.sample_posterior_predictive(draws=8, random_seed=1)
    spy = SimulationSpy(monkeypatch)
    fig = bc.plot_ppc("ecdf", ppc=ppc, draws=300, random_seed=2)
    assert not spy.calls  # nothing was simulated
    ax = panels(fig)[0]
    assert len(artists(ax, GID_REPLICATE)) == 8
    # The curves are those of the given data sets: an ECDF spans the values of its
    # set. Compared to a relative 1e-6, in case the curve is not drawn at the exact
    # values.
    rep = ppc["posterior_predictive"]["obs"].values[0, :, :, 0]
    spans = sorted(
        (float(np.nanmin(x_values(a))), float(np.nanmax(x_values(a))))
        for a in artists(ax, GID_REPLICATE)
    )
    expected = sorted(zip(rep.min(axis=1).tolist(), rep.max(axis=1).tolist(), strict=True))
    np.testing.assert_allclose(spans, expected, rtol=1e-6, atol=1e-9)
    # Data sets simulated with another seed span other values.
    other = bc.sample_posterior_predictive(draws=8, random_seed=2)
    other = other["posterior_predictive"]["obs"].values[0, :, :, 0]
    assert not np.allclose(spans, sorted(zip(other.min(axis=1), other.max(axis=1), strict=True)))
    plt.close(fig)


def test_plot_ppc_seed_is_reproducible():
    bc = unfitted_gaussian(2, 50)
    figures = [bc.plot_ppc("ecdf", random_seed=seed, num_samples=6) for seed in (1, 1, 2)]
    first, again, other = (curve_data(fig) for fig in figures)
    assert len(first) == 2 * (6 + 1)
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a, b)
    assert any(not np.array_equal(a, b) for a, b in zip(first, other, strict=True))
    for fig in figures:
        plt.close(fig)


def test_plot_ppc_without_a_seed_differs_between_calls():
    bc = unfitted_gaussian(2, 50)
    figures = [bc.plot_ppc("ecdf", num_samples=6) for _ in range(2)]
    first, second = (curve_data(fig) for fig in figures)
    assert len(first) == len(second) == 2 * (6 + 1)
    # The input curve is the same; the replicated data sets are new each time.
    assert any(not np.array_equal(a, b) for a, b in zip(first, second, strict=True))
    for fig in figures:
        plt.close(fig)


# -- the PIT values -----------------------------------------------------------------
def per_variable_tree(obs, rep):
    """A tree as ``_ppc_per_variable`` returns it, for one variable ``v``."""
    n_rep, n = rep.shape
    coords = {"p": np.arange(n)}
    return xr.DataTree.from_dict(
        {
            "posterior_predictive": xr.Dataset(
                {"v": (("chain", "draw", "p"), rep[None])},
                coords={"chain": [0], "draw": np.arange(n_rep), **coords},
            ),
            "observed_data": xr.Dataset({"v": (("p",), obs)}, coords=coords),
        }
    )


def test_ppc_pit_values_are_randomised_ranks():
    # Five entries with 9 replicates each: (below, ties) = (0, 0), (9, 0), (4, 0),
    # (0, 3) for an upper limit censored again in 3 replicates, and (2, 7).
    rep = np.zeros((9, 5))
    rep[:, 0] = np.arange(1, 10)
    rep[:, 1] = -np.arange(1, 10)
    rep[:, 2] = [-4, -3, -2, -1, 1, 2, 3, 4, 5]
    rep[:, 3] = [0, 0, 0, 1, 2, 3, 4, 5, 6]
    rep[:, 4] = [-2, -1, 0, 0, 0, 0, 0, 0, 0]
    obs = np.zeros(5)
    below = np.array([0, 9, 4, 0, 2])
    ties = np.array([0, 0, 0, 3, 7])
    pit = _ppc_pit_values(per_variable_tree(obs, rep), np.random.default_rng(11))
    assert list(pit.data_vars) == ["v"] and pit["v"].dims == ("p",)
    u = np.random.default_rng(11).uniform(size=5)
    np.testing.assert_allclose(pit["v"].values, (below + u * (ties + 1)) / 10)
    # Each value lies strictly inside the step of its rank, never at 0 or 1.
    lower, upper = below / 10, (below + ties + 1) / 10
    assert ((pit["v"].values > lower) & (pit["v"].values < upper)).all()
    # The order of the sample dimensions and of the replicates does not matter.
    tree = per_variable_tree(obs, rep[::-1])
    swapped = xr.DataTree.from_dict(
        {
            "posterior_predictive": tree["posterior_predictive"]
            .to_dataset()
            .transpose("p", "draw", "chain"),
            "observed_data": tree["observed_data"].to_dataset(),
        }
    )
    again = _ppc_pit_values(swapped, np.random.default_rng(11))
    np.testing.assert_allclose(again["v"].values, pit["v"].values)


def test_ppc_pit_values_are_uniform_for_any_number_of_replicates():
    # Exchangeable input and replicates, with very few replicates and with ties
    # (values rounded to one decimal): the mean and variance of a uniform variable,
    # within 5 standard errors (sd of the mean 0.289 / sqrt(n), of the variance
    # 0.0745 / sqrt(n)).
    rng = np.random.default_rng(12)
    n = 20000
    for n_rep in (1, 3, 20):
        values = np.round(rng.normal(size=(n_rep + 1, n)), 1)
        pit = _ppc_pit_values(per_variable_tree(values[0], values[1:]), rng)["v"].values
        assert pit.min() > 0.0 and pit.max() < 1.0
        assert abs(pit.mean() - 0.5) < 5 * 0.289 / np.sqrt(n)
        assert abs(pit.var() - 1 / 12) < 5 * 0.0745 / np.sqrt(n)
        # ...and of its folded form, which ArviZ's coverage=True uses.
        folded = 2 * np.abs(pit - 0.5)
        assert abs(folded.mean() - 0.5) < 5 * 0.289 / np.sqrt(n)


def test_plot_ppc_pit_hands_its_own_values_to_arviz(monkeypatch):
    import arviz as az

    ppc = synthetic_ppc(n_rep=120, names=("a", "b"), censored={1: [0, 1, 2, 3]}, missing={0: [5]})
    seen = {}
    original = az.plot_ecdf_pit

    def spy(tree, **kwargs):
        seen["tree"], seen["kwargs"] = tree, kwargs
        return original(tree, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("arviz.plot_ppc_pit computes its own, smoothed PIT values")

    monkeypatch.setattr(az, "plot_ecdf_pit", spy)
    monkeypatch.setattr(az, "plot_ppc_pit", forbidden)
    fig = plot_ppc(ppc, "pit", random_seed=7, method=" POT_C ")
    plt.close(fig)
    assert seen["kwargs"]["group"] == "ecdf_pit"
    assert seen["kwargs"]["method"] == "pot_c"  # normalised for ArviZ
    given = seen["tree"]["ecdf_pit"].to_dataset()
    tree, labels, _ = _ppc_per_variable(ppc, None)
    expected = _ppc_pit_values(tree, np.random.default_rng(7))
    assert list(given.data_vars) == list(labels)
    for key in labels:
        np.testing.assert_array_equal(given[key].values, expected[key].values)
        assert ((given[key].values > 0) & (given[key].values < 1)).all()
    assert given[next(iter(labels))].size == 39  # the missing entry is left out
    # The four censored entries of "b" are tied with the replicates censored again,
    # so their PIT values lie below the censored fraction of those replicates.
    key_b = list(labels)[1]
    tied = (ppc["posterior_predictive"]["obs"].values[0, :, :4, 1] == -0.5).sum(axis=0)
    assert (tied > 0).all()
    assert (given[key_b].values[:4] < (tied + 1) / 121).all()
    for method in ("prit_c", "PIET_C"):
        fig = plot_ppc(ppc, "pit", method=method)
        assert seen["kwargs"]["method"] == method.lower()
        plt.close(fig)
    with pytest.raises(ValueError, match="not supported"):  # ArviZ's own message
        plot_ppc(ppc, "pit", method="nonsense")


def test_plot_ppc_pit_seed_is_reproducible():
    ppc = synthetic_ppc(n_rep=120, censored={1: [0, 1, 2, 3, 4, 5]})

    def curves(**kwargs):
        fig = plot_ppc(ppc, "pit", **kwargs)
        out = [np.asarray(line.get_xydata()) for ax in panels(fig) for line in ax.lines]
        plt.close(fig)
        return out

    first, again, other, unseeded = (
        curves(random_seed=1),
        curves(random_seed=1),
        curves(random_seed=2),
        curves(),
    )
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a, b)
    assert any(not np.array_equal(a, b) for a, b in zip(first, other, strict=True))
    assert any(not np.array_equal(a, b) for a, b in zip(first, unseeded, strict=True))
    # A generator is drawn from, so two calls with one generator differ.
    rng = np.random.default_rng(1)
    from_generator, next_call = curves(random_seed=rng), curves(random_seed=rng)
    for a, b in zip(first, from_generator, strict=True):
        np.testing.assert_array_equal(a, b)
    assert any(not np.array_equal(a, b) for a, b in zip(first, next_call, strict=True))


def test_plot_ppc_method_seeds_the_simulation_and_the_pit(monkeypatch):
    import arviz as az

    bc = unfitted_gaussian(2, 50)
    seen = []
    original = az.plot_ecdf_pit

    def spy(tree, **kwargs):
        seen.append(tree["ecdf_pit"].to_dataset())
        return original(tree, **kwargs)

    monkeypatch.setattr(az, "plot_ecdf_pit", spy)
    for seed in (3, 3, 4):
        plt.close(bc.plot_ppc("pit", draws=120, random_seed=seed))
    assert seen[0].equals(seen[1]) and not seen[0].equals(seen[2])
    # The simulation is the one sample_posterior_predictive() gives with the seed,
    # and with a given simulation the seed still fixes the PIT values.
    ppc = bc.sample_posterior_predictive(draws=120, random_seed=3)
    tree, _, _ = _ppc_per_variable(ppc, None)
    rng = np.random.default_rng(3)
    bc.sample_posterior_predictive(draws=120, random_seed=rng)  # advance past the simulation
    assert seen[0].equals(_ppc_pit_values(tree, rng))
    for seed in (5, 5, 6):
        plt.close(bc.plot_ppc("pit", ppc=ppc, random_seed=seed))
    assert seen[3].equals(seen[4]) and not seen[3].equals(seen[5])
    assert seen[3].equals(_ppc_pit_values(tree, np.random.default_rng(5)))


def censored_pit_pvalue(rng, n, n_rep, fraction, *, rep_scale=1.0, method="pot_c"):
    """The p-value of ArviZ's test for one simulated variable with upper limits.

    Standard Normal input and replicates, a common upper limit at the quantile
    ``fraction``, and the rule of ``sample_posterior_predictive``: only the entries
    that are censored in the input are censored in a replicated data set. The PIT
    values are pybaycor's; the test is called as ``arviz.plot_ecdf_pit`` calls it.
    """
    import arviz as az  # noqa: F401  (registers the azstats accessor)
    from scipy import stats

    obs = rng.normal(size=n)
    rep = rep_scale * rng.normal(size=(n_rep, n))
    if fraction > 0:
        limit = stats.norm.ppf(fraction)
        censored = obs < limit
        obs = np.where(censored, limit, obs)
        rep = np.where(censored & (rep < limit), limit, rep)
    pit = _ppc_pit_values(per_variable_tree(obs, rep), rng)
    p_values, _, _ = pit.azstats.uniformity_test(dim=list(pit.dims), method=method)
    return float(p_values["v"])


@pytest.mark.parametrize("n_rep", [500, 20])
@pytest.mark.parametrize("fraction", [0.0, 0.05, 0.10, 0.40])
def test_pit_check_keeps_its_level_with_censored_entries(fraction, n_rep):
    """A correct model is rejected at about the nominal rate, whatever is censored.

    With ArviZ's own PIT values (arviz-stats 1.3) a correct model with 5% or 10% of a
    variable censored was rejected in about 90% and 100% of such trials, because the
    smoothing of the tails gives the censored entries nearly the same value; and the
    plain fraction ``(below + u * ties) / n_rep`` is rejected in a third or more of
    them, because it is exactly 0 or 1 for entries beyond all their replicates.

    The test is at level 0.01 and repeated 200 times. If the true rate is 0.01, the
    number of rejections is Binomial(200, 0.01), with mean 2, and exceeds 10 with
    probability 8e-6; even at a true rate of 0.02 it does so with probability 0.003.
    A broken PIT, rejecting a third of the time, gives about 67. The seed is fixed, so
    the outcome only changes with the versions of NumPy and ArviZ. No model is fitted
    and a case takes about a second, so the test runs in the fast suite too.
    """
    rng = np.random.default_rng([20261221, int(1000 * fraction), n_rep])
    rejections = sum(censored_pit_pvalue(rng, 300, n_rep, fraction) < 0.01 for _ in range(200))
    assert rejections <= 10


@pytest.mark.parametrize("fraction", [0.0, 0.10])
def test_pit_check_detects_a_wrong_model(fraction):
    # The level alone could be kept by a test without power. Replicates with 1.5
    # times the scatter of the input are rejected nearly always: at least 45 of 50.
    rng = np.random.default_rng([20261221, int(1000 * fraction)])
    rejections = sum(
        censored_pit_pvalue(rng, 300, 500, fraction, rep_scale=1.5) < 0.01 for _ in range(50)
    )
    assert rejections >= 45


def test_plot_ppc_validates_before_simulating(monkeypatch):
    bc = unfitted_gaussian()
    spy = SimulationSpy(monkeypatch)
    with pytest.raises(ValueError, match="Unknown kind"):
        bc.plot_ppc("violin")
    with pytest.raises(ValueError, match="num_samples must be a positive integer"):
        bc.plot_ppc(num_samples=0)
    with pytest.raises(ValueError, match="num_samples applies to the distribution kinds"):
        bc.plot_ppc("pit", num_samples=5)
    with pytest.raises(ValueError, match="is not supported with the installed ArviZ"):
        bc.plot_ppc("pit", method="ENVELOPE")
    with pytest.raises(ValueError, match="sample_dims= is not supported"):
        bc.plot_ppc(sample_dims=["draw"])
    assert not spy.calls


def test_plot_ppc_method_warns_from_the_callers_file():
    n = 30
    data = np.random.default_rng(5).normal(size=(n, 2))
    censoring = np.zeros((n, 2), dtype=int)
    censoring[:5, 1] = -1
    trace = posterior_tree([0.0, 0.0], np.eye(2))
    bc = unfitted(data, trace, censoring=censoring, names=["a", "b"])
    with pytest.warns(UserWarning, match=r"\['b'\] have censored entries") as record:
        fig = bc.plot_ppc(random_seed=1)
    plt.close(fig)
    (warning,) = ppc_warnings(record)
    assert warning.filename == THIS_FILE
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = bc.plot_ppc("pit", random_seed=1)
    assert not ppc_warnings(record)  # 500 replicated data sets by default
    plt.close(fig)
    ppc = bc.sample_posterior_predictive(draws=120, random_seed=1, recensor=False)
    with pytest.warns(UserWarning, match="recensor=False"):
        fig = bc.plot_ppc("pit", ppc=ppc)
    plt.close(fig)


def test_plot_ppc_on_a_nuts_fit(fitted_3d, tmp_path):
    out = tmp_path / "ppc.png"
    # The third variable has upper limits, so its distribution panel is flagged.
    with pytest.warns(UserWarning, match=r"\['c'\] have censored entries"):
        fig = fitted_3d.plot_ppc(random_seed=5, plotfile=str(out))
    assert panel_titles(fig) == ["a", "b", "c"]
    assert out.exists() and out.stat().st_size > 0
    assert len(artists(panels(fig)[0], GID_REPLICATE)) == 50
    plt.close(fig)
    fig = fitted_3d.plot_ppc("pit", random_seed=5)
    assert panel_titles(fig) == ["a", "b", "c"]
    plt.close(fig)


def test_plot_ppc_requires_fit():
    data, _ = make_gaussian_data_3d(10, seed=1)
    with pytest.raises(RuntimeError, match="run fit\\(\\)"):
        BayesianCorrelation(data).plot_ppc()
