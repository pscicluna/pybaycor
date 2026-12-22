"""Tests of ``BayesianCorrelation.sample_posterior_predictive``.

The fits are MAP fits. Where a test needs known or extreme parameters, the posterior is
written directly (``conftest.posterior_tree``) and nothing is fitted. The method is
exercised on NUTS fits in ``test_inference.py``.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np
import pytensor
import pytest
import xarray as xr

from conftest import make_gaussian_data, make_gaussian_data_3d, posterior_tree, unfitted
from pybaycor import BayesianCorrelation

N = 30
PREDICTIVE_DIMS = ("chain", "draw", "point", "feature")


@pytest.fixture(scope="module", autouse=True)
def fast_compile():
    """No MCMC here: skip the C compilation of the few MAP fits."""
    with pytensor.config.change_flags(mode="FAST_COMPILE"):
        yield


@pytest.fixture(scope="module")
def xy():
    return make_gaussian_data(N, 0.6, seed=21, mean=(1.0, -2.0), scales=(1.0, 3.0))


@pytest.fixture(scope="module")
def fit_observed(xy):
    bc = BayesianCorrelation(xy, names=["a", "b"])
    bc.fit(method="map", progressbar=False)
    return bc


@pytest.fixture(scope="module")
def fit_latent(xy):
    """Every entry uncertain, with uncertain limits of both kinds and missing values."""
    data = xy.copy()
    censoring = np.zeros(data.shape, dtype=int)
    censoring[:3, 0] = -1  # upper limits with a measurement uncertainty
    censoring[3:6, 1] = 1  # lower limits with a measurement uncertainty
    data[[10, 11], 0] = np.nan  # missing
    data[12, 1] = np.nan
    bc = BayesianCorrelation(
        data,
        sigma_lower=0.2,
        sigma_upper=0.4,
        censoring=censoring,
        robust=True,
        names=["a", "b"],
    )
    bc.fit(method="map", progressbar=False)
    return bc


@pytest.fixture(scope="module")
def fit_augmented(xy):
    """Exact and uncertain entries, limits on both kinds, an interval and missing values."""
    data = xy.copy()
    sigma = np.zeros(data.shape)
    sigma[:, 0] = np.linspace(0.1, 0.3, N)  # first variable uncertain, second exact
    censoring = np.zeros(data.shape, dtype=int)
    censoring[:3, 0] = -1  # upper limits with a measurement uncertainty
    censoring[3:6, 1] = 1  # exact lower limits
    lower = np.full(data.shape, np.nan)
    upper = np.full(data.shape, np.nan)
    lower[6, 1], upper[6, 1] = data[6, 1] - 1.0, data[6, 1] + 1.0  # exact interval
    data[[10, 11], 0] = np.nan  # missing
    bc = BayesianCorrelation(
        data,
        sigma=sigma,
        censoring=censoring,
        lower=lower,
        upper=upper,
        error_scale=True,
        names=["a", "b"],
    )
    bc.fit(method="map", progressbar=False)
    return bc


@pytest.fixture(scope="module")
def fit_marginal(xy):
    """Exact data with missing values, all of which are integrated out of the model."""
    data = xy.copy()
    data[[10, 11], 0] = np.nan
    data[12, 1] = np.nan
    data[13] = np.nan  # a point without any observation
    with pytest.warns(UserWarning, match="every variable missing"):
        bc = BayesianCorrelation(data, robust=True, names=["a", "b"])
    bc.fit(method="map", progressbar=False)
    return bc


@pytest.fixture(scope="module")
def fits(fit_observed, fit_latent, fit_augmented, fit_marginal):
    return {
        "observed": fit_observed,
        "latent": fit_latent,
        "augmented": fit_augmented,
        "marginal": fit_marginal,
    }


def test_fits_cover_the_integrated_out_formulation(fits):
    # Missing entries of otherwise exact rows are integrated out of the model: all of
    # them in the "marginal" fit, those of the exact rows in the "augmented" one (the
    # mixed case), none where every row is uncertain.
    expected = {"observed": 0, "latent": 0, "augmented": 2, "marginal": 5}
    for case, bc in fits.items():
        assert bc.info.n_marginalised == expected[case], case
        has_mask = "constant_data" in bc.trace.children
        assert has_mask is (expected[case] > 0), case
        if has_mask:
            # The posterior holds a value for each of them (the simulation does not
            # use them: it draws new points from the population).
            vals = bc.trace["posterior"]["vals"]
            assert vals.attrs["integrated_out_values"] == "conditional_mean"
            assert np.isfinite(vals.to_numpy()).all()


def test_unfilled_trace_is_simulated_from(xy):
    # The simulation draws new points from the population and never reads "vals", so a
    # trace whose integrated-out values were not drawn (impute=False) gives the same
    # replicated data as the filled one.
    data = xy.copy()
    data[[10, 11], 0] = np.nan
    data[12, 1] = np.nan
    filled = BayesianCorrelation(data, names=["a", "b"])
    filled.fit(method="map", progressbar=False)
    unfilled = BayesianCorrelation(data, names=["a", "b"])
    unfilled.fit(method="map", progressbar=False, impute=False)
    vals = unfilled.trace["posterior"]["vals"]
    assert vals.attrs["integrated_out_values"] == "not_imputed"
    assert np.isnan(vals.to_numpy()[..., np.isnan(data)]).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ppc = unfilled.sample_posterior_predictive(draws=20, random_seed=8)
    rep = ppc["posterior_predictive"]["obs"].values[0]
    missing = np.broadcast_to(np.isnan(data), rep.shape)
    assert np.isnan(rep[missing]).all()
    assert np.isfinite(rep[~missing]).all()
    reference = filled.sample_posterior_predictive(draws=20, random_seed=8)
    np.testing.assert_allclose(
        rep, reference["posterior_predictive"]["obs"].values[0], rtol=1e-10, atol=1e-12
    )


def with_repeated_draws(bc, n_chain=2, n_draw=3):
    """A copy of ``bc`` whose one-draw MAP posterior is repeated over chains and draws."""
    out = copy.copy(bc)
    post = bc.trace["posterior"].to_dataset()
    post = post.isel(chain=[0] * n_chain, draw=[0] * n_draw)
    post = post.assign_coords(chain=np.arange(n_chain), draw=np.arange(10, 10 + n_draw))
    out.trace = xr.DataTree.from_dict({"posterior": post})
    return out


@pytest.mark.parametrize("case", ["observed", "latent", "augmented", "marginal"])
class TestEveryModelCase:
    def test_structure(self, fits, case):
        bc = fits[case]
        assert bc.info.case == case
        ppc = bc.sample_posterior_predictive(draws=25, random_seed=1)
        assert isinstance(ppc, xr.DataTree)
        assert {"posterior_predictive", "observed_data", "censoring"} <= set(ppc.children)
        rep = ppc["posterior_predictive"]["obs"]
        assert rep.dims == PREDICTIVE_DIMS
        assert rep.shape == (1, 25, N, 2)
        assert list(rep["feature"].values) == ["a", "b"]
        np.testing.assert_array_equal(rep["point"].values, np.arange(N))
        obs = ppc["observed_data"]["obs"]
        assert obs.dims == ("point", "feature")
        # In these fits every one-sided limit is the stored value of its entry. (The
        # one interval is centred on its stored value, so it cannot tell the midpoint
        # from the stored value: test_an_interval_is_recorded_by_its_midpoint and
        # test_explicit_limits_that_differ_from_the_values do that.)
        iv = bc.data.is_interval
        np.testing.assert_array_equal(obs.values[~iv], bc.data.values[~iv])
        flags = ppc["censoring"]
        assert flags["predictive"].dims == PREDICTIVE_DIMS
        assert flags["predictive"].dtype == bool
        np.testing.assert_array_equal(flags["observed"].values, bc.data.is_censored)
        # The kind of censoring: the codes of CorrelationData.censoring, 0 elsewhere.
        assert flags["predictive_kind"].dims == PREDICTIVE_DIMS
        assert flags["observed_kind"].dims == ("point", "feature")
        assert flags["predictive_kind"].dtype == np.int8
        assert flags["observed_kind"].dtype == np.int8
        np.testing.assert_array_equal(flags["observed_kind"].values, bc.data.censoring)
        kind = flags["predictive_kind"].values
        np.testing.assert_array_equal(kind != 0, flags["predictive"].values)
        expected = np.broadcast_to(bc.data.censoring, kind.shape)
        np.testing.assert_array_equal(kind[kind != 0], expected[kind != 0])
        # Which posterior draw each replicated data set came from. A MAP fit has one
        # draw, so only the form is checked here; the values are checked in
        # test_draws_record_the_posterior_draw_they_used and
        # test_default_maps_chains_and_draws.
        pp = ppc["posterior_predictive"]
        for name in ("posterior_chain", "posterior_draw"):
            assert pp[name].dims == ("chain", "draw")
            assert pp[name].dtype.kind == "i"

    def test_fit_is_left_unchanged(self, fits, case):
        bc = fits[case]
        d = bc.data
        trace_before = bc.trace.copy(deep=True)
        keys = ("values", "sigma_lower", "sigma_upper", "lower", "upper", "censoring")
        data_before = {key: getattr(d, key).copy() for key in keys}
        ppc = bc.sample_posterior_predictive(draws=5, random_seed=1)
        assert set(bc.trace.children) == set(trace_before.children)
        for group in trace_before.children:
            xr.testing.assert_identical(
                bc.trace[group].to_dataset(), trace_before[group].to_dataset()
            )
        for key, before in data_before.items():
            np.testing.assert_array_equal(getattr(d, key), before)
        # The result does not share memory with the data either.
        ppc["observed_data"]["obs"].values[:] = 0.0
        ppc["censoring"]["observed"].values[:] = True
        np.testing.assert_array_equal(d.values, data_before["values"])
        np.testing.assert_array_equal(d.censoring, data_before["censoring"])

    def test_missing_and_censoring_pattern(self, fits, case):
        bc = fits[case]
        d = bc.data
        censors = case in ("latent", "augmented")
        if case != "observed":  # an "observed" model has neither, by definition
            assert d.n_missing > 0 and (d.n_censored > 0) is censors
        ppc = bc.sample_posterior_predictive(draws=40, random_seed=2)
        rep = ppc["posterior_predictive"]["obs"].values[0]
        censored = ppc["censoring"]["predictive"].values[0]
        missing = np.broadcast_to(d.is_missing, rep.shape)
        assert np.isnan(rep[missing]).all()
        assert np.isfinite(rep[~missing]).all()
        # Only entries with a known limit can be censored again...
        assert not censored[:, ~d.is_censored].any()
        if censors:
            # ...and with 40 replicates some are, and some are detections.
            assert censored.any() and not censored[:, d.is_censored].all()
        # ...they are then recorded as the input records its own censored entries...
        recorded = np.broadcast_to(ppc["observed_data"]["obs"].values, rep.shape)
        np.testing.assert_array_equal(rep[censored], recorded[censored])
        one_sided = np.broadcast_to(d.is_upper_limit | d.is_lower_limit, rep.shape) & censored
        limit = np.broadcast_to(np.where(d.is_upper_limit, d.upper, d.lower), rep.shape)
        np.testing.assert_array_equal(rep[one_sided], limit[one_sided])
        # ...and are measurements outside the censoring interval otherwise.
        detected = np.broadcast_to(d.is_censored, rep.shape) & ~censored
        lower = np.broadcast_to(d.lower, rep.shape)
        upper = np.broadcast_to(d.upper, rep.shape)
        assert ((rep[detected] <= lower[detected]) | (rep[detected] >= upper[detected])).all()

    def test_default_follows_the_posterior_draws(self, fits, case):
        bc = fits[case]
        rep = bc.sample_posterior_predictive(random_seed=3)["posterior_predictive"]["obs"]
        assert rep.shape == (1, 1, N, 2)  # a MAP fit has one draw
        many = with_repeated_draws(bc)
        ppc = many.sample_posterior_predictive(random_seed=3)
        rep = ppc["posterior_predictive"]["obs"]
        assert rep.shape == (2, 3, N, 2)
        np.testing.assert_array_equal(rep["chain"].values, [0, 1])
        np.testing.assert_array_equal(rep["draw"].values, [10, 11, 12])
        assert ppc["censoring"]["predictive"].shape == (2, 3, N, 2)
        # Every draw gets its own replicated data set, also for identical parameters.
        first = rep.values[0, 0]
        second = rep.values[1, 2]
        both = np.isfinite(first) & ~bc.data.is_censored
        assert not np.array_equal(first[both], second[both])

    def test_each_replicate_uses_its_own_posterior_draw(self, fits, case):
        bc = fits[case]
        n_chain, n_draw = 2, 3
        many = with_repeated_draws(bc, n_chain, n_draw)
        # Tag every posterior draw through its mean: draw (c, d) is shifted by
        # 1000 * (c * n_draw + d), far more than the scatter of the data.
        post = many.trace["posterior"].to_dataset()
        tags = np.arange(n_chain * n_draw).reshape(n_chain, n_draw)
        mu = post["mu"] + xr.DataArray(1000.0 * tags, dims=("chain", "draw"))
        many.trace = xr.DataTree.from_dict({"posterior": post.assign(mu=mu)})
        ppc = many.sample_posterior_predictive(random_seed=3, recensor=False)
        rep = ppc["posterior_predictive"]["obs"].values
        assert rep.shape == (n_chain, n_draw, N, 2)
        means = np.nanmedian(rep, axis=(2, 3))
        np.testing.assert_array_equal(np.round(means / 1000.0).astype(int), tags)

    def test_seed_is_reproducible(self, fits, case):
        bc = fits[case]
        a = bc.sample_posterior_predictive(draws=5, random_seed=4)
        b = bc.sample_posterior_predictive(draws=5, random_seed=4)
        c = bc.sample_posterior_predictive(draws=5, random_seed=5)
        xr.testing.assert_identical(
            a["posterior_predictive"].to_dataset(), b["posterior_predictive"].to_dataset()
        )
        xr.testing.assert_identical(a["censoring"].to_dataset(), b["censoring"].to_dataset())
        assert not a["posterior_predictive"]["obs"].equals(c["posterior_predictive"]["obs"])
        rng = np.random.default_rng(4)
        from_generator = bc.sample_posterior_predictive(draws=5, random_seed=rng)
        xr.testing.assert_identical(
            a["posterior_predictive"].to_dataset(),
            from_generator["posterior_predictive"].to_dataset(),
        )

    def test_without_recensoring(self, fits, case):
        bc = fits[case]
        ppc = bc.sample_posterior_predictive(draws=10, random_seed=6, recensor=False)
        rep = ppc["posterior_predictive"]["obs"].values[0]
        assert not ppc["censoring"]["predictive"].values.any()
        missing = np.broadcast_to(bc.data.is_missing, rep.shape)
        assert np.isnan(rep[missing]).all()
        assert np.isfinite(rep[~missing]).all()
        # The same seed gives the same underlying measurements with and without.
        again = bc.sample_posterior_predictive(draws=10, random_seed=6)
        kept = ~again["censoring"]["predictive"].values[0] & ~missing
        np.testing.assert_array_equal(
            rep[kept], again["posterior_predictive"]["obs"].values[0][kept]
        )


def test_replicates_resemble_exact_data(fit_observed, xy):
    """For exact data the replicated data sets are draws from the fitted population."""
    ppc = fit_observed.sample_posterior_predictive(draws=400, random_seed=7)
    rep = ppc["posterior_predictive"]["obs"].values[0]
    post = fit_observed.trace["posterior"]
    mu = post["mu"].values[0, 0]
    sd = post["chol_stds"].values[0, 0]
    rho = post["chol_corr"].values[0, 0, 0, 1]
    pooled = rep.reshape(-1, 2)
    n_values = pooled.shape[0]
    assert n_values == 400 * N
    # Five standard errors each, per variable: sd / sqrt(n) for a mean, a relative
    # 1 / sqrt(2 n) for a standard deviation and (1 - rho^2) / sqrt(n) for a
    # correlation coefficient. With n = 12000 these are 0.046 sd, 3.2% and about 0.03.
    np.testing.assert_allclose((pooled.mean(axis=0) - mu) / sd, 0.0, atol=5 / np.sqrt(n_values))
    np.testing.assert_allclose(pooled.std(axis=0) / sd, 1.0, atol=5 / np.sqrt(2 * n_values))
    assert np.corrcoef(pooled.T)[0, 1] == pytest.approx(
        rho, abs=5 * (1 - rho**2) / np.sqrt(n_values)
    )
    # The data themselves are a plausible replicate: their mean is inside the spread of
    # the replicated means.
    rep_means = rep.mean(axis=1)
    lo, hi = np.quantile(rep_means, [0.001, 0.999], axis=0)
    assert ((xy.mean(axis=0) > lo) & (xy.mean(axis=0) < hi)).all()


def test_censored_fraction_matches_the_limit(fit_augmented):
    """An exact entry with a lower limit is censored when its new true value exceeds it."""
    from scipy import stats as sps

    bc = fit_augmented
    post = bc.trace["posterior"]
    mu = post["mu"].values[0, 0, 1]
    sd = post["chol_stds"].values[0, 0, 1]
    ppc = bc.sample_posterior_predictive(draws=2000, random_seed=8)
    censored = ppc["censoring"]["predictive"].values[0]
    limit = bc.data.lower[3, 1]
    expected = sps.norm.sf(limit, loc=mu, scale=sd)
    assert censored[:, 3, 1].mean() == pytest.approx(expected, abs=0.04)


def test_draws_with_replacement_only_when_needed(fit_observed):
    many = with_repeated_draws(fit_observed, n_chain=2, n_draw=4)
    # Tag each posterior draw through its mean so that the choice can be recovered.
    post = many.trace["posterior"].to_dataset()
    offsets = 1000.0 * np.arange(8).reshape(2, 4)
    mu = post["mu"] + xr.DataArray(offsets, dims=("chain", "draw"))
    many.trace = xr.DataTree.from_dict({"posterior": post.assign(mu=mu)})
    rep = many.sample_posterior_predictive(draws=8, random_seed=9)["posterior_predictive"]["obs"]
    assert rep.shape == (1, 8, N, 2)
    used = np.round(rep.values[0].mean(axis=(1, 2)) / 1000.0).astype(int)
    assert sorted(used) == list(range(8))  # each posterior draw exactly once
    rep = many.sample_posterior_predictive(draws=20, random_seed=9)["posterior_predictive"]["obs"]
    assert rep.shape == (1, 20, N, 2)


@pytest.mark.parametrize("draws", [5, 8, 20])
def test_draws_record_the_posterior_draw_they_used(fit_observed, draws):
    """``posterior_chain`` and ``posterior_draw`` pair a replicate with its parameters."""
    n_chain, n_draw = 2, 4
    many = with_repeated_draws(fit_observed, n_chain=n_chain, n_draw=n_draw)
    post = many.trace["posterior"].to_dataset()
    tags = np.arange(n_chain * n_draw).reshape(n_chain, n_draw)
    mu = post["mu"] + xr.DataArray(1000.0 * tags, dims=("chain", "draw"))
    many.trace = xr.DataTree.from_dict({"posterior": post.assign(mu=mu)})
    pp = many.sample_posterior_predictive(draws=draws, random_seed=9)["posterior_predictive"]
    chain, draw = pp["posterior_chain"].values, pp["posterior_draw"].values
    assert chain.shape == draw.shape == (1, draws)
    assert ((chain >= 0) & (chain < n_chain)).all() and ((draw >= 0) & (draw < n_draw)).all()
    used = np.round(pp["obs"].values[0].mean(axis=(1, 2)) / 1000.0).astype(int)
    np.testing.assert_array_equal(tags[chain[0], draw[0]], used)
    # The labels of the replicates, by contrast, say nothing about the posterior...
    np.testing.assert_array_equal(pp["draw"].values, np.arange(draws))
    # ...and the recorded positions select the parameters behind each replicate, as
    # the docstring shows, aligned with the replicates.
    mu_used = (
        many.trace["posterior"]["mu"]
        .isel(chain=pp["posterior_chain"].variable, draw=pp["posterior_draw"].variable)
        .drop_vars(["chain", "draw"], errors="ignore")
    )
    assert mu_used.dims == ("chain", "draw", "feature")
    # Without the labels of the trace, which the selection carries along as
    # two-dimensional coordinates, the result can be indexed and combined as usual.
    assert "chain" not in mu_used.coords and "draw" not in mu_used.coords
    assert mu_used.isel(draw=0).shape == (1, 2)
    residual = pp["obs"] - mu_used
    assert residual.shape == pp["obs"].shape
    assert float(np.abs(residual).max()) < 100.0  # the tags of 1000 per draw are gone


@pytest.mark.parametrize(
    "draws",
    [
        0,
        -3,
        1.9,
        2.0,
        True,
        "5",
        np.float64(2.0),
        np.bool_(True),
        np.array(2.0),
        np.array(True),
        np.array(0),
        [3],
    ],
)
def test_invalid_draws(fit_observed, draws):
    with pytest.raises(ValueError, match="draws must be a positive integer"):
        fit_observed.sample_posterior_predictive(draws=draws)


@pytest.mark.parametrize("draws", [3, np.int64(3), np.uint8(3), np.array(3)])
def test_integer_like_draws(fit_observed, draws):
    # Anything operator.index accepts, including a zero-dimensional integer array.
    ppc = fit_observed.sample_posterior_predictive(draws=draws, random_seed=1)
    assert ppc["posterior_predictive"]["obs"].shape == (1, 3, N, 2)
    assert ppc["posterior_predictive"]["draw"].dtype.kind == "i"


# ------------------------------------------------------- posteriors written directly
def test_nu_reaches_the_simulation():
    """The replicates of a robust fit have the tails of the posterior ``nu``."""
    data = np.random.default_rng(31).normal(size=(200, 2))
    cov = np.eye(2)
    far = {}
    for nu in (1.2, 1e6):
        bc = unfitted(data, posterior_tree([0.0, 0.0], cov, nu=nu), robust=True)
        ppc = bc.sample_posterior_predictive(draws=50, random_seed=32)
        rep = ppc["posterior_predictive"]["obs"].values
        far[nu] = float(np.mean(np.abs(rep) > 10.0))
    # P(|t| > 10) is about 0.05 for nu = 1.2 and zero in practice for a Normal.
    assert far[1.2] > 0.02
    assert far[1e6] == 0.0


def test_error_scale_reaches_the_simulation():
    """The measurement noise of the replicates is multiplied by the posterior factors."""
    n = 200
    data = np.random.default_rng(33).normal(size=(n, 2))
    sigma = np.zeros((n, 2))
    sigma[:, 0] = 0.5  # second variable exact
    trace = posterior_tree([0.0, 0.0], np.eye(2), error_scale=[20.0, 20.0])
    bc = unfitted(data, trace, sigma=sigma, error_scale=True)
    rep = bc.sample_posterior_predictive(draws=50, random_seed=34)
    rep = rep["posterior_predictive"]["obs"].values[0]
    # Variance 1 from the population plus (20 * 0.5)^2 from the noise.
    assert rep[..., 0].std() == pytest.approx(np.sqrt(101.0), rel=0.05)
    assert rep[..., 1].std() == pytest.approx(1.0, rel=0.05)
    # Without the factors in the posterior the quoted uncertainties are used.
    plain = unfitted(data, posterior_tree([0.0, 0.0], np.eye(2)), sigma=sigma)
    rep = plain.sample_posterior_predictive(draws=50, random_seed=34)
    assert rep["posterior_predictive"]["obs"].values[0][..., 0].std() == pytest.approx(
        np.sqrt(1.25), rel=0.05
    )


def test_default_maps_chains_and_draws():
    """Without ``draws``, replicate (chain, draw) comes from posterior draw (chain, draw)."""
    n_chain, n_draw = 3, 4
    data = np.random.default_rng(35).normal(size=(25, 2))
    trace = posterior_tree([0.0, 0.0], np.eye(2), n_chain=n_chain, n_draw=n_draw)
    post = trace["posterior"].to_dataset()
    tags = np.arange(n_chain * n_draw).reshape(n_chain, n_draw)
    # Distinguishable draws: every (chain, draw) has its own mean, per variable.
    shift = 1000.0 * tags[..., None] + np.array([0.0, 100.0])
    post = post.assign(mu=post["mu"] + xr.DataArray(shift, dims=("chain", "draw", "feature")))
    post = post.assign_coords(chain=[5, 6, 7], draw=[20, 21, 22, 23])
    bc = unfitted(data, xr.DataTree.from_dict({"posterior": post}))
    rep = bc.sample_posterior_predictive(random_seed=36)["posterior_predictive"]["obs"]
    assert rep.shape == (n_chain, n_draw, 25, 2)
    np.testing.assert_array_equal(rep["chain"].values, [5, 6, 7])
    np.testing.assert_array_equal(rep["draw"].values, [20, 21, 22, 23])
    np.testing.assert_allclose(rep.values.mean(axis=2), shift, atol=1.0)
    # The recorded positions number the posterior draws in order (positions, not the
    # coordinate labels 5..7 and 20..23).
    pp = bc.sample_posterior_predictive(random_seed=36)["posterior_predictive"]
    np.testing.assert_array_equal(pp["posterior_chain"].values, tags // n_draw)
    np.testing.assert_array_equal(pp["posterior_draw"].values, tags % n_draw)


@pytest.mark.parametrize("draws", [None, 6])
@pytest.mark.parametrize("reduce", ["chain", "draw", "both", "neither_dim"])
def test_posterior_without_a_sample_dimension(reduce, draws):
    """A trace reduced with ``isel`` keeps scalar coordinates; one may have no dims at all."""
    n_chain, n_draw = 2, 3
    data = np.random.default_rng(38).normal(size=(20, 2))
    trace = posterior_tree([0.0, 0.0], np.eye(2), n_chain=n_chain, n_draw=n_draw)
    post = trace["posterior"].to_dataset()
    tags = np.arange(n_chain * n_draw).reshape(n_chain, n_draw)
    post = post.assign(mu=post["mu"] + xr.DataArray(1000.0 * tags, dims=("chain", "draw")))
    if reduce == "chain":
        post, kept = post.isel(chain=1), tags[1][None, :]  # scalar coordinate "chain"
    elif reduce == "draw":
        post, kept = post.isel(draw=2), tags[:, 2][:, None]
    elif reduce == "both":
        post, kept = post.isel(chain=1, draw=2), tags[1, 2].reshape(1, 1)
    else:
        post = post.isel(chain=1, draw=2).drop_vars(["chain", "draw"])
        kept = tags[1, 2].reshape(1, 1)
    bc = unfitted(data, xr.DataTree.from_dict({"posterior": post}))
    pp = bc.sample_posterior_predictive(draws=draws, random_seed=39)["posterior_predictive"]
    chain, draw = pp["posterior_chain"].values, pp["posterior_draw"].values
    if draws is None:
        assert pp["obs"].shape[:2] == kept.shape
    else:
        assert pp["obs"].shape[:2] == (1, draws)
    # The positions index the reduced posterior, and name the draw that was used.
    used = np.round(pp["obs"].values.mean(axis=(2, 3)) / 1000.0).astype(int)
    np.testing.assert_array_equal(kept[chain, draw], used)


@pytest.mark.parametrize("standardize", [True, False])
def test_three_variables_in_data_units(standardize):
    """More than two variables, with and without standardisation, in the data's units."""
    z, _ = make_gaussian_data_3d(60, seed=37)
    data = z * np.array([1.0, 5.0, 0.2]) + np.array([3.0, -8.0, 0.5])
    bc = BayesianCorrelation(data, names=["a", "b", "c"], standardize=standardize)
    bc.fit(method="map", progressbar=False)
    ppc = bc.sample_posterior_predictive(draws=300, random_seed=38)
    rep = ppc["posterior_predictive"]["obs"]
    assert rep.shape == (1, 300, 60, 3)
    assert list(rep["feature"].values) == ["a", "b", "c"]
    post = bc.trace["posterior"]
    mu = post["mu"].values[0, 0]
    cov = post["cov"].values[0, 0]
    sd = np.sqrt(np.diag(cov))
    # The MAP estimate is in data units and close to the sample moments. The
    # variables have very different scales (0.2 to 5), so each is compared in units of
    # its own standard deviation: the mean within one standard error of the mean of
    # 60 points, which the prior on mu cannot move it by (it would shift the widest
    # variable by about 0.03 standard deviations if applied in data units).
    np.testing.assert_allclose(
        (mu - data.mean(axis=0)) / data.std(axis=0), 0.0, atol=1 / np.sqrt(60)
    )
    np.testing.assert_allclose(sd, data.std(axis=0), rtol=0.3)
    # ...and the replicates are draws from it: per variable, the mean within five
    # standard errors, sd / sqrt(n) with n = 18000 values, and the covariance matrix in
    # units of the standard deviations within five times sqrt(2 / n), the standard
    # error of a variance (the largest of its elements).
    pooled = rep.values.reshape(-1, 3)
    n_values = pooled.shape[0]
    assert n_values == 300 * 60
    np.testing.assert_allclose((pooled.mean(axis=0) - mu) / sd, 0.0, atol=5 / np.sqrt(n_values))
    np.testing.assert_allclose(
        np.cov(pooled.T) / np.outer(sd, sd), cov / np.outer(sd, sd), atol=5 * np.sqrt(2 / n_values)
    )


def test_explicit_limits_that_differ_from_the_values():
    """A re-censored entry records its limit, not the value stored with it."""
    n = 20
    data = np.zeros((n, 2))
    data[:, 1] = np.linspace(-1.0, 1.0, n)
    lower = np.full((n, 2), np.nan)
    upper = np.full((n, 2), np.nan)
    data[0, 0], upper[0, 0] = 5.0, 3.0  # upper limit 3 stored with the value 5
    data[1, 0], lower[1, 0] = -7.0, -3.0  # lower limit -3 stored with the value -7
    data[2, 0], lower[2, 0], upper[2, 0] = 1.0, -3.0, 3.5  # interval with a value
    data[3, 0], lower[3, 0], upper[3, 0] = np.nan, -3.0, 3.0  # interval without one
    data[4:, 0] = np.linspace(-1.0, 1.0, n - 4)
    trace = posterior_tree([0.0, 0.0], np.eye(2))
    bc = unfitted(data, trace, lower=lower, upper=upper)
    d = bc.data
    assert d.values[0, 0] == 5.0 and d.values[1, 0] == -7.0
    ppc = bc.sample_posterior_predictive(draws=200, random_seed=39)
    obs = ppc["observed_data"]["obs"].values
    # An interval is recorded by the midpoint of its bounds, not by the stored value
    # (1, and the upper bound 3 where no value was given).
    np.testing.assert_array_equal(obs[:4, 0], [3.0, -3.0, 0.25, 0.0])
    np.testing.assert_array_equal(ppc["censoring"]["observed_kind"].values[:5, 0], [-1, 1, 2, 2, 0])
    np.testing.assert_array_equal(obs[4:], d.values[4:])
    rep = ppc["posterior_predictive"]["obs"].values[0]
    censored = ppc["censoring"]["predictive"].values[0]
    kind = ppc["censoring"]["predictive_kind"].values[0]
    for row, (value, code) in enumerate([(3.0, -1), (-3.0, 1), (0.25, 2), (0.0, 2)]):
        flag = censored[:, row, 0]
        # With limits at 3 sd nearly every replicate of these entries is censored.
        assert flag.mean() > 0.9
        np.testing.assert_array_equal(rep[flag, row, 0], value)
        np.testing.assert_array_equal(kind[flag, row, 0], code)
        np.testing.assert_array_equal(kind[~flag, row, 0], 0)
    # The simulated measurements behind the limits are available without recensoring.
    free = bc.sample_posterior_predictive(draws=200, random_seed=39, recensor=False)
    assert np.abs(free["posterior_predictive"]["obs"].values[0][:, :4, 0]).max() < 10.0
    np.testing.assert_array_equal(free["observed_data"]["obs"].values, obs)


# ------------------------------------------------------------- detection limits
def censored_sample(n, limit, seed, *, sigma=0.3, factor=1.0):
    """Data from a known model with a common detection limit on the second variable.

    Returns the data set and the parameters it was drawn from. The second variable is
    measured with Normal noise of standard deviation ``factor * sigma``, quoted as
    ``sigma``, and reported as an upper limit at ``limit`` whenever the measurement
    falls below it.
    """
    rng = np.random.default_rng(seed)
    mu = np.array([1.0, 0.0])
    cov = np.array([[1.0, 0.6], [0.6, 1.0]])
    # Standard Normal deviates and an explicit Cholesky factor of cov, so that the data
    # do not depend on the factorisation rng.multivariate_normal gets from LAPACK.
    chol = np.array([[1.0, 0.0], [0.6, 0.8]])
    np.testing.assert_allclose(chol @ chol.T, cov)
    values = mu + rng.standard_normal((n, 2)) @ chol.T
    values[:, 1] += factor * sigma * rng.standard_normal(n)
    below = values[:, 1] < limit
    values[below, 1] = limit
    censoring = np.zeros((n, 2), dtype=int)
    censoring[below, 1] = -1
    uncertainty = np.zeros((n, 2))
    uncertainty[:, 1] = sigma
    return values, uncertainty, censoring, mu, cov


@pytest.mark.parametrize(("sigma", "factor"), [(1.0, None), (0.5, 2.0)])
def test_detection_limit_reproduces_the_censoring_of_a_correct_model(sigma, factor):
    """With the detection limit, replicates of a correct model are censored like the input.

    The measurement noise has the standard deviation of the population (1), either
    quoted as such or quoted as 0.5 with an inferred error-scale factor of 2, so the
    three candidates for what is compared with the limit differ clearly. The limit is
    where 30% of the *measurements* fall below it; 22.9% of the noise-free true values
    do, and 25.4% of measurements simulated with the quoted 0.5.
    """
    from scipy import stats as sps

    n, n_rep, p = 400, 400, 0.3
    noise = sigma * (factor or 1.0)
    assert noise == 1.0
    limit = float(sps.norm.ppf(p, scale=np.sqrt(1.0 + noise**2)))
    values, uncertainty, censoring, mu, cov = censored_sample(
        n, limit, seed=41, sigma=sigma, factor=factor or 1.0
    )
    if factor is None:
        trace, kwargs = posterior_tree(mu, cov), {}
    else:
        trace = posterior_tree(mu, cov, error_scale=[1.0, factor])
        kwargs = {"error_scale": True}
    bc = unfitted(
        values,
        trace,
        sigma=uncertainty,
        censoring=censoring,
        detection_limit=[np.nan, limit],
        names=["a", "b"],
        **kwargs,
    )
    assert bc.data.thresholds_known.all()

    ppc = bc.sample_posterior_predictive(draws=n_rep, random_seed=42)
    rep = ppc["posterior_predictive"]["obs"].values[0]
    flags = ppc["censoring"]["predictive"].values[0]
    np.testing.assert_array_equal(ppc["censoring"]["thresholds_known"].values, [True, True])
    np.testing.assert_array_equal(ppc["censoring"]["detection_limit"].values[:, 1], limit)
    assert not flags[..., 0].any()  # no threshold on the first variable

    # The censored fraction of the replicates is the model's. The 160000 replicated
    # entries are independent, so the standard error of their fraction is
    # sqrt(p (1 - p) / 160000) = 0.0011, and the tolerance is five times that.
    se = np.sqrt(p * (1 - p) / (n_rep * n))
    assert flags[..., 1].mean() == pytest.approx(p, abs=5 * se)
    # The alternatives are far outside it: the limit compared with the true value
    # instead of the measurement, and the noise simulated without the factor.
    p_true_value = sps.norm.cdf(limit)
    assert p_true_value == pytest.approx(0.229, abs=0.001) and p - p_true_value > 50 * se
    if factor is not None:
        p_quoted_noise = sps.norm.cdf(limit, scale=np.sqrt(1.0 + sigma**2))
        assert p_quoted_noise == pytest.approx(0.254, abs=0.001) and p - p_quoted_noise > 30 * se
    # The input is one draw of 400 entries from the same model: four standard errors.
    observed_fraction = censoring[:, 1].astype(bool).mean()
    assert observed_fraction == pytest.approx(p, abs=4 * np.sqrt(p * (1 - p) / n))
    # Any entry can be censored, not only those censored in the input.
    assert flags[:, censoring[:, 1] == 0, 1].any()
    # Below the limit there is nothing but the limit itself, as in the input.
    assert (rep[..., 1] >= limit).all()
    np.testing.assert_array_equal(rep[..., 1][flags[..., 1]], limit)
    # Above it, the detected values of the input are distributed like the detected
    # values of the replicates: their mean within four standard errors of a mean of
    # that many values, and their standard deviation within four of its own.
    detected = values[censoring[:, 1] == 0, 1]
    replicated = rep[..., 1][~flags[..., 1]]
    assert detected.mean() == pytest.approx(
        replicated.mean(), abs=4 * replicated.std() / np.sqrt(detected.size)
    )
    assert detected.std() == pytest.approx(replicated.std(), rel=4 / np.sqrt(2 * detected.size))


def test_without_detection_limit_the_censored_fraction_is_too_small():
    """The contrast: without the threshold only the input's limits can be censored again."""
    from scipy import stats as sps

    n, sigma = 400, 0.3
    limit = float(sps.norm.ppf(0.4, scale=np.sqrt(1.0 + sigma**2)))
    values, uncertainty, censoring, mu, cov = censored_sample(n, limit, seed=41, sigma=sigma)
    bc = unfitted(values, posterior_tree(mu, cov), sigma=uncertainty, censoring=censoring)
    np.testing.assert_array_equal(bc.data.thresholds_known, [True, False])
    ppc = bc.sample_posterior_predictive(draws=200, random_seed=42)
    flags = ppc["censoring"]["predictive"].values[0]
    np.testing.assert_array_equal(ppc["censoring"]["thresholds_known"].values, [True, False])
    fractions = flags[..., 1].mean(axis=1)
    observed_fraction = censoring[:, 1].astype(bool).mean()
    # About 0.4 * 0.4: every replicate has fewer limits than the input.
    assert fractions.mean() == pytest.approx(0.4 * observed_fraction, abs=0.02)
    assert fractions.max() < observed_fraction
    assert not flags[:, censoring[:, 1] == 0, 1].any()
    # And values below the limit, which the input cannot have.
    rep = ppc["posterior_predictive"]["obs"].values[0]
    assert (rep[..., 1] < limit).mean() > 0.15


def test_limits_without_uncertainty_are_censored_on_the_true_value():
    """Issue #42: what the warning of ``CorrelationData`` is about, in numbers.

    The data are those of the test above with noise as large as the intrinsic scatter,
    but the limits are given without their uncertainty. Their replicates then have no
    noise, so an entry that is censored in the input is censored again with the
    probability that its true value lies below the limit (0.229), not its measurement
    (0.3).
    """
    from scipy import stats as sps

    n, n_rep, sigma = 400, 400, 1.0
    p = 0.3
    limit = float(sps.norm.ppf(p, scale=np.sqrt(1.0 + sigma**2)))
    values, uncertainty, censoring, mu, cov = censored_sample(n, limit, seed=41, sigma=sigma)
    is_limit = censoring[:, 1] == -1
    uncertainty[is_limit, 1] = 0.0
    with pytest.warns(UserWarning, match=r"Limits without a measurement uncertainty.*b \(\d+\)"):
        bc = unfitted(
            values,
            posterior_tree(mu, cov),
            sigma=uncertainty,
            censoring=censoring,
            detection_limit=[np.nan, limit],
            names=["a", "b"],
        )
    np.testing.assert_array_equal(bc.data.limits_without_uncertainty, [False, True])
    np.testing.assert_array_equal(bc.data.thresholds_known, [True, False])
    ppc = bc.sample_posterior_predictive(draws=n_rep, random_seed=42)
    flags = ppc["censoring"]
    np.testing.assert_array_equal(flags["limits_without_uncertainty"].values, [False, True])
    np.testing.assert_array_equal(flags["thresholds_known"].values, [True, False])
    censored = flags["predictive"].values[0][..., 1]
    p_true_value = sps.norm.cdf(limit)
    assert p_true_value == pytest.approx(0.229, abs=0.001)
    # Five standard errors of a fraction of n_rep * (number of entries) values.
    bare = censored[:, is_limit].mean()
    assert bare == pytest.approx(
        p_true_value, abs=5 * np.sqrt(p_true_value * (1 - p_true_value) / (n_rep * is_limit.sum()))
    )
    # The measured entries have their uncertainty and are censored at the right rate,
    # so the whole variable comes out between the two: too few censored entries.
    rest = censored[:, ~is_limit].mean()
    assert rest == pytest.approx(p, abs=5 * np.sqrt(p * (1 - p) / (n_rep * (~is_limit).sum())))
    assert censored.mean() < p - 10 * np.sqrt(p * (1 - p) / (n_rep * n))


def test_the_kind_of_a_recensored_entry_follows_the_threshold_it_hit():
    n = 200
    rng = np.random.default_rng(45)
    values = rng.normal(size=(n, 2))
    censoring = np.zeros((n, 2), dtype=int)
    below = values[:, 0] < -1.0
    above = values[:, 0] > 1.0
    values[below, 0], values[above, 0] = -1.0, 1.0
    censoring[below, 0], censoring[above, 0] = -1, 1
    assert below.sum() > 5 and above.sum() > 5
    bc = unfitted(
        values,
        posterior_tree([0.0, 0.0], np.eye(2)),
        censoring=censoring,
        detection_limit=[-1.0, np.nan],
        saturation_limit=[1.0, np.nan],
    )
    ppc = bc.sample_posterior_predictive(draws=100, random_seed=46)
    rep = ppc["posterior_predictive"]["obs"].values[0][..., 0]
    kind = ppc["censoring"]["predictive_kind"].values[0][..., 0]
    flags = ppc["censoring"]["predictive"].values[0][..., 0]
    np.testing.assert_array_equal(ppc["censoring"]["observed_kind"].values[:, 0], censoring[:, 0])
    np.testing.assert_array_equal(kind != 0, flags)
    np.testing.assert_array_equal(rep[kind == -1], -1.0)
    np.testing.assert_array_equal(rep[kind == 1], 1.0)
    assert (np.abs(rep[kind == 0]) <= 1.0).all()
    # The kind is that of the threshold the replicate hit, whatever the entry is in the
    # input: every kind of input entry comes back in every kind.
    for column in (below, above, ~below & ~above):
        assert {int(v) for v in np.unique(kind[:, column])} == {-1, 0, 1}
    # Counted by kind, the replicates match the input: P(z < -1) = P(z > 1) = 0.1587,
    # within five standard errors of a fraction of 100 * 200 values.
    se = np.sqrt(0.1587 * 0.8413 / kind.size)
    assert (kind == -1).mean() == pytest.approx(0.1587, abs=5 * se)
    assert (kind == 1).mean() == pytest.approx(0.1587, abs=5 * se)
    assert not ppc["censoring"]["predictive_kind"].values[0][..., 1].any()


def test_saturation_limit_and_recensor_false():
    n = 300
    rng = np.random.default_rng(43)
    values = rng.normal(size=(n, 2))
    above = values[:, 0] > 1.0
    values[above, 0] = 1.0
    censoring = np.zeros((n, 2), dtype=int)
    censoring[above, 0] = 1  # lower limits at the saturation limit
    bc = unfitted(
        values,
        posterior_tree([0.0, 0.0], np.eye(2)),
        censoring=censoring,
        saturation_limit=[1.0, np.nan],
    )
    ppc = bc.sample_posterior_predictive(draws=200, random_seed=44)
    rep = ppc["posterior_predictive"]["obs"].values[0]
    flags = ppc["censoring"]["predictive"].values[0]
    assert flags[..., 0].mean() == pytest.approx(0.1587, abs=0.01)  # P(z > 1)
    assert (rep[..., 0] <= 1.0).all()
    np.testing.assert_array_equal(rep[..., 0][flags[..., 0]], 1.0)
    assert not flags[..., 1].any()
    np.testing.assert_array_equal(ppc["censoring"]["saturation_limit"].values[:, 0], 1.0)
    free = bc.sample_posterior_predictive(draws=200, random_seed=44, recensor=False)
    assert not free["censoring"]["predictive"].values.any()
    assert (free["posterior_predictive"]["obs"].values[0][..., 0] > 1.0).mean() > 0.1


def test_requires_fit(xy):
    with pytest.raises(RuntimeError, match="run fit\\(\\)"):
        BayesianCorrelation(xy).sample_posterior_predictive()
