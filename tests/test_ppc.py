"""Tests of ``BayesianCorrelation.sample_posterior_predictive`` (MAP fits only)."""

from __future__ import annotations

import copy

import numpy as np
import pytensor
import pytest
import xarray as xr

from conftest import make_gaussian_data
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
    bc = BayesianCorrelation(xy, sigma_lower=0.2, sigma_upper=0.4, robust=True, names=["a", "b"])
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
def fits(fit_observed, fit_latent, fit_augmented):
    return {"observed": fit_observed, "latent": fit_latent, "augmented": fit_augmented}


def with_repeated_draws(bc, n_chain=2, n_draw=3):
    """A copy of ``bc`` whose one-draw MAP posterior is repeated over chains and draws."""
    out = copy.copy(bc)
    post = bc.trace["posterior"].to_dataset()
    post = post.isel(chain=[0] * n_chain, draw=[0] * n_draw)
    post = post.assign_coords(chain=np.arange(n_chain), draw=np.arange(10, 10 + n_draw))
    out.trace = xr.DataTree.from_dict({"posterior": post})
    return out


@pytest.mark.parametrize("case", ["observed", "latent", "augmented"])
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
        np.testing.assert_array_equal(obs.values, bc.data.values)
        flags = ppc["censoring"]
        assert flags["predictive"].dims == PREDICTIVE_DIMS
        assert flags["predictive"].dtype == bool
        np.testing.assert_array_equal(flags["observed"].values, bc.data.is_censored)
        # The fit itself is left alone.
        assert "posterior_predictive" not in bc.trace.children

    def test_missing_and_censoring_pattern(self, fits, case):
        bc = fits[case]
        d = bc.data
        ppc = bc.sample_posterior_predictive(draws=40, random_seed=2)
        rep = ppc["posterior_predictive"]["obs"].values[0]
        censored = ppc["censoring"]["predictive"].values[0]
        missing = np.broadcast_to(d.is_missing, rep.shape)
        assert np.isnan(rep[missing]).all()
        assert np.isfinite(rep[~missing]).all()
        # Only entries with a known limit can be censored again...
        assert not censored[:, ~d.is_censored].any()
        # ...they then carry the stored value of the input...
        stored = np.broadcast_to(d.values, rep.shape)
        np.testing.assert_array_equal(rep[censored], stored[censored])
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
    np.testing.assert_allclose(pooled.mean(axis=0), mu, atol=0.1 * sd.max())
    np.testing.assert_allclose(pooled.std(axis=0), sd, rtol=0.05)
    assert np.corrcoef(pooled.T)[0, 1] == pytest.approx(rho, abs=0.03)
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


def test_invalid_draws(fit_observed):
    with pytest.raises(ValueError, match="draws must be a positive integer"):
        fit_observed.sample_posterior_predictive(draws=0)


def test_requires_fit(xy):
    with pytest.raises(RuntimeError, match="run fit\\(\\)"):
        BayesianCorrelation(xy).sample_posterior_predictive()
