"""Integration tests: parameter recovery with the sampling back-ends.

Everything that samples with NUTS/SMC/VI is marked ``slow`` except one cheap smoke fit.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import xarray as xr

from conftest import (
    SMOKE_FIT_KWARGS,
    add_heteroscedastic_noise,
    add_twopiece_noise,
    censor_column,
    make_gaussian_data,
    make_gaussian_data_3d,
)
from pybaycor import BayesFactorWarning, BayesianCorrelation

slow = pytest.mark.slow

NUTS = {"nuts_sampler": "pymc", "progressbar": False, "compute_convergence_checks": False}


def fit_nuts(bc, seed, draws=400, tune=400, chains=2, **kwargs):
    bc.fit(draws=draws, tune=tune, chains=chains, random_seed=seed, **NUTS, **kwargs)
    return bc


def corr_stats(bc):
    df = bc.correlation_summary(ci_prob=0.94, ci_kind="hdi")
    row = df.iloc[0]
    return float(row["mean"]), float(row["sd"]), float(row["hdi_3%"]), float(row["hdi_97%"])


# ------------------------------------------------------------------- smoke fit
@pytest.fixture(scope="module")
def smoke_fit():
    data = make_gaussian_data(40, 0.6, seed=5)
    bc = BayesianCorrelation(data, names=["a", "b"])
    bc.fit(random_seed=0, **SMOKE_FIT_KWARGS)
    return bc


def test_smoke_nuts_fit(smoke_fit):
    idata = smoke_fit.trace
    assert isinstance(idata, xr.DataTree)
    assert {"posterior", "sample_stats"} <= set(idata.children)
    corr = idata["posterior"]["chol_corr"]
    assert corr.shape == (1, 100, 2, 2)
    assert smoke_fit.fit_kwargs["draws"] == 100
    mean, sd, lo, hi = corr_stats(smoke_fit)
    assert abs(mean - 0.6) < 0.3
    assert 0 < sd < 0.3
    assert lo < mean < hi
    assert smoke_fit.correlation().shape == (100,)
    # 100 draws do not reach zero: no estimate, and a lower bound that is a weak one.
    bf = smoke_fit.bayes_factor(details=True)
    assert np.isnan(bf.bf10) and 0.1 < bf.bf10_lower < 100
    with pytest.warns(BayesFactorWarning, match="lower bound"):
        assert smoke_fit.bayes_factor() == bf.bf10_lower
    assert smoke_fit.bayes_factor(method="kde") > 1
    summary = smoke_fit.summarise(printout=False)
    assert "chol_corr[a, b]" in summary.index
    assert np.isfinite(summary["mean"]).all()
    mean_vals, sd_vals = smoke_fit.inferred_values()
    np.testing.assert_array_equal(mean_vals, smoke_fit.data.values)
    np.testing.assert_array_equal(sd_vals, 0.0)


def test_posterior_predictive_from_nuts_fit(smoke_fit):
    """Replicate (chain, draw) is a draw from the population of posterior draw (chain, draw)."""
    post = smoke_fit.trace["posterior"]
    ppc = smoke_fit.sample_posterior_predictive(random_seed=1)
    rep = ppc["posterior_predictive"]["obs"]
    assert rep.shape == (1, 100, 40, 2)  # one replicated data set per posterior draw
    np.testing.assert_array_equal(rep["chain"].values, post["chain"].values)
    np.testing.assert_array_equal(rep["draw"].values, post["draw"].values)
    assert np.isfinite(rep.values).all()
    assert not ppc["censoring"]["predictive"].values.any()
    # Whitening every replicate with the mean and covariance of its own posterior draw
    # gives standard Normal deviates, however short or poorly mixed the chain is.
    mu = post["mu"].values[0]
    chol = np.linalg.cholesky(post["cov"].values[0])
    z = np.linalg.solve(chol[:, None], (rep.values[0] - mu[:, None])[..., None])[..., 0]
    z = z.reshape(-1, 2)
    np.testing.assert_allclose(z.mean(axis=0), 0.0, atol=0.08)
    np.testing.assert_allclose(z.std(axis=0), 1.0, rtol=0.05)
    assert abs(np.corrcoef(z.T)[0, 1]) < 0.08


# --------------------------------------------------------------- (a) exact 2-D
@pytest.fixture(scope="module")
def exact_fit():
    data = make_gaussian_data(60, 0.7, seed=1, mean=(5.0, -1.0), scales=(2.0, 0.5))
    return fit_nuts(BayesianCorrelation(data, names=["a", "b"]), seed=1)


@slow
def test_exact_recovery(exact_fit):
    mean, sd, lo, hi = corr_stats(exact_fit)
    assert abs(mean - 0.7) < 0.15
    assert lo < 0.7 < hi
    assert 0.02 < sd < 0.15
    df = exact_fit.correlation_summary()
    assert df.loc["a~b", "prob_positive"] == 1.0
    # No draw is near zero: there is no estimate of the Bayes factor, only a lower
    # bound, limited by the number of draws.
    assert np.isnan(df.loc["a~b", "bf10"])
    assert 2 < df.loc["a~b", "bf10_lower"] < 300
    # mu and chol_stds come back in data units.
    post = exact_fit.trace["posterior"]
    mu = post["mu"].mean(("chain", "draw")).values
    stds = post["chol_stds"].mean(("chain", "draw")).values
    x = exact_fit.data.values
    np.testing.assert_allclose(mu, x.mean(axis=0), atol=0.5)
    np.testing.assert_allclose(stds, x.std(axis=0), rtol=0.3)
    cov = post["cov"].mean(("chain", "draw")).values
    assert cov[0, 1] == pytest.approx(cov[1, 0])
    assert abs(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]) - 0.7) < 0.15


@slow
def test_three_dimensional_recovery():
    data, corr = make_gaussian_data_3d(60, seed=7)
    bc = fit_nuts(BayesianCorrelation(data, names=list("abc")), seed=7)
    df = bc.correlation_summary(ci_prob=0.94, ci_kind="hdi")
    assert list(df.index) == ["a~b", "a~c", "b~c"]
    for (i, j), (_, row) in zip([(0, 1), (0, 2), (1, 2)], df.iterrows(), strict=True):
        assert abs(row["mean"] - corr[i, j]) < 0.2
        assert row["hdi_3%"] - 0.05 < corr[i, j] < row["hdi_97%"] + 0.05
    post = bc.trace["posterior"]["chol_corr"].mean(("chain", "draw")).values
    np.testing.assert_allclose(post, post.T)
    np.testing.assert_allclose(np.diag(post), 1.0)


# ---------------------------------------------------------- (b) robust outliers
@slow
def test_robust_outliers():
    data = make_gaussian_data(60, 0.7, seed=2)
    data[:3] = [[3.5, -3.5], [4.0, -3.0], [-3.5, 3.5]]  # gross outliers against the trend
    gauss = fit_nuts(BayesianCorrelation(data), seed=2)
    robust = fit_nuts(BayesianCorrelation(data, robust=True), seed=2)
    g_mean = corr_stats(gauss)[0]
    r_mean = corr_stats(robust)[0]
    assert abs(r_mean - 0.7) < abs(g_mean - 0.7)
    assert abs(r_mean - 0.7) < 0.2
    nu = float(robust.trace["posterior"]["nu"].mean())
    assert nu < 30
    assert "nu" in robust.summarise(printout=False).index


# ---------------------------------------------------- (c) hierarchical (latent)
@slow
def test_hierarchical_heteroscedastic():
    rng = np.random.default_rng(1003)  # independent of the data seed
    truth = make_gaussian_data(60, 0.8, seed=3)
    noisy, sigma = add_heteroscedastic_noise(truth, rng, sigma_range=(0.6, 1.4))
    naive = np.corrcoef(noisy.T)[0, 1]
    assert naive < 0.65  # attenuated by the measurement noise
    bc = fit_nuts(BayesianCorrelation(noisy, sigma=sigma), seed=3)
    assert bc.info.case == "latent"
    mean, _, lo, hi = corr_stats(bc)
    assert abs(mean - 0.8) < abs(naive - 0.8)
    assert lo - 0.05 < 0.8 < hi + 0.05
    # The inferred true values are shrunk towards the trend: closer to the truth.
    est, est_sd = bc.inferred_values()
    assert est.shape == truth.shape
    assert (est_sd > 0).all()
    assert np.mean((est - truth) ** 2) < np.mean((noisy - truth) ** 2)
    assert len(bc.data_summary(printout=False)) == truth.size


# ----------------------------------------------- (d) partial uncertainty (aug.)
@slow
def test_partial_uncertainty_augmented():
    rng = np.random.default_rng(1004)
    truth = make_gaussian_data(60, 0.7, seed=4)
    data = truth.copy()
    sig = np.zeros(data.shape)
    sig[:, 0] = 0.5
    data[:, 0] += rng.normal(scale=0.5, size=60)
    bc = BayesianCorrelation(data, sigma=sig)
    assert bc.info.case == "augmented"
    fit_nuts(bc, seed=4)
    assert abs(corr_stats(bc)[0] - 0.7) < 0.2
    est, est_sd = bc.inferred_values()
    np.testing.assert_allclose(est[:, 1], data[:, 1], rtol=1e-10)  # exact column is fixed
    np.testing.assert_allclose(est_sd[:, 1], 0.0, atol=1e-10)
    assert (est_sd[:, 0] > 0).all()


# ------------------------------------------------------------- (e) censoring
@pytest.fixture(scope="module")
def censored_setup():
    truth = make_gaussian_data(80, 0.6, seed=6)
    values, cens = censor_column(truth, 1, 0.3, kind="upper")
    mask = cens[:, 1] == -1
    assert 0.2 < mask.mean() < 0.4
    return truth, values, cens, mask


@pytest.fixture(scope="module")
def dropped_fit(censored_setup):
    _, values, _, mask = censored_setup
    return fit_nuts(BayesianCorrelation(values[~mask]), seed=6)


@slow
def test_exact_censoring_augmented(censored_setup, dropped_fit):
    _, values, cens, mask = censored_setup
    bc = BayesianCorrelation(values, censoring=cens)
    assert bc.info.case == "augmented"
    assert "theta_upper_raw" in {rv.name for rv in bc.model.free_RVs}
    fit_nuts(bc, seed=6)
    mean, sd, _, _ = corr_stats(bc)
    assert abs(mean - 0.6) < 0.2
    est, est_sd = bc.inferred_values()
    limits = bc.data.upper[mask, 1]
    assert (est[mask, 1] < limits).all()
    assert (est_sd[mask, 1] > 0).all()
    np.testing.assert_allclose(est[~mask], values[~mask], rtol=1e-10)
    # Using the limits must not be (much) less informative than dropping them.
    assert sd <= 2 * corr_stats(dropped_fit)[1]
    # Replicated data from the two chains: one data set per posterior draw, in which
    # only the upper limits can be censored again. They share one limit, the 30%
    # quantile of the variable, so about 30% of their replicates fall below it.
    ppc = bc.sample_posterior_predictive(random_seed=6)
    rep = ppc["posterior_predictive"]["obs"]
    post = bc.trace["posterior"]
    assert rep.shape == (post.sizes["chain"], post.sizes["draw"], 80, 2)
    assert post.sizes["chain"] == 2
    np.testing.assert_array_equal(rep["draw"].values, post["draw"].values)
    assert np.isfinite(rep.values).all()
    censored = ppc["censoring"]["predictive"].values
    assert not censored[..., ~mask, :].any() and not censored[..., 0].any()
    assert censored[..., mask, 1].mean() == pytest.approx(0.3, abs=0.1)
    np.testing.assert_array_equal(rep.values[censored], limits[0])


@slow
def test_uncertain_censoring(censored_setup, dropped_fit):
    rng = np.random.default_rng(1066)
    truth = censored_setup[0]
    noisy = truth.copy()
    noisy[:, 1] += rng.normal(scale=0.2, size=80)
    values, cens = censor_column(noisy, 1, 0.3, kind="upper")
    mask = cens[:, 1] == -1
    sig = np.zeros(values.shape)
    sig[:, 1] = 0.2
    bc = BayesianCorrelation(values, sigma=sig, censoring=cens)
    assert bc.info.case == "augmented"
    assert "obs_upper_logp" in {p.name for p in bc.model.potentials}
    fit_nuts(bc, seed=66)
    mean, sd, _, _ = corr_stats(bc)
    assert abs(mean - 0.6) < 0.2
    est, est_sd = bc.inferred_values()
    limits = bc.data.upper[mask, 1]
    # The true value is only constrained up to the error bar.
    assert (est[mask, 1] < limits + 2 * 0.2).all()
    assert np.mean(est[mask, 1] < limits) > 0.8
    assert (est_sd[mask, 1] > 0).all()
    assert sd <= 2 * corr_stats(dropped_fit)[1]


@slow
def test_lower_limits():
    truth = make_gaussian_data(60, 0.6, seed=8)
    values, cens = censor_column(truth, 0, 0.25, kind="lower")
    mask = cens[:, 0] == 1
    bc = fit_nuts(BayesianCorrelation(values, censoring=cens), seed=8)
    assert abs(corr_stats(bc)[0] - 0.6) < 0.2
    est, _ = bc.inferred_values()
    assert (est[mask, 0] > bc.data.lower[mask, 0]).all()


# ------------------------------------------------------- (f) interval censoring
@slow
def test_interval_censoring():
    truth = make_gaussian_data(60, 0.6, seed=9)
    values = truth.copy()
    lo = np.full(values.shape, np.nan)
    hi = np.full(values.shape, np.nan)
    idx = np.arange(0, 60, 6)
    lo[idx, 0] = truth[idx, 0] - 0.4
    hi[idx, 0] = truth[idx, 0] + 0.6
    values[idx, 0] = np.nan  # only the bounds are known
    bc = BayesianCorrelation(values, lower=lo, upper=hi)
    assert bc.data.is_interval[idx, 0].all()
    assert bc.info.case == "augmented"
    fit_nuts(bc, seed=9)
    assert abs(corr_stats(bc)[0] - 0.6) < 0.2
    est, est_sd = bc.inferred_values()
    assert (est[idx, 0] > lo[idx, 0]).all()
    assert (est[idx, 0] < hi[idx, 0]).all()
    assert (est_sd[idx, 0] > 0).all()
    other = np.ones(60, dtype=bool)
    other[idx] = False
    np.testing.assert_allclose(est[other], truth[other], rtol=1e-10)


# ------------------------------------------------------- (g) asymmetric errors
@slow
def test_asymmetric_errors():
    rng = np.random.default_rng(1010)
    n = 100
    truth = make_gaussian_data(n, 0.7, seed=10)
    s_lo, s_hi = 0.2, 1.0
    noisy = add_twopiece_noise(truth, rng, s_lo, s_hi)
    bc = BayesianCorrelation(noisy, sigma_lower=s_lo, sigma_upper=s_hi)
    assert bc.data.is_asymmetric.all()
    assert "obs_asym_logp" in {p.name for p in bc.model.potentials}
    fit_nuts(bc, seed=10)
    assert abs(corr_stats(bc)[0] - 0.7) < 0.25
    assert np.isfinite(bc.inferred_values()[0]).all()
    # The correlation hardly depends on which side gets which uncertainty (the variance
    # of the two-piece Normal is the same either way), but the mean does: the noise has
    # the mean sqrt(2 / pi) (s_lo - s_hi) = -0.64, which the model has to add back. A
    # model with the sides swapped subtracts it instead and puts mu
    # 2 sqrt(2 / pi) (s_hi - s_lo) = 1.28 too low on both variables.
    #
    # Tolerance: the noise has the variance
    # p s_hi^2 + (1 - p) s_lo^2 - (2 / pi) (s_hi - s_lo)^2 = 0.43 with
    # p = s_hi / (s_lo + s_hi), so given the true values of this sample their mean is
    # known to about sqrt(0.43 / 100) = 0.066. 0.3 is 4.5 times that and less than a
    # quarter of the shift of a swapped model.
    mu = bc.trace["posterior"]["mu"].mean(("chain", "draw")).to_numpy()
    np.testing.assert_allclose(mu, truth.mean(axis=0), atol=0.3)
    # The noisy values themselves are 0.64 too low on average: the fit corrects them.
    assert (mu - noisy.mean(axis=0) > 0.3).all()


# ------------------------------------------------------------------ (h) SMC
@slow
def test_smc():
    data = make_gaussian_data(60, 0.7, seed=12)
    bc = BayesianCorrelation(data)
    idata = bc.fit(
        method="smc",
        draws=200,
        chains=2,
        random_seed=12,
        progressbar=False,
        compute_convergence_checks=False,
    )
    assert isinstance(idata, xr.DataTree)
    assert idata["posterior"]["chol_corr"].shape == (2, 200, 2, 2)
    assert "log_marginal_likelihood" in idata["sample_stats"].data_vars
    assert abs(corr_stats(bc)[0] - 0.7) < 0.25


# ------------------------------------------------------------- (i, j) ADVI
@slow
def test_fullrank_advi():
    data = make_gaussian_data(60, 0.7, seed=13)
    bc = BayesianCorrelation(data)
    idata = bc.fit(
        method="fullrank_advi", vi_iterations=20_000, draws=500, random_seed=13, progressbar=False
    )
    assert bc.approx is not None
    corr = idata["posterior"]["chol_corr"]
    assert corr.sizes["draw"] == 500
    assert np.isfinite(corr.values).all()
    mean, sd, lo, hi = corr_stats(bc)
    assert np.isfinite([mean, sd, lo, hi]).all()
    assert -1 < mean < 1 and sd > 0


@slow
def test_advi_warns():
    data = make_gaussian_data(40, 0.7, seed=14)
    bc = BayesianCorrelation(data)
    with pytest.warns(UserWarning, match="Mean-field ADVI under-estimates"):
        bc.fit(method="advi", vi_iterations=500, draws=50, random_seed=14, progressbar=False)
    assert bc.trace["posterior"]["chol_corr"].sizes["draw"] == 50


# ------------------------------------------------------------ (k) error_scale
@slow
def test_error_scale():
    rng = np.random.default_rng(1015)
    truth = make_gaussian_data(60, 0.7, seed=15)
    noisy, sigma = add_heteroscedastic_noise(truth, rng, sigma_range=(0.2, 0.8))
    bc = BayesianCorrelation(noisy, sigma=sigma, error_scale=True)
    fit_nuts(bc, seed=15)
    post = bc.trace["posterior"]
    assert post["error_scale"].dims == ("chain", "draw", "feature")
    f = post["error_scale"].mean(("chain", "draw")).values
    assert f.shape == (2,)
    assert ((f > 0.3) & (f < 3.0)).all()
    assert "error_scale[x0]" in bc.summarise(printout=False).index
    assert abs(corr_stats(bc)[0] - 0.7) < 0.25


# ------------------------------------------------------------- (l) null p-value
@slow
def test_null_pvalue():
    data = make_gaussian_data(30, 0.0, seed=16)
    bc = BayesianCorrelation(data)
    bc.fit(random_seed=16, **SMOKE_FIT_KWARGS)
    out = bc.null_pvalue(
        n_sim=3,
        draws=100,
        tune=100,
        chains=1,
        nuts_sampler="pymc",
        random_seed=16,
        return_null_distribution=True,
    )
    pvalue, null_stats = out
    assert isinstance(pvalue, float)
    assert 0.0 <= pvalue <= 1.0
    assert null_stats.shape == (3,)
    assert np.isfinite(null_stats).all()
    assert (null_stats >= 0).all()


# ------------------------------------------------- (n) missing at random
@slow
def test_missing_at_random_recovery():
    truth = make_gaussian_data(80, 0.65, seed=19)
    rows = np.random.default_rng(20).choice(len(truth), size=16, replace=False)
    observed = truth.copy()
    observed[rows, 1] = np.nan
    bc = fit_nuts(BayesianCorrelation(observed), seed=19, draws=350, tune=350)
    assert bc.data.n_missing == 16
    mean, _, lo, hi = corr_stats(bc)
    assert abs(mean - 0.65) < 0.2
    assert lo < 0.65 < hi
    mean_vals, sd_vals = bc.inferred_values()
    miss = bc.data.is_missing
    assert np.all(sd_vals[miss] > 0)
    zscore = np.abs(mean_vals[miss] - truth[miss]) / sd_vals[miss]
    assert np.mean(zscore < 2) >= 0.75
    np.testing.assert_allclose(mean_vals[~miss], observed[~miss])


# ------------------------------------------------------ (m) other NUTS samplers
@slow
@pytest.mark.nutpie
def test_nutpie_sampler(exact_fit):
    pytest.importorskip("nutpie")
    data = exact_fit.data.values
    bc = BayesianCorrelation(data)
    idata = bc.fit(
        draws=400,
        tune=400,
        chains=2,
        nuts_sampler="nutpie",
        random_seed=1,
        progressbar=False,
        compute_convergence_checks=False,
    )
    assert "chol_corr" in idata["posterior"].data_vars
    assert idata["posterior"]["chol_corr"].shape == (2, 400, 2, 2)
    assert abs(corr_stats(bc)[0] - corr_stats(exact_fit)[0]) < 0.1


@slow
@pytest.mark.jax
def test_numpyro_sampler(exact_fit):
    pytest.importorskip("jax")
    pytest.importorskip("numpyro")
    data = exact_fit.data.values
    bc = BayesianCorrelation(data)
    idata = bc.fit(
        draws=400,
        tune=400,
        chains=2,
        nuts_sampler="numpyro",
        random_seed=1,
        progressbar=False,
        compute_convergence_checks=False,
    )
    assert "chol_corr" in idata["posterior"].data_vars
    assert idata["posterior"]["chol_corr"].shape == (2, 400, 2, 2)
    assert abs(corr_stats(bc)[0] - corr_stats(exact_fit)[0]) < 0.1
    # The latent model also runs on JAX.
    latent = BayesianCorrelation(data, sigma=0.3)
    latent.fit(
        draws=200,
        tune=200,
        chains=1,
        nuts_sampler="numpyro",
        random_seed=1,
        progressbar=False,
        compute_convergence_checks=False,
    )
    assert "vals" in latent.trace["posterior"].data_vars
    assert np.isfinite(latent.correlation()).all()


# ------------------------------------------------------------------ Pathfinder
# Pathfinder needs pymc-extras, which only the ``full`` environment installs; the
# slow-tests workflow runs in that environment, so these run there and are skipped
# elsewhere. That workflow sets PYBAYCOR_REQUIRE_PATHFINDER, which turns the skip into
# a failure, so that the tests cannot silently stop running in CI.
#
# ``parallel=False`` runs the Pathfinder paths in this process. By default pymc-extras
# starts one worker process per path, by fork on Linux, and forking a process in which
# JAX has been loaded (the full environment has it) can deadlock.
PATHFINDER_KWARGS = {"parallel": False}

# Tolerances. For n = 100 and rho = 0.8 the posterior sd of the correlation is about
# (1 - rho^2) / sqrt(n) = 0.036. The posterior mean is compared with the sample
# correlation of the same data (not with 0.8, which would add the sampling error of the
# data). In CI the two differed by 0.014 (complete data) and 0.011 (one entry missing),
# with posterior sd 0.036 and 0.044. 0.07 is two posterior sd and five times the
# difference seen: a fit that ignored the data (prior mean 0), returned the wrong sign,
# or was off by more than two posterior sd fails. The bounds on the sd reject a
# collapsed approximation (one surviving importance weight) and a prior-like one
# (sd about 0.5).
PATHFINDER_RHO_TOL = 0.07
PATHFINDER_RHO_SD = (0.015, 0.08)


def require_pymc_extras():
    if os.environ.get("PYBAYCOR_REQUIRE_PATHFINDER"):
        import pymc_extras  # noqa: F401  (an ImportError here is the failure wanted)
    else:
        pytest.importorskip("pymc_extras")


def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


@slow
def test_pathfinder_exact():
    require_pymc_extras()
    data = make_gaussian_data(100, 0.8, seed=21)
    bc = BayesianCorrelation(data, names=["a", "b"])
    bc.fit(method="pathfinder", draws=500, random_seed=21, progressbar=False, **PATHFINDER_KWARGS)
    rho = np.asarray(bc.correlation())
    assert rho.size == 500
    assert np.isfinite(rho).all()
    assert abs(rho.mean() - pearson(data[:, 0], data[:, 1])) < PATHFINDER_RHO_TOL
    assert PATHFINDER_RHO_SD[0] < rho.std() < PATHFINDER_RHO_SD[1]
    # Exact data are reported back unchanged.
    est, est_sd = bc.inferred_values()
    np.testing.assert_allclose(est, data, rtol=1e-10)
    np.testing.assert_array_equal(est_sd, 0.0)


@slow
def test_pathfinder_missing_entry():
    require_pymc_extras()
    truth = make_gaussian_data(100, 0.8, seed=22)
    # The entry removed is b in the row whose a is furthest from the mean (a = -2.33),
    # so that a fit which ignored a would be far off: the regression of b on a predicts
    # -1.71 there, the marginal mean of b is about 0.
    row = int(np.argmax(np.abs(truth[:, 0])))
    data = truth.copy()
    data[row, 1] = np.nan
    bc = BayesianCorrelation(data, names=["a", "b"])
    bc.fit(method="pathfinder", draws=500, random_seed=22, progressbar=False, **PATHFINDER_KWARGS)
    rho = np.asarray(bc.correlation())
    assert np.isfinite(rho).all()
    complete = np.delete(truth, row, axis=0)
    assert abs(rho.mean() - pearson(complete[:, 0], complete[:, 1])) < PATHFINDER_RHO_TOL
    assert PATHFINDER_RHO_SD[0] < rho.std() < PATHFINDER_RHO_SD[1]

    # The missing value is compared with the least-squares regression of b on a in the
    # complete rows, which is what its posterior mean should be up to the priors. In CI
    # the estimate was -1.667 against a prediction of -1.709. The tolerance of 0.25 is
    # 0.4 of the residual sd (0.60) and a seventh of the distance to the marginal mean,
    # so a fit that ignored a, or used a slope wrong by more than 0.1, fails.
    slope, intercept = np.polyfit(complete[:, 0], complete[:, 1], 1)
    predicted = intercept + slope * truth[row, 0]
    residual_sd = np.std(complete[:, 1] - (intercept + slope * complete[:, 0]), ddof=2)
    est, est_sd = bc.inferred_values()
    assert np.isfinite(est).all()
    assert abs(est[row, 1] - predicted) < 0.25
    # Its posterior sd should be near the residual sd, 0.60. Pathfinder gave 0.38 in CI:
    # the approximation is too narrow for this latent value, which is a property of the
    # method, not something this test hides. The bounds separate a conditional
    # distribution from a collapsed one and from the marginal sd of b (0.97).
    assert 0.3 * residual_sd < est_sd[row, 1] < 1.3 * residual_sd
    assert est_sd[row, 1] < 0.85 * np.std(complete[:, 1], ddof=1)
    observed = np.isfinite(data)
    np.testing.assert_allclose(est[observed], data[observed], rtol=1e-10)


# ------------------------------------------------------- significance measures
@slow
def test_significance_measures_on_a_strong_correlation(exact_fit):
    # rho = 0.7 with 60 points: zero is more than six standard deviations into the tail
    # of the posterior, where no draws fall.
    s = exact_fit.correlation()
    assert np.abs(s).min() > 0.1
    # The draws show that the Bayes factor is at least a few tens: a lower bound, which
    # the true value (about 1e7 for this posterior) exceeds by orders of magnitude.
    res = exact_fit.bayes_factor(details=True)
    assert np.isnan(res.bf10) and res.n_local < 1.0
    fisher = res.bf10_lower
    assert 2 < fisher < 300
    # There is no estimate: the plain value is that bound, and a warning says so. It
    # is attributed to this file, not to a line of pybaycor.
    for kwargs in ({}, {"method": "fisher"}):
        with pytest.warns(BayesFactorWarning, match="lower bound") as record:
            assert exact_fit.bayes_factor(**kwargs) == fisher
        assert record[0].filename == __file__
    # The extrapolation is the order of magnitude, and errs upwards for real posteriors.
    assert np.isfinite(res.log10_bf10_extrapolated) and res.log10_bf10_extrapolated > 4
    old = exact_fit.bayes_factor(method="kde")
    assert old > 1e4 or np.isinf(old)
    assert np.isnan(exact_fit.bayes_factor(method="kde", details=True).bf10_lower)
    assert exact_fit.prob_outside_rope(rope=0.3) > 0.98
    assert exact_fit.prob_outside_rope(rope=0.3) == np.mean(np.abs(s) > 0.3)
    assert exact_fit.prob_outside_rope(rope=0.3, ref_val=0.7) < 0.5
    df = exact_fit.correlation_summary(rope=0.3)
    assert df.loc["a~b", "prob_outside_rope"] == exact_fit.prob_outside_rope(rope=0.3)
    assert np.isnan(df.loc["a~b", "bf10"])
    assert df.loc["a~b", "bf10_lower"] == pytest.approx(fisher)
    assert df.loc["a~b", "log10_bf10_extrapolated"] == pytest.approx(res.log10_bf10_extrapolated)
    old_df = exact_fit.correlation_summary(bf_method="kde")
    assert old_df.loc["a~b", "bf10"] == pytest.approx(old)
    assert np.isnan(old_df.loc["a~b", "bf10_lower"])
    assert old_df.loc["a~b", "log10_bf10_extrapolated"] == pytest.approx(np.log10(old))


@slow
def test_bayes_factor_estimators_agree_on_a_weak_correlation():
    # rho = 0.25 with 40 points: zero is inside the bulk of the posterior, where the
    # estimator of pybaycor 0.3 is reliable. The new default must agree with it.
    data = make_gaussian_data(40, 0.25, seed=3)
    bc = fit_nuts(BayesianCorrelation(data, names=["a", "b"]), seed=3, draws=1500, tune=600)
    res, old = bc.bayes_factor(details=True), bc.bayes_factor(method="kde")
    assert old > 0
    if np.isnan(res.bf10):
        # Zero ended up beyond the draws of this fit after all. Then only the bound can
        # be compared: it must not claim more than the kernel estimate, within its noise.
        assert res.bf10_lower < 2.0 * old
    else:
        assert res.bf10 == pytest.approx(old, rel=0.25)
        assert np.isnan(res.bf10_lower)
        assert res.log10_bf10_extrapolated == pytest.approx(np.log10(res.bf10))


# The Bayes factor divides by the prior density of one coefficient, taken to be
# (r + 1) / 2 ~ Beta(a, a) with a = eta - 1 + n_dim / 2. Three tests tie that to the
# prior that build_model declares, pm.LKJCholeskyCov(eta) with half-Cauchy scales:
#   1. PyMC's log-density is the LKJ(eta) density, to rounding error (below, not slow);
#   2. weighted by PyMC's log-density, without any sampler, each coefficient has the
#      second moment of Beta(a, a);
#   3. so do the draws of NUTS.
# That LKJ(eta) itself has Beta(a, a) marginals is checked in test_stats.py, from the
# definition of the density. E[r^2] = 1 / (2a + 1) is what tells a from its neighbours:
# every tolerance is four standard errors of the estimate, and at most half the gap
# to a +- 1/2.
def _lkj_moments(n_dim, eta):
    a = eta - 1.0 + n_dim / 2.0
    second = 1.0 / (2.0 * a + 1.0)
    gap = min(1.0 / (2.0 * a) - second, second - 1.0 / (2.0 * a + 2.0))
    return second, gap


def _lkj_cholesky_logp(n_dim, eta):
    """Log-density of the packed Cholesky factor of the covariance, as build_model has it."""
    import pymc as pm
    import pytensor
    import pytensor.tensor as pt

    from pybaycor.model import DEFAULT_PRIORS

    sd_dist = pm.HalfCauchy.dist(beta=DEFAULT_PRIORS["sigma"], shape=(n_dim,))
    packed = pm.LKJCholeskyCov.dist(eta=eta, n=n_dim, sd_dist=sd_dist, compute_corr=False)
    value = pt.vector("value")
    return pytensor.function([value], pm.logp(packed, value))


def _random_cholesky_factors(rng, n_dim, size):
    """Cholesky factors of correlation matrices, each row uniform on its half-sphere."""
    chol = np.zeros((size, n_dim, n_dim))
    for i in range(n_dim):
        row = rng.normal(size=(size, i + 1))
        row /= np.linalg.norm(row, axis=1, keepdims=True)
        row[:, -1] = np.abs(row[:, -1])
        chol[:, i, : i + 1] = row
    return chol


@pytest.mark.parametrize(
    ("n_dim", "eta"), [(2, 1.0), (3, 2.0), (4, 1.0), (4, 2.0), (5, 1.0), (8, 2.0)]
)
def test_pymc_lkj_density_is_the_lkj_density(n_dim, eta):
    # For a covariance with Cholesky factor diag(sd) L, where L L^T = R:
    #   det(R)^(eta - 1) = prod_i l_ii^(2 eta - 2)                 the LKJ density of R,
    #   prod_i l_ii^(n - 1 - i)                                     from R to the entries of L
    #                                                               below its diagonal,
    #   prod_i l_ii / sd_i^i                                        from those and sd to the
    #                                                               entries of diag(sd) L,
    # with i = 0 .. n - 1, times the half-Cauchy density of each scale. PyMC's value
    # differs from the sum of these by a constant, to rounding error, at random points.
    from scipy import stats as sps

    from pybaycor.model import DEFAULT_PRIORS

    logp = _lkj_cholesky_logp(n_dim, eta)
    rng = np.random.default_rng(5)
    size = 300
    chol = _random_cholesky_factors(rng, n_dim, size)
    sd = np.exp(rng.normal(0.0, 0.5, size=(size, n_dim)))
    log_diag = np.log(np.einsum("sii->si", chol))
    idx = np.arange(n_dim)
    expected = (
        ((2.0 * eta - 2.0 + n_dim - 1.0 - idx) * log_diag).sum(axis=1)
        + (log_diag - idx * np.log(sd)).sum(axis=1)
        + sps.halfcauchy(scale=DEFAULT_PRIORS["sigma"]).logpdf(sd).sum(axis=1)
    )
    tril = np.tril_indices(n_dim)
    got = np.array([float(logp((sd[k][:, None] * chol[k])[tril])) for k in range(size)])
    assert np.all(np.isfinite(got))
    assert np.ptp(got - expected) < 1e-8


@slow
@pytest.mark.parametrize(("n_dim", "eta"), [(2, 1.0), (3, 2.0), (4, 1.0)])
def test_pymc_lkj_density_has_the_marginal_the_bayes_factor_uses(n_dim, eta):
    # Importance sampling, so that no sampler and none of the algebra above is
    # involved. Proposal: rows of L uniform on their half-spheres, whose density in the
    # entries of L below the diagonal is proportional to prod_i 1 / l_ii, and scales
    # from the central 96% of their half-Cauchy prior (PyMC recovers the scales from
    # differences of sums of squares, which lose precision when they differ by many
    # orders of magnitude). The weight is PyMC's density of diag(sd) L, times the
    # Jacobian prod_i sd_i^i / l_ii, over the proposal density.
    from scipy import stats as sps

    from pybaycor.model import DEFAULT_PRIORS

    logp = _lkj_cholesky_logp(n_dim, eta)
    rng = np.random.default_rng(7)
    size = 40000
    chol = _random_cholesky_factors(rng, n_dim, size)
    scales = sps.halfcauchy(scale=DEFAULT_PRIORS["sigma"])
    sd = scales.ppf(rng.uniform(0.02, 0.98, size=(size, n_dim)))
    tril = np.tril_indices(n_dim)
    log_w = np.array([float(logp((sd[k][:, None] * chol[k])[tril])) for k in range(size)])
    log_w += (np.arange(n_dim) * np.log(sd)).sum(axis=1) - scales.logpdf(sd).sum(axis=1)
    assert np.all(np.isfinite(log_w))
    weight = np.exp(log_w - log_w.max())
    weight /= weight.sum()
    corr = chol @ chol.transpose(0, 2, 1)
    second, gap = _lkj_moments(n_dim, eta)
    for i in range(n_dim):
        for j in range(i + 1, n_dim):
            r = corr[:, i, j]
            moment = float(weight @ r**2)
            se = float(np.sqrt(weight**2 @ (r**2 - moment) ** 2))
            assert 4.0 * se < 0.5 * gap, (i, j, se)  # enough effective points
            assert abs(moment - second) < 4.0 * se, (i, j, moment, second, se)
            assert abs(float(weight @ r)) < 4.0 * float(np.sqrt(weight**2 @ r**2)), (i, j)


@slow
@pytest.mark.parametrize(("n_dim", "eta"), [(2, 1.0), (3, 2.0), (4, 1.0)])
def test_lkj_prior_marginal_is_the_one_the_bayes_factor_uses(n_dim, eta):
    # The same through the sampler, as a fit uses the prior. The scales are
    # half-Normal here, not the half-Cauchy of build_model. The two tests above cover
    # the half-Cauchy, and the prior of the correlations does not depend on that of
    # the scales. NUTS does: with half-Cauchy scales and no data, a chain now and then
    # sticks where the scales differ by orders of magnitude (in one of four seeds
    # tried, one pair had an effective sample size of 39 of 12000 and R-hat 1.06),
    # and E[r^2] is then off by 0.01 to 0.02, which is what failed an earlier version
    # of this test. With half-Normal scales the effective sample size of r^2 was
    # above 2000 for 12000 draws in every pair of four runs; this test takes 32000.
    import arviz as az
    import pymc as pm

    with pm.Model():
        pm.LKJCholeskyCov(
            "chol",
            n=n_dim,
            eta=eta,
            sd_dist=pm.HalfNormal.dist(sigma=1.0, shape=(n_dim,)),
            compute_corr=True,
        )
        idata = pm.sample(
            draws=8000,
            tune=1000,
            chains=4,
            cores=1,
            random_seed=17,
            nuts_sampler="pymc",
            progressbar=False,
            compute_convergence_checks=False,
            target_accept=0.95,
        )
    corr = idata["posterior"]["chol_corr"].to_numpy()  # chain, draw, n_dim, n_dim
    second, gap = _lkj_moments(n_dim, eta)
    for i in range(n_dim):
        for j in range(i + 1, n_dim):
            r = corr[:, :, i, j]
            # Standard errors from the effective sample sizes, not from the draw count.
            se_first = float(r.std() / np.sqrt(float(az.ess(r))))
            se_second = float((r**2).std() / np.sqrt(float(az.ess(r**2))))
            assert float(az.rhat(r)) < 1.01, (i, j)
            assert 4.0 * se_second < 0.5 * gap, (i, j, se_second)  # the test has power
            assert abs(np.mean(r**2) - second) < 4.0 * se_second, (i, j, np.mean(r**2), se_second)
            assert abs(r.mean()) < 4.0 * se_first, (i, j, r.mean(), se_first)
