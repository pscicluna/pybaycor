"""Integration tests: parameter recovery with the sampling back-ends.

Everything that samples with NUTS/SMC/VI is marked ``slow`` except three cheap smoke fits.
"""

from __future__ import annotations

import functools
import os
import time
import warnings

import numpy as np
import pytest
import scipy.stats
import xarray as xr
from pymc.sampling.parallel import ParallelSamplingError

from conftest import (
    SMOKE_FIT_KWARGS,
    add_heteroscedastic_noise,
    add_twopiece_noise,
    censor_column,
    make_gaussian_data,
    make_gaussian_data_3d,
)
from pybaycor import (
    BayesFactorWarning,
    BayesianCorrelation,
    CorrelationData,
    build_model,
    fit_model,
    impute_missing,
)
from pybaycor.model import (
    IMPUTATION_ATTR,
    INTEGRATED_OUT_MASK,
    MARGINAL_PREFIX,
    MAX_AUTO_PATTERNS,
)

slow = pytest.mark.slow
# Measurements of compilation time: run by the weekly and the on-demand slow workflow,
# not on pull requests (see .github/workflows/slow-tests.yml).
timing = pytest.mark.timing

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


# ------------------------------------------- smoke fit with integrated-out rows
MISSING_NAMES = ["a", "b"]


@pytest.fixture(scope="module")
def missing_values():
    values = make_gaussian_data(40, 0.7, seed=21, mean=(2.0, -1.0), scales=(1.5, 0.5))
    values[:6, 1] = np.nan
    values[6:9, 0] = np.nan
    return values


@pytest.fixture(scope="module")
def missing_smoke_fit(missing_values):
    bc = BayesianCorrelation(missing_values, names=MISSING_NAMES)
    assert bc.info.case == "marginal" and bc.info.n_marginalised == 9
    bc.fit(random_seed=3, **SMOKE_FIT_KWARGS)
    return bc


def _conditionals_2d(post, values):
    """Per-draw conditional mean and sd of every missing entry of two-variable data."""
    mu = post["mu"].transpose("chain", "draw", "feature").to_numpy().reshape(-1, 2)
    cov = post["cov"].transpose("chain", "draw", "feature", "feature2").to_numpy()
    cov = cov.reshape(-1, 2, 2)
    mean = np.full((len(mu), *values.shape), np.nan)
    sd = np.full((len(mu), *values.shape), np.nan)
    for i, j in zip(*np.nonzero(np.isnan(values)), strict=True):
        k = 1 - j
        mean[:, i, j] = mu[:, j] + cov[:, j, k] / cov[:, k, k] * (values[i, k] - mu[:, k])
        sd[:, i, j] = np.sqrt(cov[:, j, j] - cov[:, j, k] ** 2 / cov[:, k, k])
    return mean, sd


def test_sampling_fit_stores_draws_of_the_missing_values(missing_smoke_fit, missing_values):
    # With a sampling method the integrated-out entries of ``vals`` must be draws from
    # their conditional distribution, not the conditional means of the model graph
    # (with method="map" the two coincide, so the MAP tests cannot tell them apart).
    bc = missing_smoke_fit
    post = bc.trace["posterior"]
    vals = post["vals"]
    assert vals.dims == ("chain", "draw", "point", "feature")
    assert vals.shape == (1, 100, 40, 2)
    assert vals.attrs[IMPUTATION_ATTR] == "conditional_draw"
    miss = np.isnan(missing_values)
    draws = vals.to_numpy().reshape(100, 40, 2)
    np.testing.assert_allclose(draws[:, ~miss], np.broadcast_to(missing_values[~miss], (100, 71)))
    cond_mean, cond_sd = _conditionals_2d(post, missing_values)
    # Standardised with the parameters of their own draw they are standard Normal
    # variates (900 of them); conditional means would all be exactly zero.
    z = ((draws - cond_mean) / cond_sd)[:, miss]
    assert z.shape == (100, 9)
    assert z.std() == pytest.approx(1.0, abs=0.12)
    assert abs(z.mean()) < 0.15
    assert np.abs(z).max() < 6.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # draws: nothing to warn about
        mean_vals, sd_vals = bc.inferred_values()
    # The reported sd includes the conditional variance, which a conditional mean lacks.
    assert np.all(sd_vals[miss] > cond_mean.std(axis=0)[miss])
    assert np.all(sd_vals[miss] > 0.7 * cond_sd.mean(axis=0)[miss])
    np.testing.assert_allclose(mean_vals[~miss], missing_values[~miss])
    np.testing.assert_allclose(sd_vals[~miss], 0.0, atol=1e-12)
    assert len(bc.data_summary(printout=False)) == missing_values.size


def test_observed_groups_keep_their_row_labels(missing_smoke_fit, missing_values):
    # Each pattern group is stored with the indices of its rows in the data and the
    # names of its observed variables.
    observed = missing_smoke_fit.trace["observed_data"]
    z = missing_smoke_fit.data.standardised(missing_smoke_fit.info.transform).values
    expected = {
        "obs_marginal_01": (np.arange(6, 9), ["b"]),
        "obs_marginal_10": (np.arange(0, 6), ["a"]),
        "obs_marginal_11": (np.arange(9, 40), ["a", "b"]),
    }
    assert set(observed.data_vars) == set(expected)
    for name, (rows, names) in expected.items():
        pattern = name.removeprefix("obs_marginal_")
        var = observed[name]
        assert var.dims == (f"point_{pattern}", f"feature_{pattern}")
        np.testing.assert_array_equal(var.coords[f"point_{pattern}"].to_numpy(), rows)
        assert list(var.coords[f"feature_{pattern}"].to_numpy()) == names
        cols = [MISSING_NAMES.index(n) for n in names]
        np.testing.assert_allclose(var.to_numpy(), z[np.ix_(rows, cols)])


def test_functional_path_draws_the_missing_values(missing_smoke_fit, missing_values):
    # build_model -> fit_model -> plot_data, without the class: fit_model draws the
    # integrated-out values itself, with the random stream that fit() uses, so the same
    # seed reproduces the fit of the class, imputed values included.
    import matplotlib.pyplot as plt

    from pybaycor.plotting import plot_data

    data = CorrelationData(missing_values, names=MISSING_NAMES)
    model, info = build_model(data)
    idata, _ = fit_model(model, random_seed=3, **SMOKE_FIT_KWARGS)
    vals = idata["posterior"]["vals"]
    assert vals.attrs[IMPUTATION_ATTR] == "conditional_draw"
    reference = missing_smoke_fit.trace["posterior"]
    np.testing.assert_allclose(idata["posterior"]["mu"], reference["mu"], rtol=1e-9)
    np.testing.assert_allclose(vals, reference["vals"], rtol=1e-9)
    miss = np.isnan(missing_values)
    assert np.all(vals.std(("chain", "draw")).to_numpy()[miss] > 0)

    # The sampler stored the mask of the integrated-out entries with the trace.
    stored = idata["constant_data"][INTEGRATED_OUT_MASK]
    assert stored.dims == ("point", "feature")
    np.testing.assert_array_equal(stored.to_numpy() != 0, miss)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = plot_data(data, idata, info)
    assert not [w for w in record if "no posterior draws" in str(w.message)]
    plt.close(fig)

    # The same fit without the draws, which is how pymc.sample leaves the trace: the
    # entries are NaN, and the plot draws the values itself and says so.
    bare, _ = fit_model(model, random_seed=3, impute=False, **SMOKE_FIT_KWARGS)
    assert bare["posterior"]["vals"].attrs[IMPUTATION_ATTR] == "not_imputed"
    unfilled = bare["posterior"]["vals"].to_numpy().reshape(-1, *missing_values.shape)
    assert np.isnan(unfilled[:, miss]).all() and np.isfinite(unfilled[:, ~miss]).all()
    with pytest.warns(UserWarning, match="has no posterior draws of the 9 missing values"):
        fig = plot_data(data, bare, info)
    plt.close(fig)
    # impute_missing stores the draws, from the trace alone, after which nothing warns.
    assert impute_missing(bare, random_seed=1) is bare
    assert bare["posterior"]["vals"].attrs[IMPUTATION_ATTR] == "conditional_draw"
    assert np.isfinite(bare["posterior"]["vals"].to_numpy()).all()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        plt.close(plot_data(data, bare, info))
    assert not [w for w in record if "no posterior draws" in str(w.message)]


def _check_self_describing(idata, values, tmp_path, seed):
    """A trace sampled by PyMC itself has all that impute_missing needs, also from disk."""
    miss = np.isnan(values)
    stored = idata["constant_data"][INTEGRATED_OUT_MASK]
    np.testing.assert_array_equal(stored.transpose("point", "feature").to_numpy() != 0, miss)
    vals = idata["posterior"]["vals"]
    assert IMPUTATION_ATTR not in vals.attrs
    flat = vals.transpose("chain", "draw", "point", "feature").to_numpy()
    flat = flat.reshape(-1, *values.shape)
    assert np.isnan(flat[:, miss]).all()
    np.testing.assert_allclose(flat[:, ~miss], np.broadcast_to(values[~miss], flat[:, ~miss].shape))
    # A trace written to disk and read back in another session: the two groups are
    # all that is needed. (The attributes of the groups, such as the list of sample
    # dimensions, are left out because the NetCDF 3 writer of scipy cannot store them.)
    for group, name in (("posterior", "posterior.nc"), ("constant_data", "constant.nc")):
        dataset = idata[group].to_dataset()
        dataset.attrs = {}
        dataset.to_netcdf(tmp_path / name, engine="scipy")
    with (
        xr.open_dataset(tmp_path / "posterior.nc", engine="scipy") as post,
        xr.open_dataset(tmp_path / "constant.nc", engine="scipy") as constant,
    ):
        loaded = xr.DataTree.from_dict({"posterior": post.load(), "constant_data": constant.load()})
    impute_missing(loaded, random_seed=seed)
    impute_missing(idata, random_seed=seed)
    filled = idata["posterior"]["vals"]
    assert filled.attrs[IMPUTATION_ATTR] == "conditional_draw"
    np.testing.assert_allclose(loaded["posterior"]["vals"].to_numpy(), filled.to_numpy())
    flat = filled.transpose("chain", "draw", "point", "feature").to_numpy()
    flat = flat.reshape(-1, *values.shape)
    assert np.isfinite(flat).all() and np.all(flat[:, miss].std(axis=0) > 0)
    return flat


def test_trace_of_pymc_sample_is_self_describing(missing_values, tmp_path):
    # A model from build_model sampled by calling PyMC directly, without fit_model:
    # the trace says which entries were integrated out, they are NaN and not a
    # plausible-looking number, and impute_missing fills them in from the trace alone.
    import pymc as pm

    model, info = build_model(CorrelationData(missing_values, names=MISSING_NAMES))
    assert info.n_marginalised == 9
    with model:
        idata = pm.sample(random_seed=3, **SMOKE_FIT_KWARGS)
    flat = _check_self_describing(idata, missing_values, tmp_path, seed=2)
    cond_mean, cond_sd = _conditionals_2d(idata["posterior"], missing_values)
    z = ((flat - cond_mean) / cond_sd)[:, np.isnan(missing_values)]
    assert z.std() == pytest.approx(1.0, abs=0.12)
    assert abs(z.mean()) < 0.15


@slow
@pytest.mark.parametrize("how", ["copy", "pickle", "observe"])
def test_sampled_copy_of_the_model_gets_its_missing_values(how, missing_values):
    # A copy of the model, one that went through a pickle and one made by
    # pymc.observe, sampled for real: the trace has the mask, and fit_model fills the
    # integrated-out entries with draws from the conditional distribution of the
    # parameters of each posterior draw. (The fast suite checks this with a sampler
    # that is replaced by a stub.)
    import cloudpickle
    import pymc as pm

    model, info = build_model(CorrelationData(missing_values, names=MISSING_NAMES))
    assert info.n_marginalised == 9
    if how == "copy":
        other = model.copy()
    elif how == "pickle":
        other = cloudpickle.loads(cloudpickle.dumps(model))
    else:
        other = pm.observe(model, {"mu_z": np.zeros(2)})
    assert other is not model
    idata, _ = fit_model(other, random_seed=3, **SMOKE_FIT_KWARGS)
    post = idata["posterior"]
    assert ("mu_z" in post) is (how != "observe")
    miss = np.isnan(missing_values)
    stored = idata["constant_data"][INTEGRATED_OUT_MASK]
    np.testing.assert_array_equal(stored.transpose("point", "feature").to_numpy(), miss * 1)
    np.testing.assert_array_equal(stored["point"].to_numpy(), np.arange(len(missing_values)))
    assert list(stored["feature"].to_numpy()) == MISSING_NAMES
    vals = post["vals"]
    assert vals.attrs[IMPUTATION_ATTR] == "conditional_draw"
    flat = vals.transpose("chain", "draw", "point", "feature").to_numpy()
    flat = flat.reshape(-1, *missing_values.shape)
    assert len(flat) == 100 and np.isfinite(flat).all()
    np.testing.assert_allclose(
        flat[:, ~miss], np.broadcast_to(missing_values[~miss], flat[:, ~miss].shape)
    )
    assert np.all(flat[:, miss].std(axis=0) > 0)
    # Standardised with the conditional moments of their own draw, the 900 values are
    # standard Normal variates (the tolerances are those of
    # test_trace_of_pymc_sample_is_self_describing: 5 and 4.5 standard errors).
    cond_mean, cond_sd = _conditionals_2d(post, missing_values)
    z = ((flat - cond_mean) / cond_sd)[:, miss]
    assert z.std() == pytest.approx(1.0, abs=0.12)
    assert abs(z.mean()) < 0.15


def _check_predictive_pattern(bc, ppc, shape):
    """Replicates have the missing entries of the input and numbers everywhere else."""
    rep = ppc["posterior_predictive"]["obs"]
    assert rep.dims == ("chain", "draw", "point", "feature")
    assert rep.shape == (*shape, *bc.data.shape)
    values = rep.to_numpy().reshape(-1, *bc.data.shape)
    missing = bc.data.is_missing
    assert missing.any()
    assert np.isnan(values[:, missing]).all()
    assert np.isfinite(values[:, ~missing]).all()
    assert not ppc["censoring"]["predictive"].to_numpy().any()
    recorded = ppc["observed_data"]["obs"].to_numpy()
    np.testing.assert_array_equal(np.isnan(recorded), missing)
    np.testing.assert_array_equal(recorded[~missing], bc.data.values[~missing])
    return values


def test_posterior_predictive_with_integrated_out_rows(missing_smoke_fit, missing_values):
    # The simulation uses the population parameters of the posterior only, so a fit
    # in which every missing entry was integrated out is simulated like any other.
    bc = missing_smoke_fit
    assert bc.info.case == "marginal"
    before = bc.trace["posterior"]["vals"].copy(deep=True)
    ppc = bc.sample_posterior_predictive(random_seed=1)
    values = _check_predictive_pattern(bc, ppc, (1, 100))
    xr.testing.assert_identical(bc.trace["posterior"]["vals"], before)
    # Every entry is exact: standardised with the mean and the standard deviation of
    # its own posterior draw, a replicated entry is a standard Normal variate. With
    # 7100 of them the tolerances are more than 6 standard errors.
    post = bc.trace["posterior"]
    mu = post["mu"].to_numpy().reshape(-1, 1, 2)
    sd = np.sqrt(np.diagonal(post["cov"].to_numpy().reshape(-1, 2, 2), axis1=1, axis2=2))
    z = ((values - mu) / sd[:, None, :])[:, ~np.isnan(missing_values)]
    assert z.shape == (100, 71)
    assert abs(z.mean()) < 0.08
    assert z.std() == pytest.approx(1.0, rel=0.06)
    # A subset of the draws works in the same way.
    _check_predictive_pattern(bc, bc.sample_posterior_predictive(draws=30, random_seed=2), (1, 30))


@slow
@pytest.mark.filterwarnings("ignore:.*every variable missing:UserWarning")
@pytest.mark.parametrize("robust", [False, True], ids=["normal", "robust"])
def test_posterior_predictive_of_a_mixed_fit(robust):
    # Uncertain rows, whose true values are sampled, next to exact rows whose missing
    # entries are integrated out, and a row without any observation.
    observed, sigma = _small_missing("mixed")
    bc = BayesianCorrelation(observed, sigma=sigma, robust=robust)
    assert bc.info.case == "augmented" and bc.info.n_marginalised == 13
    assert bc.data.n_latent > 13
    fit_nuts(bc, seed=17, draws=200, tune=200)
    assert bc.trace["posterior"]["vals"].attrs[IMPUTATION_ATTR] == "conditional_draw"
    ppc = bc.sample_posterior_predictive(random_seed=2)
    values = _check_predictive_pattern(bc, ppc, (2, 200))
    _check_predictive_pattern(bc, bc.sample_posterior_predictive(draws=50, random_seed=2), (1, 50))
    if robust:
        return
    # Normal model: an exact entry is a draw from the population of its posterior
    # draw, and an uncertain one has the measurement variance on top (sigma = 0.3).
    # About 38000 and 4000 values: the tolerances are many standard errors.
    post = bc.trace["posterior"]
    mu = post["mu"].transpose("chain", "draw", "feature").to_numpy().reshape(-1, 1, 3)
    cov = post["cov"].transpose("chain", "draw", "feature", "feature2").to_numpy()
    var = np.diagonal(cov.reshape(-1, 3, 3), axis1=1, axis2=2)[:, None, :]
    exact = bc.data.is_fixed
    z = ((values - mu) / np.sqrt(var))[:, exact]
    assert abs(z.mean()) < 0.05
    assert z.std() == pytest.approx(1.0, rel=0.05)
    uncertain = bc.data.is_uncertain
    assert uncertain.sum() == 10
    z = ((values - mu) / np.sqrt(var + sigma**2))[:, uncertain]
    assert abs(z.mean()) < 0.1
    assert z.std() == pytest.approx(1.0, rel=0.08)


@slow
@pytest.mark.parametrize(
    "sampler",
    [
        pytest.param("nutpie", marks=pytest.mark.nutpie),
        pytest.param("numpyro", marks=pytest.mark.jax),
    ],
)
@pytest.mark.parametrize("robust", [False, True], ids=["normal", "robust"])
def test_trace_of_other_samplers_is_self_describing(sampler, robust, tmp_path):
    # The other NUTS implementations must store the constant data of the model too.
    import pymc as pm

    pytest.importorskip(sampler)
    observed, _ = _small_missing("marginal")
    observed = observed[np.r_[0:8, 9:40]]  # without the row that has nothing observed
    model, info = build_model(CorrelationData(observed), robust=robust)
    assert info.n_marginalised == 8
    with model:
        idata = pm.sample(
            draws=200,
            tune=200,
            chains=2,
            nuts_sampler=sampler,
            random_seed=5,
            progressbar=False,
            compute_convergence_checks=False,
        )
    assert ("nu" in idata["posterior"]) is robust
    _check_self_describing(idata, observed, tmp_path, seed=2)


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


def _missing_at_random(robust):
    """80 points, 20 of them with one of the two variables missing at random."""
    rng = np.random.default_rng(41)
    truth = make_gaussian_data(80, 0.65, seed=43, mean=(3.0, -1.0), scales=(2.0, 0.5))
    if robust:  # heavy tails: a multivariate Student-t with 4 degrees of freedom
        centre = np.array([3.0, -1.0])
        truth = centre + (truth - centre) * np.sqrt(4.0 / rng.chisquare(4.0, size=(80, 1)))
    observed = truth.copy()
    rows = rng.choice(80, size=20, replace=False)
    observed[rows[:14], 1] = np.nan
    observed[rows[14:], 0] = np.nan
    return truth, observed, None


def _mixed_missing(robust):
    """90 points in three variables: uncertain rows, and exact rows with missing entries.

    The uncertain rows keep their latent values, the exact rows with a missing entry are
    integrated out; with three variables the patterns differ in size.
    """
    rng = np.random.default_rng(53)
    truth, _ = make_gaussian_data_3d(90, seed=59)
    if robust:  # heavy tails: a multivariate Student-t with 4 degrees of freedom
        truth = truth * np.sqrt(4.0 / rng.chisquare(4.0, size=(90, 1)))
    sigma = np.zeros(truth.shape)
    sigma[:30, 0] = 0.4
    observed = truth + rng.normal(size=truth.shape) * sigma
    observed[25:45, 1] = np.nan  # rows 25 to 29 are uncertain: their entry is sampled
    observed[40:55, 2] = np.nan  # rows 40 to 44 miss two variables
    return truth, observed, sigma


_MISSING_DATA = {"marginal": _missing_at_random, "mixed": _mixed_missing}
# What the two formulations of each data set look like: the model case, the number of
# integrated-out values, and the number of sampled per-entry parameters.
_EXPECTED = {
    "marginal": {True: ("marginal", 20, 0), False: ("augmented", 0, 20)},
    "mixed": {True: ("augmented", 30, 35), False: ("augmented", 0, 65)},
}
_COMPARISON_SAMPLERS = [
    "pymc",
    pytest.param("nutpie", marks=pytest.mark.nutpie),
    pytest.param("numpyro", marks=pytest.mark.jax),
]


def _fit_missing(kind, robust, *, marginalise, sampler, seed):
    """Fit one of the missing-data sets with 4 x 1000 draws."""
    _, observed, sigma = _MISSING_DATA[kind](robust)
    bc = BayesianCorrelation(observed, sigma=sigma, robust=robust, marginalise_missing=marginalise)
    case, n_marginalised, n_free = _EXPECTED[kind][marginalise]
    assert bc.info.case == case and bc.info.n_marginalised == n_marginalised
    bc.fit(
        draws=1000,
        tune=1000,
        chains=4,
        nuts_sampler=sampler,
        random_seed=seed,
        progressbar=False,
        compute_convergence_checks=False,
    )
    post = bc.trace["posterior"]
    if n_free:
        assert post["theta_free"].shape == (4, 1000, n_free)
    else:
        assert "theta_free" not in post
    assert post["vals"].shape == (4, 1000, *observed.shape)
    return bc


@functools.cache
def _latent_reference(kind, robust):
    """The latent formulation (every missing entry sampled), with PyMC's own sampler."""
    return _fit_missing(kind, robust, marginalise=False, sampler="pymc", seed=47)


def _imputed_quantiles(bc, miss):
    """16%, 50% and 84% posterior quantiles of the inferred values of the ``miss`` entries."""
    vals = bc.trace["posterior"]["vals"].stack(sample=("chain", "draw"))
    draws = vals.transpose("sample", "point", "feature").to_numpy()[:, miss]
    return np.quantile(draws, [0.16, 0.5, 0.84], axis=0)


def _assert_same_posterior(new, old, robust):
    """The posteriors of two fits of the same data agree within Monte Carlo error.

    Both fits have 4000 draws; the tolerances are several Monte Carlo standard errors
    (posterior sd divided by the square root of an effective sample size of a few
    hundred at worst).
    """
    d = new.data.n_dim
    post_new, post_old = new.trace["posterior"], old.trace["posterior"]
    # The correlation coefficients: mean, spread and tails.
    for i in range(d):
        for j in range(i + 1, d):
            rho_new, rho_old = new.correlation(i, j), old.correlation(i, j)
            sd = rho_old.std()
            assert abs(rho_new.mean() - rho_old.mean()) < 0.25 * sd, (i, j)
            assert rho_new.std() == pytest.approx(sd, rel=0.15), (i, j)
            q_new = np.quantile(rho_new, [0.05, 0.5, 0.95])
            q_old = np.quantile(rho_old, [0.05, 0.5, 0.95])
            np.testing.assert_allclose(q_new, q_old, atol=0.4 * sd)
    # The other population parameters.
    for name in ("mu", "chol_stds"):
        spread = post_old[name].std(("chain", "draw")).to_numpy()
        diff = post_new[name].mean(("chain", "draw")) - post_old[name].mean(("chain", "draw"))
        assert np.all(np.abs(diff.to_numpy()) < 0.25 * spread), name
    if robust:
        log_nu_new = np.log(post_new["nu"].to_numpy())
        log_nu_old = np.log(post_old["nu"].to_numpy())
        assert abs(np.median(log_nu_new) - np.median(log_nu_old)) < 0.3 * log_nu_old.std()
        assert np.median(post_old["nu"]) < 30  # the data are heavy-tailed

    # The imputed values: the same posterior for every missing entry, although one
    # formulation samples them and the other draws them after the fit. Quantiles are
    # compared because the Student-t posterior of a missing value is heavy-tailed.
    miss = new.data.is_missing
    assert post_new["vals"].attrs[IMPUTATION_ATTR] == "conditional_draw"
    mean_new, sd_new = new.inferred_values()
    exact = new.data.is_fixed
    np.testing.assert_allclose(mean_new[exact], new.data.values[exact])
    np.testing.assert_allclose(sd_new[exact], 0.0, atol=1e-12)
    assert np.all(sd_new[miss] > 0)
    q_new = _imputed_quantiles(new, miss)
    q_old = _imputed_quantiles(old, miss)
    width = 0.5 * (q_old[2] - q_old[0])
    assert np.all(np.abs(q_new[1] - q_old[1]) < 0.3 * width)
    np.testing.assert_allclose(0.5 * (q_new[2] - q_new[0]), width, rtol=0.25)
    if not robust:
        mean_old, sd_old = old.inferred_values()
        assert np.all(np.abs(mean_new[miss] - mean_old[miss]) < 0.3 * sd_old[miss])
        np.testing.assert_allclose(sd_new[miss], sd_old[miss], rtol=0.2)


@slow
@pytest.mark.parametrize("robust", [False, True], ids=["normal", "robust"])
@pytest.mark.parametrize("kind", ["marginal", "mixed"])
@pytest.mark.parametrize("sampler", _COMPARISON_SAMPLERS)
def test_marginalised_missing_agrees_with_latent_formulation(sampler, kind, robust):
    # Integrating the missing entries out must not change the posterior, with any of
    # the NUTS implementations: PyMC's own, nutpie (the one fit() picks when it is
    # installed) and numpyro. The reference is the latent formulation, in which every
    # missing entry is a sampled parameter, fitted with PyMC's sampler.
    if sampler == "nutpie":
        pytest.importorskip("nutpie")
    if sampler == "numpyro":
        pytest.importorskip("jax")
        pytest.importorskip("numpyro")
    old = _latent_reference(kind, robust)
    new = _fit_missing(kind, robust, marginalise=True, sampler=sampler, seed=48)
    _assert_same_posterior(new, old, robust)
    if kind != "marginal":
        return
    # They are sensible. Their posterior mean is the posterior mean of the conditional
    # expectation E[x_M | x_O, mu, Sigma] (one draw per posterior sample, so the Monte
    # Carlo error is sd / sqrt(4000)), and they are consistent with the removed values.
    truth, observed, _ = _missing_at_random(robust)
    miss = new.data.is_missing
    assert miss.sum() == 20
    mean_new, sd_new = new.inferred_values()
    post = new.trace["posterior"]
    mu = post["mu"].to_numpy().reshape(-1, 2)
    cov = post["cov"].to_numpy().reshape(-1, 2, 2)
    for i, j in zip(*np.nonzero(miss), strict=True):
        k = 1 - j
        expected = mu[:, j] + cov[:, j, k] / cov[:, k, k] * (observed[i, k] - mu[:, k])
        assert abs(mean_new[i, j] - expected.mean()) < 0.1 * sd_new[i, j], (i, j)
    zscore = np.abs(mean_new[miss] - truth[miss]) / sd_new[miss]
    assert np.mean(zscore < 2) >= 0.75


@slow
@pytest.mark.nutpie
def test_default_sampler_is_nutpie_and_handles_integrated_out_rows():
    # What most users run: fit() without nuts_sampler, which is nutpie when installed.
    pytest.importorskip("nutpie")
    from pybaycor.inference import _importable

    assert _importable("nutpie")
    _, observed, _ = _missing_at_random(False)
    bc = BayesianCorrelation(observed)
    bc.fit(draws=300, tune=300, chains=2, random_seed=5, progressbar=False)
    assert bc.fit_kwargs["nuts_sampler"] is None
    vals = bc.trace["posterior"]["vals"]
    assert vals.shape == (2, 300, 80, 2)
    assert vals.attrs[IMPUTATION_ATTR] == "conditional_draw"
    _, sd = bc.inferred_values()
    assert np.all(sd[bc.data.is_missing] > 0)
    old = _latent_reference("marginal", False)
    assert abs(bc.correlation().mean() - old.correlation().mean()) < 0.5 * old.correlation().std()


# -------------------------------------- other methods with integrated-out rows
def _small_missing(kind):
    """Small versions of the two missing-data sets, with a row without observations."""
    if kind == "marginal":
        observed = make_gaussian_data(40, 0.6, seed=71, mean=(1.0, -2.0), scales=(1.0, 3.0))
        observed[:5, 1] = np.nan
        observed[5:8, 0] = np.nan
        observed[8] = np.nan
        return observed, None
    observed, _ = make_gaussian_data_3d(40, seed=73)
    sigma = np.zeros(observed.shape)
    sigma[:10, 0] = 0.3
    observed[8:14, 1] = np.nan  # rows 8 and 9 are uncertain: sampled
    observed[12:18, 2] = np.nan
    observed[20] = np.nan
    return observed, sigma


_METHOD_KWARGS = {
    "advi": {"vi_iterations": 3000, "draws": 300},
    "fullrank_advi": {"vi_iterations": 3000, "draws": 300},
    "smc": {"draws": 300, "chains": 2, "compute_convergence_checks": False},
    "pathfinder": {"draws": 300},
}

# PyMC's SMC fails on the mixed data set with the Normal model, with either formulation
# of the missing entries (marginalise_missing=True and False), with 300 and with 1000
# particles: scipy rejects the covariance of the particles as singular when the
# independent Metropolis-Hastings kernel builds its proposal ("When `allow_singular is
# False`, the input matrix must be symmetric positive definite", from
# pymc/smc/kernels.py, IMH.tune). It is not caused by the integrated-out rows, and is
# https://github.com/pscicluna/pybaycor/issues/40; the documentation says that SMC is
# not supported for the Normal model on such data. With the
# Student-t model (robust=True) SMC runs on the same data, so only the Normal case is
# marked. The test runs and must fail in this way (the seed is fixed): if SMC starts to
# work here, the unexpected pass fails the suite and this mark has to go. The chains run
# in worker processes, so the error arrives wrapped in a ParallelSamplingError; on a
# machine with a single core it would arrive as the LinAlgError itself.
_SMC_MIXED_NORMAL_FAILS = pytest.mark.xfail(
    strict=True,
    raises=(ParallelSamplingError, np.linalg.LinAlgError),
    reason="pymc.sample_smc fails on the mixed data with the Normal model, with both "
    "formulations (singular covariance of the particles in IMH.tune): issue #40",
)


def _other_method_cases():
    """Every method on both data sets, with the Normal and the Student-t model."""
    cases = []
    for method in _METHOD_KWARGS:
        for kind in ("marginal", "mixed"):
            for robust in (False, True):
                fails = (method, kind, robust) == ("smc", "mixed", False)
                marks = [_SMC_MIXED_NORMAL_FAILS] if fails else []
                name = f"{method}-{kind}" + ("-robust" if robust else "")
                cases.append(pytest.param(method, kind, robust, marks=marks, id=name))
    return cases


@slow
@pytest.mark.filterwarnings("ignore:.*every variable missing:UserWarning")
@pytest.mark.filterwarnings("ignore:Mean-field ADVI:UserWarning")
@pytest.mark.parametrize(("method", "kind", "robust"), _other_method_cases())
def test_other_methods_draw_the_integrated_out_values(method, kind, robust):
    if method == "pathfinder":
        pytest.importorskip("pymc_extras")
    observed, sigma = _small_missing(kind)
    bc = BayesianCorrelation(observed, sigma=sigma, robust=robust)
    assert bc.info.case == ("marginal" if kind == "marginal" else "augmented")
    assert bc.info.n_marginalised == (10 if kind == "marginal" else 13)
    bc.fit(method=method, random_seed=7, progressbar=False, **_METHOD_KWARGS[method])
    post = bc.trace["posterior"]
    vals = post["vals"]
    assert vals.attrs[IMPUTATION_ATTR] == "conditional_draw"
    sample_dims = [dd for dd in vals.dims if dd not in ("point", "feature")]
    assert set(sample_dims) == {"chain", "draw"}
    assert vals.sizes["draw"] == _METHOD_KWARGS[method]["draws"]
    assert tuple(vals.sizes[dd] for dd in ("point", "feature")) == observed.shape
    draws = vals.transpose("chain", "draw", "point", "feature").to_numpy()
    draws = draws.reshape(-1, *observed.shape)
    assert np.isfinite(draws).all()
    # The integrated-out entries are draws: they vary from one posterior sample to the
    # next, also beyond the variation of their conditional mean.
    integrated = bc.data.is_missing & ~bc.data.is_uncertain.any(axis=1)[:, None]
    assert integrated.sum() == bc.info.n_marginalised
    assert np.all(draws[:, integrated].std(axis=0) > 0)
    exact = bc.data.is_fixed
    np.testing.assert_allclose(
        draws[:, exact], np.broadcast_to(observed[exact], (len(draws), exact.sum()))
    )
    mean, sd = bc.inferred_values()
    assert np.isfinite(mean).all() and np.all(sd[bc.data.is_missing] > 0)
    if kind != "marginal":
        return
    mu = post["mu"].transpose("chain", "draw", "feature").to_numpy().reshape(-1, 2)
    cov = post["cov"].transpose("chain", "draw", "feature", "feature2").to_numpy()
    cov = cov.reshape(-1, 2, 2)
    cond_mean, cond_sd = _conditionals_2d(post, observed[:8])
    z = ((draws[:, :8] - cond_mean) / cond_sd)[:, integrated[:8]]
    assert z.shape == (len(draws), 8)
    if robust:
        # The conditional distribution is a Student-t with nu + 1 degrees of freedom
        # and the scale sd * sqrt((nu + delta) / (nu + 1)), delta being the squared
        # standardised distance of the observed entry of the row. Standardised with
        # the parameters of their own draw and passed through the distribution
        # function, the values are uniform, however poor the approximation of the
        # posterior is. (No check of the mean: it need not exist for small nu.)
        nu = post["nu"].transpose("chain", "draw").to_numpy().reshape(-1)
        rows, cols = np.nonzero(integrated[:8])
        other = 1 - cols
        delta = (observed[rows, other] - mu[:, other]) ** 2 / cov[:, other, other]
        dof = nu[:, None] + 1.0
        u = scipy.stats.t.cdf(z / np.sqrt((nu[:, None] + delta) / dof), dof)
        assert u.shape == z.shape
        assert u.mean() == pytest.approx(0.5, abs=0.03)
        assert u.std() == pytest.approx(1 / np.sqrt(12), abs=0.02)
        assert np.quantile(u, [0.1, 0.9]) == pytest.approx([0.1, 0.9], abs=0.04)
        return
    # Their mean is the mean of the conditional expectation, and their variance
    # exceeds its variance by the mean conditional variance.
    for i, j in zip(*np.nonzero(integrated[:8]), strict=True):
        k = 1 - j
        expected = mu[:, j] + cov[:, j, k] / cov[:, k, k] * (observed[i, k] - mu[:, k])
        variance = cov[:, j, j] - cov[:, j, k] ** 2 / cov[:, k, k]
        total = np.sqrt(expected.var() + variance.mean())
        assert abs(mean[i, j] - expected.mean()) < 5 * total / np.sqrt(len(draws)), (i, j)
    # Standardised with the parameters of their own draw, the values are standard
    # Normal variates, however poor the approximation of the posterior is.
    assert z.std() == pytest.approx(1.0, abs=0.06)
    assert abs(z.mean()) < 0.08


# ------------------------------------- null p-value with integrated-out rows
@slow
@pytest.mark.filterwarnings("ignore:.*every variable missing:UserWarning")
@pytest.mark.parametrize("kind", ["marginal", "mixed"])
def test_null_pvalue_samples_the_integrated_out_model(kind, monkeypatch):
    # null_pvalue() refits one model with mutable values (set_model_values) for every
    # simulated data set. With integrated-out rows that model is sampled here, with the
    # sampler fit() picks by default (nutpie where it is installed); the fast suite only
    # optimises it (method="map").
    import pybaycor.correlation as correlation_module

    observed, sigma = _small_missing(kind)
    n_marginalised = 10 if kind == "marginal" else 13
    bc = BayesianCorrelation(observed, sigma=sigma)
    assert bc.info.case == ("marginal" if kind == "marginal" else "augmented")
    assert bc.info.n_marginalised == n_marginalised
    bc.fit(draws=200, tune=200, chains=2, random_seed=11, progressbar=False)
    assert bc.fit_kwargs["nuts_sampler"] is None

    built, fits = [], []
    original_build_model = correlation_module.build_model
    original_fit_model = correlation_module.fit_model

    def recording_build_model(input_data, **kwargs):
        model, info = original_build_model(input_data, **kwargs)
        built.append((model, info, kwargs))
        return model, info

    def recording_fit_model(model, **kwargs):
        idata, extra = original_fit_model(model, **kwargs)
        values = {v.name: v.get_value().copy() for v in model.data_vars}
        fits.append((model, kwargs, idata, values))
        return idata, extra

    monkeypatch.setattr(correlation_module, "build_model", recording_build_model)
    monkeypatch.setattr(correlation_module, "fit_model", recording_fit_model)
    n_sim = 2
    pvalue, null_stats = bc.null_pvalue(
        n_sim=n_sim, draws=200, tune=200, chains=2, random_seed=13, return_null_distribution=True
    )
    assert isinstance(pvalue, float) and np.isfinite(pvalue)
    assert 1 / (n_sim + 1) <= pvalue <= 1.0
    assert null_stats.shape == (n_sim,)
    assert np.isfinite(null_stats).all() and (null_stats >= 0).all()

    # The null model, then one model with mutable values for all simulated data sets;
    # both integrate the same rows out as the model of the data.
    assert len(built) == 2 and len(fits) == 1 + n_sim
    (_, null_info, null_kwargs), (sim_model, sim_info, sim_kwargs) = built
    assert null_kwargs["independent"] and sim_kwargs["mutable_values"]
    assert null_kwargs["marginalise_missing"] and sim_kwargs["marginalise_missing"]
    n_free = bc.data.n_latent - n_marginalised
    n_dim = observed.shape[1]
    for info in (null_info, sim_info):
        assert info.case == bc.info.case and info.n_marginalised == n_marginalised
    groups = sorted(rv.name for rv in sim_model.observed_RVs if rv.name.startswith(MARGINAL_PREFIX))
    assert groups == sorted(
        rv.name for rv in bc.model.observed_RVs if rv.name.startswith(MARGINAL_PREFIX)
    )
    assert len(groups) >= 3  # one observed variable per missingness pattern
    free = {rv.name: rv for rv in sim_model.free_RVs}
    assert ("theta_free" in free) is (kind == "mixed")

    # Every simulated data set was sampled with that model, with the default sampler,
    # and its trace has the parameters of the integrated-out structure only.
    assert fits[0][0] is not sim_model
    fixed = bc.data.is_fixed
    scale, loc = sim_info.transform.scale, sim_info.transform.loc
    for model, kwargs, idata, values in fits[1:]:
        assert model is sim_model
        # set_model_values, followed through the trace of a real sampler: "vals" shows
        # the simulated values that were put into the model, the integrated-out
        # entries are empty and marked (null_pvalue does not need them), and the trace
        # says which they are.
        vals = idata["posterior"]["vals"]
        assert vals.attrs[IMPUTATION_ATTR] == "not_imputed"
        flat = vals.transpose("chain", "draw", "point", "feature").to_numpy()
        flat = flat.reshape(-1, *observed.shape)
        stored = idata["constant_data"][INTEGRATED_OUT_MASK]
        integrated = stored.transpose("point", "feature").to_numpy() != 0
        assert integrated.sum() == n_marginalised
        np.testing.assert_array_equal(
            integrated, bc.data.is_missing & ~bc.data.is_uncertain.any(axis=1)[:, None]
        )
        assert np.isnan(flat[:, integrated]).all()
        assert np.isfinite(flat[:, ~integrated]).all()
        simulated = (values["fixed_values_z"] * scale + loc)[fixed]
        np.testing.assert_allclose(
            flat[:, fixed], np.broadcast_to(simulated, (len(flat), fixed.sum())), rtol=1e-9
        )
        assert kwargs["method"] == "nuts" and kwargs["nuts_sampler"] is None
        post = idata["posterior"]
        assert post["chol_corr"].shape == (2, 200, n_dim, n_dim)
        assert np.isfinite(post["chol_corr"].to_numpy()).all()
        assert post["vals"].shape == (2, 200, *observed.shape)
        if n_free:
            assert post["theta_free"].shape == (2, 200, n_free)
        else:
            assert "theta_free" not in post
    # The values of the model were replaced between the two simulated fits.
    first, second = fits[1][3], fits[2][3]
    assert first.keys() == second.keys() and "fixed_values_z" in first
    assert not np.array_equal(first["fixed_values_z"], second["fixed_values_z"])
    # Such a trace is filled in from what it holds, around the values of its own
    # simulated data set.
    idata = fits[2][2]
    impute_missing(idata, random_seed=1)
    vals = idata["posterior"]["vals"]
    assert vals.attrs[IMPUTATION_ATTR] == "conditional_draw"
    flat = vals.transpose("chain", "draw", "point", "feature").to_numpy()
    flat = flat.reshape(-1, *observed.shape)
    assert np.isfinite(flat).all()
    simulated = (second["fixed_values_z"] * scale + loc)[fixed]
    np.testing.assert_allclose(
        flat[:, fixed], np.broadcast_to(simulated, (len(flat), fixed.sum())), rtol=1e-9
    )


# --------------------------------------------------- many missingness patterns
def _scattered_missing():
    """200 points in 8 variables; 15% of the entries are missing, in 51 patterns."""
    rng = np.random.default_rng(0)
    missing = rng.uniform(size=(200, 8)) < 0.15
    a = rng.normal(size=(8, 8))
    values = rng.multivariate_normal(np.zeros(8), a @ a.T / 8 + np.eye(8), size=200)
    values[missing] = np.nan
    return values


def _compile(model):
    """Compile the log-density and its gradient; returns the function and the seconds."""
    start = time.perf_counter()
    fn = model.compile_fn([model.logp(), model.dlogp()])
    fn(model.initial_point())  # the first call triggers the just-in-time compilation
    return fn, time.perf_counter() - start


@pytest.fixture(scope="module", params=[True, False], ids=["integrated-out", "sampled"])
def scattered_model(request):
    """The compiled log-density and gradient of the 8-variable model (timed as set-up)."""
    values = _scattered_missing()
    model, info = build_model(CorrelationData(values), marginalise_missing=request.param)
    fn, seconds = _compile(model)
    return model, info, fn, seconds


@slow
@timing
@pytest.mark.filterwarnings("ignore:.*distinct patterns:UserWarning")
def test_many_missingness_patterns(scattered_model, capsys):
    # The model has one observed variable per pattern, each with its own factorisation
    # of a sub-covariance, so its cost grows with the number of patterns. This keeps an
    # eye on it: the set-up time of this test is the compilation (including the first
    # call), its run time is 200 evaluations of the log-density and its gradient (see
    # pytest --durations).
    model, info, fn, compile_time = scattered_model
    values = _scattered_missing()
    n_patterns = len(np.unique(np.isnan(values), axis=0))
    assert n_patterns == 51 and np.isnan(values).sum() == 239
    assert info.n_patterns == n_patterns - 1 > MAX_AUTO_PATTERNS  # the complete rows apart
    if info.marginalise_missing:
        assert info.case == "marginal" and info.n_marginalised == 239
        assert len(model.observed_RVs) == n_patterns
        assert model.initial_point()["mu_z"].shape == (8,)
    else:
        assert info.case == "augmented" and info.n_marginalised == 0
        assert model.initial_point()["theta_free"].shape == (239,)
    point = model.initial_point()
    rng = np.random.default_rng(1)
    start = time.perf_counter()
    for _ in range(200):
        trial = {k: v + 0.05 * rng.normal(size=np.shape(v)) for k, v in point.items()}
        logp, grad = fn(trial)
        assert np.isfinite(logp) and np.isfinite(grad).all()
    eval_time = time.perf_counter() - start
    with capsys.disabled():
        print(
            f"\n[compile-time] patterns={info.n_patterns} variables=8 "
            f"integrated_out={info.marginalise_missing} compile={compile_time:.1f}s "
            f"200_gradients={eval_time:.2f}s"
        )
    assert compile_time < 1200.0, f"compiling took {compile_time:.0f} s"
    assert eval_time < 20.0, f"200 gradient evaluations took {eval_time:.1f} s"


def _patterned_missing(n_patterns, n_dim, seed=3):
    """Exact data in which the rows with missing entries have exactly ``n_patterns`` patterns.

    Ten rows per pattern, each pattern missing one to three variables, and 100
    complete rows.
    """
    rng = np.random.default_rng(seed)
    patterns = set()
    while len(patterns) < n_patterns:
        missing = rng.choice(n_dim, size=rng.integers(1, 4), replace=False)
        patterns.add(tuple(sorted(int(j) for j in missing)))
    a = rng.normal(size=(n_dim, n_dim))
    cov = a @ a.T / n_dim + np.eye(n_dim)
    values = rng.multivariate_normal(np.zeros(n_dim), cov, size=100 + 10 * n_patterns)
    for k, missing in enumerate(sorted(patterns)):
        values[10 * k : 10 * (k + 1), list(missing)] = np.nan
    return values


@slow
@timing
@pytest.mark.filterwarnings("ignore:.*distinct patterns:UserWarning")
@pytest.mark.parametrize("n_dim", [4, 8])
@pytest.mark.parametrize("n_patterns", [3, 7, 10, 20])
def test_compile_time_by_number_of_patterns(n_patterns, n_dim, capsys):
    # The measurement behind MAX_AUTO_PATTERNS: the time to compile the log-density and
    # its gradient of the two formulations, by the number of missingness patterns. The
    # numbers are printed (search the log for "[compile-time]"); the assertion only
    # guards against a gross regression.
    if n_patterns > 2**n_dim - 2:
        pytest.skip("more patterns than the variables allow")
    values = _patterned_missing(n_patterns, n_dim)
    cd = CorrelationData(values)
    seconds = {}
    for marginalise in (False, True):
        model, info = build_model(cd, marginalise_missing=marginalise)
        assert info.n_patterns == n_patterns and info.marginalise_missing is marginalise
        assert len(model.observed_RVs) == (n_patterns + 1 if marginalise else 0)
        fn, seconds[marginalise] = _compile(model)
        logp, grad = fn(model.initial_point())
        assert np.isfinite(logp) and np.isfinite(grad).all()
    with capsys.disabled():
        print(
            f"\n[compile-time] patterns={n_patterns} variables={n_dim} "
            f"integrated_out={seconds[True]:.1f}s sampled={seconds[False]:.1f}s"
        )
    assert seconds[True] < 600.0


@pytest.mark.parametrize("n_patterns", [MAX_AUTO_PATTERNS, MAX_AUTO_PATTERNS + 1])
def test_default_follows_the_number_of_patterns(n_patterns):
    # The data sets of the measurement above, on either side of the threshold.
    cd = CorrelationData(_patterned_missing(n_patterns, 8))
    if n_patterns <= MAX_AUTO_PATTERNS:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            bc = BayesianCorrelation(cd)
        assert bc.info.marginalise_missing and bc.info.case == "marginal"
    else:
        with pytest.warns(UserWarning, match="sampled as latent values and not integrated out"):
            bc = BayesianCorrelation(cd)
        assert not bc.info.marginalise_missing and bc.info.case == "augmented"
    assert bc.info.n_patterns == n_patterns
    assert bc.marginalise_missing is bc.info.marginalise_missing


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
def test_pathfinder_independent_model():
    # The null model of null_pvalue() has a constant correlation matrix (the identity),
    # which the vectorised post-processing of pymc-extras 0.15 cannot put into a trace
    # any more than a constant "vals"; fit_model asks for the draw-by-draw one.
    from pybaycor.inference import _has_constant_deterministic

    require_pymc_extras()
    data = make_gaussian_data(100, 0.0, seed=23)
    sigma = np.full(data.shape, 0.2)
    model, _ = build_model(CorrelationData(data, sigma=sigma, names=["a", "b"]), independent=True)
    assert _has_constant_deterministic(model)
    idata, _ = fit_model(
        model,
        method="pathfinder",
        draws=300,
        random_seed=23,
        progressbar=False,
        **PATHFINDER_KWARGS,
    )
    post = idata["posterior"]
    n_samples = post["mu"].sizes["chain"] * post["mu"].sizes["draw"]
    assert n_samples == 300
    corr = post["chol_corr"].transpose(..., "feature", "feature2").to_numpy()
    np.testing.assert_array_equal(corr, np.broadcast_to(np.eye(2), corr.shape))
    stds = post["chol_stds"].to_numpy()
    assert np.isfinite(stds).all() and (stds > 0).all()
    # The population scatter is that of the data less the measurement noise.
    expected = np.sqrt(np.clip(data.var(axis=0) - 0.2**2, 0.0, None))
    centre = post["chol_stds"].mean(("chain", "draw")).to_numpy()
    np.testing.assert_allclose(centre, expected, rtol=0.25)
    np.testing.assert_allclose(
        post["mu"].mean(("chain", "draw")).to_numpy(), data.mean(axis=0), atol=0.3
    )


@slow
@pytest.mark.parametrize("marginalise", [True, False], ids=["integrated-out", "sampled"])
def test_pathfinder_missing_entry(marginalise):
    require_pymc_extras()
    truth = make_gaussian_data(100, 0.8, seed=22)
    # The entry removed is b in the row whose a is furthest from the mean (a = -2.33),
    # so that a fit which ignored a would be far off: the regression of b on a predicts
    # -1.71 there, the marginal mean of b is about 0.
    row = int(np.argmax(np.abs(truth[:, 0])))
    data = truth.copy()
    data[row, 1] = np.nan
    bc = BayesianCorrelation(data, names=["a", "b"], marginalise_missing=marginalise)
    # Integrated out (the default), the model has no latent value and "vals" depends
    # on no parameter, which the vectorised post-processing of pymc-extras 0.15 cannot
    # put into a trace; fit_model then asks for the draw-by-draw one. Sampled, the
    # missing value is a parameter that Pathfinder approximates.
    assert bc.info.case == ("marginal" if marginalise else "augmented")
    assert bc.info.n_marginalised == (1 if marginalise else 0)
    bc.fit(method="pathfinder", draws=500, random_seed=22, progressbar=False, **PATHFINDER_KWARGS)
    rho = np.asarray(bc.correlation())
    assert rho.size == 500
    assert np.isfinite(rho).all()
    complete = np.delete(truth, row, axis=0)
    assert abs(rho.mean() - pearson(complete[:, 0], complete[:, 1])) < PATHFINDER_RHO_TOL
    assert PATHFINDER_RHO_SD[0] < rho.std() < PATHFINDER_RHO_SD[1]
    vals = bc.trace["posterior"]["vals"]
    assert vals.sizes["draw"] * vals.sizes["chain"] == 500
    if marginalise:
        assert vals.attrs[IMPUTATION_ATTR] == "conditional_draw"
        stored = bc.trace["constant_data"][INTEGRATED_OUT_MASK]
        np.testing.assert_array_equal(
            stored.transpose("point", "feature").to_numpy(), np.isnan(data) * 1
        )
    else:
        assert IMPUTATION_ATTR not in vals.attrs

    # The missing value is compared with the least-squares regression of b on a in the
    # complete rows, which is what its posterior mean should be up to the priors. In CI
    # the estimate of the sampled value was -1.667 against a prediction of -1.709. The
    # tolerance of 0.25 is 0.4 of the residual sd (0.60) and a seventh of the distance
    # to the marginal mean, so a fit that ignored a, or used a slope wrong by more than
    # 0.1, fails. (The mean of 500 conditional draws has a Monte Carlo error of 0.03.)
    slope, intercept = np.polyfit(complete[:, 0], complete[:, 1], 1)
    predicted = intercept + slope * truth[row, 0]
    residual_sd = np.std(complete[:, 1] - (intercept + slope * complete[:, 0]), ddof=2)
    est, est_sd = bc.inferred_values()
    assert np.isfinite(est).all()
    assert abs(est[row, 1] - predicted) < 0.25
    # Its posterior sd should be near the residual sd, 0.60. As a parameter of the
    # Pathfinder approximation it came out at 0.38 in CI: the approximation is too
    # narrow for a latent value, which is a property of the method, not something this
    # test hides, and the lower bound for it only excludes a collapsed distribution.
    # Integrated out, the value is not approximated at all: every draw of the
    # parameters gets an exact draw from the conditional distribution, whose sd is
    # sd_b * sqrt(1 - rho^2). With rho within the tolerance above that is within 12 %
    # of the residual sd, and the sd of 500 draws adds 3 %, so the lower bound can be
    # 0.75. The upper bounds separate either from the marginal sd of b (0.97).
    lowest = 0.75 if marginalise else 0.3
    assert lowest * residual_sd < est_sd[row, 1] < 1.3 * residual_sd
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
