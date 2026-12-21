"""Tests of the replicated-data simulation in :mod:`pybaycor._simulate`.

No test here fits a model: the one test of ``null_pvalue`` replaces the fits.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import xarray as xr

import pybaycor.correlation as correlation_module
from pybaycor import BayesianCorrelation, CorrelationData
from pybaycor._simulate import (
    apply_pattern,
    recorded_values,
    replicated_data,
    simulate_data,
    simulate_values,
)


def mixed_data(n: int = 40, seed: int = 0) -> CorrelationData:
    """Three variables with asymmetric errors, exact entries, censoring and missing values."""
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(n, 3))
    s_lo = np.zeros((n, 3))
    s_hi = np.zeros((n, 3))
    s_lo[:, 0], s_hi[:, 0] = 0.2, 0.5  # asymmetric
    s_lo[:, 1] = s_hi[:, 1] = rng.uniform(0.1, 0.4, size=n)  # symmetric, heteroscedastic
    censoring = np.zeros((n, 3), dtype=int)
    censoring[:4, 0] = -1  # uncertain upper limits
    censoring[4:7, 2] = 1  # exact lower limits
    values[10:13, 1] = np.nan  # missing
    lower = np.full((n, 3), np.nan)
    upper = np.full((n, 3), np.nan)
    lower[20, 1], upper[20, 1] = -0.5, 0.5  # interval
    values[20, 1] = 0.1  # a value inside it (set after the draws above)
    return CorrelationData(
        values, sigma_lower=s_lo, sigma_upper=s_hi, censoring=censoring, lower=lower, upper=upper
    )


def reference_null_simulation(d, mu, sd, nu, rng):
    """The simulation as it was written inline in ``null_pvalue`` before this module.

    This is a copy of the inline code with the asymmetric-uncertainty convention of
    pybaycor 0.3.2 (issue #35): the measurement scatters below the true value with the
    scale ``sigma_upper`` and above it with ``sigma_lower``.
    """
    n, k = d.shape
    true = rng.normal(size=(n, k)) * sd + mu
    if nu is not None:
        w = np.sqrt(nu / rng.chisquare(nu, size=(n, 1)))
        true = mu + (true - mu) * w
    below = rng.uniform(size=(n, k)) < d.sigma_upper / np.maximum(
        d.sigma_lower + d.sigma_upper, 1e-300
    )
    noise = np.abs(rng.normal(size=(n, k)))
    sim = true + np.where(below, -noise * d.sigma_upper, noise * d.sigma_lower)
    sim = np.where(d.is_censored, d.values, sim)
    return np.where(d.is_missing, np.nan, sim)


@pytest.mark.parametrize("nu", [None, 4.5])
def test_null_path_reproduces_the_original_random_stream(nu):
    d = mixed_data()
    mu = np.array([0.3, -1.0, 2.0])
    sd = np.array([1.5, 0.7, 2.0])
    expected = reference_null_simulation(d, mu, sd, nu, np.random.default_rng(123))
    rng = np.random.default_rng(123)
    sim = simulate_data(d, mu, rng, stds=sd, nu=nu)
    np.testing.assert_array_equal(sim.values, expected)
    # The generator is left in the same state, so later draws are unchanged as well.
    reference_rng = np.random.default_rng(123)
    reference_null_simulation(d, mu, sd, nu, reference_rng)
    assert rng.integers(2**31) == reference_rng.integers(2**31)


def test_simulated_data_keeps_the_pattern():
    d = mixed_data()
    sim = simulate_data(d, np.zeros(3), np.random.default_rng(1), stds=np.ones(3))
    for key in ("sigma_lower", "sigma_upper", "censoring", "lower", "upper", "is_missing"):
        np.testing.assert_array_equal(getattr(sim, key), getattr(d, key))
    assert sim.names == d.names
    np.testing.assert_array_equal(sim.values[d.is_censored], d.values[d.is_censored])
    observed = d.is_observed
    assert np.isfinite(sim.values[observed]).all()
    assert not np.array_equal(sim.values[observed], d.values[observed])


def test_simulated_data_do_not_repeat_the_missing_pattern_warnings():
    values = np.random.default_rng(23).normal(size=(12, 2))
    values[:10, 1] = np.nan  # only two points have both variables
    values[0, 0] = np.nan  # and one point has neither
    with pytest.warns(UserWarning) as creation:
        d = CorrelationData(values, sigma=0.1)
    messages = " ".join(str(w.message) for w in creation)
    assert "weakly identified" in messages and "every variable missing" in messages
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim = simulate_data(d, np.zeros(2), np.random.default_rng(1), stds=np.ones(2))
    np.testing.assert_array_equal(sim.is_missing, d.is_missing)


def test_simulate_values_fills_every_entry():
    d = mixed_data()
    sim = simulate_values(d, np.zeros(3), np.random.default_rng(1), stds=np.ones(3))
    assert sim.shape == d.shape
    assert np.isfinite(sim).all()


def test_diagonal_covariance_matches_stds():
    d = mixed_data()
    mu = np.array([0.3, -1.0, 2.0])
    sd = np.array([1.5, 0.7, 2.0])
    a = simulate_values(d, mu, np.random.default_rng(5), stds=sd)
    b = simulate_values(d, mu, np.random.default_rng(5), cov=np.diag(sd**2))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


@pytest.mark.parametrize("nu", [None, 30.0])
def test_full_covariance_is_reproduced(nu):
    n = 20_000
    d = CorrelationData(np.zeros((n, 2)))
    mu = np.array([1.0, -2.0])
    cov = np.array([[4.0, 1.8], [1.8, 1.0]])  # correlation 0.9
    sim = simulate_values(d, mu, np.random.default_rng(7), cov=cov, nu=nu)
    np.testing.assert_allclose(sim.mean(axis=0), mu, atol=0.06)
    assert np.corrcoef(sim.T)[0, 1] == pytest.approx(0.9, abs=0.02)
    inflation = 1.0 if nu is None else nu / (nu - 2.0)
    np.testing.assert_allclose(np.cov(sim.T), cov * inflation, rtol=0.1)


def test_measurement_noise_is_two_piece():
    n = 40_000
    d = CorrelationData(np.zeros((n, 2)), sigma_lower=[0.5, 0.0], sigma_upper=[1.5, 0.0])
    # A negligible population scatter isolates the measurement noise.
    sim = simulate_values(d, np.zeros(2), np.random.default_rng(9), stds=[1e-9, 1.0])
    noise = sim[:, 0]
    # Quoted x (+1.5, -0.5): the measurement lies below the true value with probability
    # s_hi / (s_lo + s_hi) and scale s_hi, and above it with scale s_lo.
    assert np.mean(noise < 0) == pytest.approx(0.75, abs=0.01)
    assert np.sqrt(np.mean(noise[noise < 0] ** 2)) == pytest.approx(1.5, rel=0.05)
    assert np.sqrt(np.mean(noise[noise > 0] ** 2)) == pytest.approx(0.5, rel=0.05)
    # The exact variable has no noise: it is the population draw itself.
    assert np.std(sim[:, 1]) == pytest.approx(1.0, rel=0.03)


def test_singular_covariance_is_handled():
    d = CorrelationData(np.zeros((500, 2)))
    cov = np.array([[1.0, 1.0], [1.0, 1.0]])  # perfectly correlated: no Cholesky factor
    sim = simulate_values(d, np.zeros(2), np.random.default_rng(3), cov=cov)
    assert np.isfinite(sim).all()
    np.testing.assert_allclose(sim[:, 0], sim[:, 1], atol=1e-6)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "exactly one"),
        ({"stds": np.ones(3), "cov": np.eye(3)}, "exactly one"),
        ({"stds": np.ones(2)}, "stds must have shape"),
        ({"cov": np.eye(2)}, "cov must have shape"),
        ({"stds": np.ones(3), "error_scale": np.ones(2)}, "error_scale must have shape"),
    ],
)
def test_invalid_scale_arguments(kwargs, match):
    d = mixed_data()
    with pytest.raises(ValueError, match=match):
        simulate_values(d, np.zeros(3), np.random.default_rng(0), **kwargs)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("which", ["mu", "stds", "cov"])
def test_non_finite_parameters_are_rejected(which, bad):
    # Without the check the result would be a data set of NaN or inf: mu and stds enter
    # by plain arithmetic, a NaN covariance comes back as NaN from the eigendecomposition
    # that replaces a failed Cholesky factorisation, and an infinite variance passes the
    # factorisation.
    d = mixed_data()
    mu = np.zeros(3)
    kwargs = {"cov": np.eye(3)} if which == "cov" else {"stds": np.ones(3)}
    if which == "mu":
        mu[1] = bad
    elif which == "stds":
        kwargs["stds"][2] = bad
    else:
        kwargs["cov"][0, 0] = bad
    with pytest.raises(ValueError, match=f"{which} must be finite"):
        simulate_values(d, mu, np.random.default_rng(0), **kwargs)


def test_negative_stds_are_rejected():
    # A negative standard deviation gives the same Normal draws as its absolute value,
    # so it would pass unnoticed; it is always a mistake of the caller.
    d = mixed_data()
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="stds must not be negative"):
        simulate_values(d, np.zeros(3), rng, stds=[1.0, -0.5, 1.0])
    assert rng.integers(2**31) == np.random.default_rng(0).integers(2**31)
    # Zero is a valid (degenerate) population.
    sim = simulate_values(d, np.zeros(3), rng, stds=[1.0, 0.0, 1.0])
    assert np.isfinite(sim).all()


@pytest.mark.parametrize(
    ("cov", "match"),
    [
        ([[1.0, 0.5, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 1.0]], "symmetric"),
        ([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], "negative variance"),
        ([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "positive semi-definite"),
    ],
)
def test_matrices_that_are_not_covariances_are_rejected(cov, match):
    # The eigendecomposition that replaces a failed Cholesky factorisation clips
    # negative eigenvalues, and the factorisation reads one triangle only, so each of
    # these would otherwise simulate from a different population without any error.
    d = mixed_data()
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=match):
        simulate_values(d, np.zeros(3), rng, cov=cov)
    assert rng.integers(2**31) == np.random.default_rng(0).integers(2**31)


def test_rounding_error_in_a_covariance_is_accepted():
    # A posterior draw of a nearly singular covariance, rebuilt from its factor, is
    # symmetric and positive semi-definite only up to rounding.
    d = CorrelationData(np.zeros((50, 3)))
    a = np.array([[1.0, 0.0, 0.0], [0.7, 1e-9, 0.0], [0.3, 0.2, 0.5]])
    cov = a @ a.T
    cov[0, 1] *= 1 + 1e-13
    cov[1, 1] -= 1e-15
    sim = simulate_values(d, np.zeros(3), np.random.default_rng(1), cov=cov)
    assert np.isfinite(sim).all()


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0.0, -2.0, np.array([3.0, 4.0])])
@pytest.mark.parametrize("scale", ["stds", "cov"])
def test_invalid_nu_is_rejected(scale, bad):
    # rng.chisquare(nan) returns NaN without an error and rng.chisquare(inf) returns
    # inf, so the check has to come first; it must also leave the generator untouched.
    d = mixed_data()
    kwargs = {"cov": np.eye(3)} if scale == "cov" else {"stds": np.ones(3)}
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="nu must be a finite positive number"):
        simulate_values(d, np.zeros(3), rng, nu=bad, **kwargs)
    with pytest.raises(ValueError, match="nu must be a finite positive number"):
        simulate_data(d, np.zeros(3), rng, nu=bad, **kwargs)
    assert rng.integers(2**31) == np.random.default_rng(0).integers(2**31)


@pytest.mark.parametrize("nu", [0.5, 3, np.float64(4.5), np.array(2.0)])
def test_valid_nu_is_accepted(nu):
    d = mixed_data()
    sim = simulate_values(d, np.zeros(3), np.random.default_rng(0), stds=np.ones(3), nu=nu)
    assert np.isfinite(sim).all()


def test_invalid_mean_shape():
    d = mixed_data()
    with pytest.raises(ValueError, match="mu must have shape"):
        simulate_values(d, np.zeros(2), np.random.default_rng(0), stds=np.ones(3))


@pytest.mark.parametrize("robust", [True, False])
def test_null_pvalue_simulates_from_the_null_posterior(monkeypatch, robust):
    """``null_pvalue`` passes the mean, scales and ``nu`` of one null draw to the simulator.

    The fits are replaced, so the test follows the random stream of the method: the
    seed of the null fit, then per simulation the index of the posterior draw, the data
    set and the seed of its fit. A swapped or dropped argument in the call of the
    simulator changes the simulated data.

    Three different trees are involved, with different parameter values: the trace of
    the fit, the null posterior returned by the first replaced fit, and the tree
    returned by the fits of the simulated data sets. The simulated data have to come
    from the second.
    """
    d = mixed_data()
    bc = BayesianCorrelation(d, robust=robust)
    n_chain, n_draw, k = 2, 3, d.n_dim
    sample = np.arange(n_chain * n_draw, dtype=float).reshape(n_chain, n_draw)
    dims = ("chain", "draw", "feature")

    def tree(offset):
        # Every posterior draw and every variable has its own mean and scale.
        mu = offset + 100.0 * sample[..., None] + 10.0 * np.arange(k)
        sd = 1.0 + 0.0001 * abs(offset) + 0.1 * sample[..., None] + 0.01 * np.arange(k)
        nu = 3.0 + 0.001 * abs(offset) + sample
        variables = {"mu": (dims, mu), "chol_stds": (dims, sd)}
        if robust:
            variables["nu"] = (dims[:2], nu)
        return xr.DataTree.from_dict({"posterior": xr.Dataset(variables)}), mu, sd, nu

    fitted, *_ = tree(5000.0)
    null_posterior, mu, sd, nu = tree(0.0)
    refitted, *_ = tree(-7000.0)
    bc.trace = fitted

    seeds: list[int] = []
    fits: list[object] = []
    simulated: list[np.ndarray] = []
    built: list[dict] = []
    statistics_of: list[object] = []
    null_model, sim_model = object(), object()

    def fake_fit_model(model, **kwargs):
        seeds.append(kwargs["random_seed"])
        fits.append(model)
        return (null_posterior if model is null_model else refitted), None

    def fake_build_model(data, **kwargs):
        built.append(kwargs)
        if kwargs.get("independent"):
            return null_model, bc.info
        simulated.append(data.values.copy())
        return sim_model, bc.info

    def fake_set_model_values(model, info, data):
        assert model is sim_model
        simulated.append(data.values.copy())

    def fake_correlation_samples(idata, i, j):
        statistics_of.append(idata)
        return np.array([0.3 if idata is fitted else 0.5])

    monkeypatch.setattr(correlation_module, "fit_model", fake_fit_model)
    monkeypatch.setattr(correlation_module, "build_model", fake_build_model)
    monkeypatch.setattr(correlation_module, "set_model_values", fake_set_model_values)
    monkeypatch.setattr(correlation_module, "correlation_samples", fake_correlation_samples)

    n_sim = 4
    pvalue, stats = bc.null_pvalue(n_sim=n_sim, random_seed=11, return_null_distribution=True)

    rng = np.random.default_rng(11)
    expected_seeds = [int(rng.integers(2**31))]
    mu_s, sd_s, nu_s = mu.reshape(-1, k), sd.reshape(-1, k), nu.ravel()
    picked = []
    for sim in simulated:
        idx = int(rng.integers(n_chain * n_draw))
        picked.append(idx)
        expected = reference_null_simulation(
            d, mu_s[idx], sd_s[idx], nu_s[idx] if robust else None, rng
        )
        np.testing.assert_array_equal(sim, expected)
        expected_seeds.append(int(rng.integers(2**31)))
    assert len(simulated) == n_sim
    assert len(set(picked)) > 1  # more than one posterior draw was used
    assert seeds == expected_seeds
    # One fit of the null model, then one fit per simulated data set of one model.
    assert fits == [null_model] + [sim_model] * n_sim
    # Two models are built: the null model with independent variables, and the model
    # for the simulated data with a free correlation. Both follow the fitted model.
    assert len(built) == 2
    null_kwargs, sim_kwargs = built
    assert null_kwargs["independent"] is True
    assert not sim_kwargs.get("independent", False)
    assert sim_kwargs["mutable_values"] is True
    for kwargs in built:
        assert kwargs["robust"] == robust
        assert kwargs["transform"] is bc.info.transform
        assert kwargs["standardize"] == bc.standardize
        assert kwargs["error_scale"] == bc.error_scale
    # The observed statistic comes from the trace, the simulated ones from the refits,
    # and the null posterior is not used for a statistic.
    assert statistics_of[0] is fitted
    assert len(statistics_of) == n_sim + 1
    assert all(t is refitted for t in statistics_of[1:])
    np.testing.assert_array_equal(stats, 0.5)
    assert pvalue == 1.0


def test_error_scale_multiplies_the_noise():
    n = 40_000
    d = CorrelationData(np.zeros((n, 2)), sigma=[0.5, 0.5])
    kwargs = {"stds": [1e-9, 1e-9]}
    plain = simulate_values(d, np.zeros(2), np.random.default_rng(11), **kwargs)
    scaled = simulate_values(
        d, np.zeros(2), np.random.default_rng(11), error_scale=[3.0, 1.0], **kwargs
    )
    np.testing.assert_allclose(scaled[:, 0], 3.0 * plain[:, 0], atol=1e-7)
    np.testing.assert_allclose(scaled[:, 1], plain[:, 1], atol=1e-7)
    assert np.std(scaled[:, 0]) == pytest.approx(1.5, rel=0.03)


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0.0, -1.0])
def test_invalid_error_scale_is_rejected(bad):
    # A negative factor would flip the sides of the noise, and NaN would spread to
    # every uncertain entry. The check comes before any random number is drawn.
    d = mixed_data()
    factor = np.ones(3)
    factor[1] = bad
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="error_scale must be finite and positive"):
        simulate_values(d, np.zeros(3), rng, stds=np.ones(3), error_scale=factor)
    with pytest.raises(ValueError, match="error_scale must have shape"):
        simulate_values(d, np.zeros(3), rng, stds=np.ones(3), error_scale=np.ones(2))
    assert rng.integers(2**31) == np.random.default_rng(0).integers(2**31)


def test_apply_pattern_recensors_against_the_limits():
    d = mixed_data()
    sim = simulate_values(d, np.zeros(3), np.random.default_rng(13), stds=np.ones(3))
    # Put known values on the censored entries: column 0 has upper limits in rows 0-3,
    # column 2 lower limits in rows 4-6, and entry (20, 1) the interval (-0.5, 0.5).
    sim[:4, 0] = d.upper[:4, 0] + np.array([-1.0, 1.0, -0.1, 0.1])
    sim[4:7, 2] = d.lower[4:7, 2] + np.array([1.0, -1.0, 0.1])
    sim[20, 1] = 0.2
    values, censored = apply_pattern(d, sim)
    np.testing.assert_array_equal(censored[:4, 0], [True, False, True, False])
    np.testing.assert_array_equal(censored[4:7, 2], [True, False, True])
    assert censored[20, 1]
    assert censored.sum() == 5
    np.testing.assert_array_equal(values[censored], recorded_values(d)[censored])
    np.testing.assert_array_equal(np.isnan(values), d.is_missing)
    untouched = ~censored & ~d.is_missing
    np.testing.assert_array_equal(values[untouched], sim[untouched])

    sim[20, 1] = 0.7  # outside the interval: a measurement
    values, censored = apply_pattern(d, sim)
    assert not censored[20, 1] and values[20, 1] == 0.7


def test_recensored_entries_record_the_limit_not_the_stored_value():
    values = np.zeros((6, 2))
    lower = np.full((6, 2), np.nan)
    upper = np.full((6, 2), np.nan)
    values[0, 1], upper[0, 1] = 5.0, 3.0  # upper limit 3 stored with the value 5
    values[1, 1], lower[1, 1] = 1.0, 2.0  # lower limit 2 stored with the value 1
    values[2, 1], lower[2, 1], upper[2, 1] = 0.1, -0.5, 0.5  # interval with a value
    values[3, 1], lower[3, 1], upper[3, 1] = np.nan, -0.5, 0.5  # interval without
    censoring = np.zeros((6, 2), dtype=int)
    values[4, 1], censoring[4, 1] = 1.5, -1  # flagged upper limit: the value is the limit
    d = CorrelationData(values, lower=lower, upper=upper, censoring=censoring)
    np.testing.assert_array_equal(d.values[:2, 1], [5.0, 1.0])
    recorded = recorded_values(d)
    # The two intervals (-0.5, 0.5) are recorded by their midpoint, whether a value
    # was given with them (0.1) or not (stored as the upper bound 0.5).
    np.testing.assert_array_equal(d.values[2:4, 1], [0.1, 0.5])
    np.testing.assert_array_equal(recorded[:, 1], [3.0, 2.0, 0.0, 0.0, 1.5, 0.0])
    np.testing.assert_array_equal(recorded[:, 0], d.values[:, 0])
    assert recorded is not d.values and d.values[0, 1] == 5.0  # the data are not modified
    # Simulated measurements inside every censoring interval...
    sim = np.zeros((6, 2))
    sim[:5, 1] = [2.0, 4.0, 0.3, -0.2, 0.0]
    rep, censored = apply_pattern(d, sim)
    np.testing.assert_array_equal(censored[:, 1], [True, True, True, True, True, False])
    np.testing.assert_array_equal(rep[:, 1], recorded[:, 1])
    rep_k, censored_k, kind = apply_pattern(d, sim, return_kind=True)
    np.testing.assert_array_equal(rep_k, rep)
    np.testing.assert_array_equal(censored_k, censored)
    assert kind.dtype == np.int8
    np.testing.assert_array_equal(kind[:, 1], [-1, 1, 2, 2, -1, 0])
    np.testing.assert_array_equal(kind[:, 0], 0)
    # ...and outside: between the limit 3 and the stored 5 is a detection.
    sim[:5, 1] = [4.0, 1.5, 0.7, -0.9, 1.6]
    rep, censored, kind = apply_pattern(d, sim, return_kind=True)
    assert not censored.any() and not kind.any()
    np.testing.assert_array_equal(rep, sim)
    _, _, kind = apply_pattern(d, np.zeros((6, 2)), recensor=False, return_kind=True)
    assert not kind.any()


@pytest.mark.parametrize(
    ("value", "flag", "lower", "upper", "stored"),
    [
        (np.nan, 0, 1.0, 3.0, 3.0),  # no value: the upper bound is stored
        (1.0, 1, np.nan, 3.0, 1.0),  # a lower limit with upper=: the lower bound
        (2.5, 0, 1.0, 3.0, 2.5),  # a value inside the bounds
        (5.0, 0, 1.0, 3.0, 5.0),  # a value outside them (accepted with a warning)
    ],
)
def test_an_interval_is_recorded_by_its_midpoint(value, flag, lower, upper, stored):
    """However the interval (1, 3) is entered, it is recorded where plot_data puts it."""
    values = np.zeros((4, 2))
    values[0, 1] = value
    censoring = np.zeros((4, 2), dtype=int)
    censoring[0, 1] = flag
    lo = np.full((4, 2), np.nan)
    hi = np.full((4, 2), np.nan)
    lo[0, 1], hi[0, 1] = lower, upper
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*outside its bounds")
        d = CorrelationData(values, censoring=censoring, lower=lo, upper=hi)
    assert d.is_interval[0, 1] and (d.lower[0, 1], d.upper[0, 1]) == (1.0, 3.0)
    assert d.values[0, 1] == stored
    assert recorded_values(d)[0, 1] == 2.0
    sim = np.full((4, 2), 1.2)
    rep, censored = apply_pattern(d, sim)
    assert censored[0, 1] and rep[0, 1] == 2.0
    # A data set simulated for null_pvalue() keeps the stored value and does not
    # repeat the warning about it.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again = simulate_data(d, np.zeros(2), np.random.default_rng(0), stds=np.ones(2))
    assert again.values[0, 1] == stored and again.is_interval[0, 1]


def thresholded_data():
    """Exact data in two variables; the second has both thresholds and one limit of each kind."""
    values = np.zeros((8, 2))
    values[:, 1] = [0.0, 0.5, -0.5, 1.0, -1.0, 0.2, np.nan, 0.3]
    censoring = np.zeros((8, 2), dtype=int)
    censoring[3, 1] = 1  # lower limit at 1.0 = the saturation limit
    censoring[4, 1] = -1  # upper limit at -1.0 = the detection limit
    return CorrelationData(
        values,
        censoring=censoring,
        detection_limit=[np.nan, -1.0],
        saturation_limit=[np.nan, 1.0],
    )


def test_apply_pattern_censors_any_entry_beyond_its_threshold():
    d = thresholded_data()
    sim = np.zeros((8, 2))
    sim[:, 0] = np.linspace(-50.0, 50.0, 8)  # no thresholds: never censored
    sim[:, 1] = [-1.5, 1.5, 0.9, 0.0, 0.0, -1.0, -3.0, 1.0]
    rep, censored = apply_pattern(d, sim)
    assert not censored[:, 0].any()
    np.testing.assert_array_equal(rep[:, 0], sim[:, 0])
    # Measured entries become limits, limits become measurements, and a simulated value
    # on the threshold itself is a measurement. The missing entry stays missing.
    np.testing.assert_array_equal(
        censored[:, 1], [True, True, False, False, False, False, False, False]
    )
    np.testing.assert_array_equal(rep[:, 1], [-1.0, 1.0, 0.9, 0.0, 0.0, -1.0, np.nan, 1.0])
    # A limit of one kind can come back as a limit of the other kind.
    sim[3, 1], sim[4, 1] = -2.0, 2.0
    rep, censored = apply_pattern(d, sim)
    assert censored[3, 1] and censored[4, 1]
    assert rep[3, 1] == -1.0 and rep[4, 1] == 1.0
    # Without recensoring the thresholds are not applied.
    rep, censored = apply_pattern(d, sim, recensor=False)
    assert not censored.any()
    np.testing.assert_array_equal(rep[~d.is_missing], sim[~d.is_missing])


def test_simulate_data_ignores_the_thresholds():
    """``null_pvalue`` keeps the pattern of the data; its values may lie beyond the thresholds."""
    d = thresholded_data()
    sim = simulate_data(d, [0.0, 0.0], np.random.default_rng(3), stds=[1.0, 50.0])
    measured = d.is_observed[:, 1]
    assert (np.abs(sim.values[measured, 1]) > 1.0).any()
    np.testing.assert_array_equal(sim.censoring, d.censoring)
    assert np.isnan(sim.detection_limit[d.is_observed]).all()
    assert np.isnan(sim.saturation_limit[d.is_observed]).all()


def test_simulate_data_scales_the_noise_and_keeps_the_quoted_uncertainties():
    n = 20_000
    d = CorrelationData(np.zeros((n, 2)), sigma=[0.5, 0.2])
    kwargs = {"stds": [1e-9, 1e-9]}
    plain = simulate_data(d, np.zeros(2), np.random.default_rng(11), **kwargs)
    scaled = simulate_data(
        d, np.zeros(2), np.random.default_rng(11), error_scale=[3.0, 1.0], **kwargs
    )
    np.testing.assert_allclose(scaled.values[:, 0], 3.0 * plain.values[:, 0], atol=1e-7)
    np.testing.assert_array_equal(scaled.values[:, 1], plain.values[:, 1])
    for sim in (plain, scaled):
        np.testing.assert_array_equal(sim.sigma_lower, d.sigma_lower)
        np.testing.assert_array_equal(sim.sigma_upper, d.sigma_upper)
    with pytest.raises(ValueError, match="error_scale must be finite and positive"):
        simulate_data(d, np.zeros(2), np.random.default_rng(11), error_scale=[0.0, 1.0], **kwargs)


def test_apply_pattern_without_recensoring():
    d = mixed_data()
    sim = simulate_values(d, np.zeros(3), np.random.default_rng(13), stds=np.ones(3))
    values, censored = apply_pattern(d, sim, recensor=False)
    assert not censored.any()
    np.testing.assert_array_equal(np.isnan(values), d.is_missing)
    np.testing.assert_array_equal(values[~d.is_missing], sim[~d.is_missing])


def test_apply_pattern_checks_the_shape():
    d = mixed_data()
    with pytest.raises(ValueError, match="sim must have shape"):
        apply_pattern(d, np.zeros((3, 3)))


def test_replicated_data_is_a_data_set_with_the_limits_it_was_censored_at():
    values = np.array([[0.0, 0.8], [1.0, 2.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.5], [5.0, np.nan]])
    censoring = np.zeros((6, 2), dtype=int)
    censoring[2:4, 1] = -1  # two upper limits at 1.0
    lower = np.full((6, 2), np.nan)
    upper = np.full((6, 2), np.nan)
    lower[4, 0], upper[4, 0] = 3.5, 4.5  # an interval
    detection = np.full((6, 2), np.nan)
    detection[:2, 1] = 0.5
    cd = CorrelationData(
        values,
        sigma=[0.0, 0.2],
        censoring=censoring,
        lower=lower,
        upper=upper,
        detection_limit=detection,
        saturation_limit=[np.nan, 3.0],
    )
    sim = np.array([[0.1, 0.2], [1.1, 3.5], [2.1, 0.4], [3.1, 1.7], [4.2, 3.2], [5.1, 9.0]])
    rep, censored, kind = apply_pattern(cd, sim, return_kind=True)
    np.testing.assert_array_equal(kind[:, 1], [-1, 1, -1, 0, 1, 0])
    np.testing.assert_array_equal(censored, kind != 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        new = replicated_data(cd, rep, kind)
    np.testing.assert_array_equal(new.censoring[:, 1], [-1, 1, -1, 0, 1, 0])
    np.testing.assert_array_equal(new.censoring[:, 0], [0, 0, 0, 0, 2, 0])
    # Each limit is the number the entry was censored at: a threshold of the input
    # for its measured entries, its own limit for an upper limit, both bounds for an
    # interval.
    np.testing.assert_array_equal(new.upper[[0, 2], 1], [0.5, 1.0])
    np.testing.assert_array_equal(new.lower[[1, 4], 1], [3.0, 3.0])
    assert (new.lower[4, 0], new.upper[4, 0]) == (3.5, 4.5)
    # An upper limit of the input that was detected this time is a measurement.
    assert new.is_observed[3, 1] and new.values[3, 1] == 1.7
    assert new.is_missing[5, 1] and new.values[0, 0] == 0.1
    np.testing.assert_array_equal(new.sigma_lower, cd.sigma_lower)
    assert new.names == cd.names
    # The thresholds are those of the input, so its replicates follow the same rule.
    np.testing.assert_array_equal(new.detection_limit[:2, 1], [0.5, 0.5])
    assert new.detection_limit[3, 1] == 1.0  # the limit the entry had as an upper limit
    np.testing.assert_array_equal(new.saturation_limit[:4, 1], [3.0, 3.0, 3.0, 3.0])
    again, _, kind_again = apply_pattern(new, sim, return_kind=True)
    np.testing.assert_array_equal(kind_again, kind)
    np.testing.assert_array_equal(again, rep)
    with pytest.raises(ValueError, match="must have shape"):
        replicated_data(cd, rep[:3], kind[:3])


def test_simulated_data_sets_keep_the_statement_about_bare_limits():
    # Limits without an uncertainty in a variable whose other entries have one,
    # declared to be limits on the true values: the data sets that are simulated
    # from the input say the same, so that their own replicates are not flagged.
    values = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 2.5], [3.0, 1.9], [4.0, 3.2], [5.0, 2.2]])
    censoring = np.zeros((6, 2), dtype=int)
    censoring[:2, 1] = -1
    sigma = np.full((6, 2), 0.2)
    sigma[:2, 1] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cd = CorrelationData(
            values,
            sigma=sigma,
            censoring=censoring,
            detection_limit=[np.nan, 1.0],
            limits_apply_to_true_value=[False, True],
        )
        rng = np.random.default_rng(3)
        sim = simulate_values(cd, [2.0, 2.0], rng, stds=[1.0, 1.0])
        rep, _, kind = apply_pattern(cd, sim, return_kind=True)
        new = replicated_data(cd, rep, kind)
        null = simulate_data(cd, [2.0, 2.0], rng, stds=[1.0, 1.0])
    for made in (new, null):
        np.testing.assert_array_equal(made.limits_apply_to_true_value, [False, True])
        assert not made.limits_without_uncertainty.any()
    assert cd.thresholds_known.all() and new.thresholds_known.all()
