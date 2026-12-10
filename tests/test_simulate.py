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
from pybaycor._simulate import simulate_data, simulate_values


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
    ],
)
def test_invalid_scale_arguments(kwargs, match):
    d = mixed_data()
    with pytest.raises(ValueError, match=match):
        simulate_values(d, np.zeros(3), np.random.default_rng(0), **kwargs)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("which", ["mu", "stds", "cov"])
def test_non_finite_parameters_are_rejected(which, bad):
    # numpy.linalg.cholesky returns NaN for a NaN matrix instead of raising, so without
    # the check the result would be a data set of NaN.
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


def test_invalid_mean_shape():
    d = mixed_data()
    with pytest.raises(ValueError, match="mu must have shape"):
        simulate_values(d, np.zeros(2), np.random.default_rng(0), stds=np.ones(3))


def test_null_pvalue_simulates_from_the_null_posterior(monkeypatch):
    """``null_pvalue`` passes the mean, scales and ``nu`` of one null draw to the simulator.

    The fits are replaced, so the test follows the random stream of the method: the
    seed of the null fit, then per simulation the index of the posterior draw, the data
    set and the seed of its fit. A swapped or dropped argument in the call of the
    simulator changes the simulated data.
    """
    d = mixed_data()
    bc = BayesianCorrelation(d, robust=True)
    n_chain, n_draw, k = 2, 3, d.n_dim
    sample = np.arange(n_chain * n_draw, dtype=float).reshape(n_chain, n_draw)
    # Every posterior draw and every variable has its own mean and scale.
    mu = 100.0 * sample[..., None] + 10.0 * np.arange(k)
    sd = 1.0 + 0.1 * sample[..., None] + 0.01 * np.arange(k)
    nu = 3.0 + sample
    dims = ("chain", "draw", "feature")
    null_posterior = xr.DataTree.from_dict(
        {"posterior": xr.Dataset({"mu": (dims, mu), "chol_stds": (dims, sd), "nu": (dims[:2], nu)})}
    )
    bc.trace = null_posterior  # only has to exist: the statistics are replaced below

    seeds: list[int] = []
    simulated: list[np.ndarray] = []
    built: list[dict] = []

    def fake_fit_model(model, **kwargs):
        seeds.append(kwargs["random_seed"])
        return null_posterior, None

    def fake_build_model(data, **kwargs):
        built.append(kwargs)
        if kwargs.get("mutable_values"):
            simulated.append(data.values.copy())
        return object(), bc.info

    def fake_set_model_values(model, info, data):
        simulated.append(data.values.copy())

    monkeypatch.setattr(correlation_module, "fit_model", fake_fit_model)
    monkeypatch.setattr(correlation_module, "build_model", fake_build_model)
    monkeypatch.setattr(correlation_module, "set_model_values", fake_set_model_values)
    monkeypatch.setattr(correlation_module, "correlation_samples", lambda *a: np.array([0.3]))

    n_sim = 4
    pvalue, stats = bc.null_pvalue(n_sim=n_sim, random_seed=11, return_null_distribution=True)

    rng = np.random.default_rng(11)
    expected_seeds = [int(rng.integers(2**31))]
    mu_s, sd_s, nu_s = mu.reshape(-1, k), sd.reshape(-1, k), nu.ravel()
    picked = []
    for sim in simulated:
        idx = int(rng.integers(n_chain * n_draw))
        picked.append(idx)
        expected = reference_null_simulation(d, mu_s[idx], sd_s[idx], nu_s[idx], rng)
        np.testing.assert_array_equal(sim, expected)
        expected_seeds.append(int(rng.integers(2**31)))
    assert len(simulated) == n_sim
    assert len(set(picked)) > 1  # more than one posterior draw was used
    assert seeds == expected_seeds
    assert built[0].get("independent") is True  # the null model
    assert pvalue == 1.0 and stats.shape == (n_sim,)
