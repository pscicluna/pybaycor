"""Tests for :mod:`pybaycor.stats`."""

from __future__ import annotations

import warnings

import arviz as az
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import stats as sps
from scipy.integrate import quad

from pybaycor.stats import (
    BayesFactorDetails,
    BayesFactorWarning,
    _density_bound,
    _fisher_density,
    _kernel_density,
    _local_bound,
    _plain_value,
    bayes_factor,
    correlation_samples,
    correlation_summary,
    lkj_marginal_density,
    prob_outside_rope,
)


# -------------------------------------------------------------------- LKJ prior
class TestLKJMarginal:
    @pytest.mark.parametrize("eta", [1.0, 2.0, 5.0, 0.5])
    @pytest.mark.parametrize("n_dim", [2, 3, 6])
    def test_integrates_to_one(self, eta, n_dim):
        total, _ = quad(lambda r: float(lkj_marginal_density(r, eta, n_dim)), -1.0, 1.0)
        assert total == pytest.approx(1.0, abs=1e-6)

    @pytest.mark.parametrize("eta", [1.0, 2.0, 5.0])
    def test_symmetric(self, eta):
        r = np.linspace(-0.95, 0.95, 39)
        d = lkj_marginal_density(r, eta, 3)
        np.testing.assert_allclose(d, d[::-1])
        assert (d >= 0).all()

    def test_uniform_for_eta_one_in_2d(self):
        # LKJ(1) on a 2x2 matrix is uniform on (-1, 1).
        r = np.linspace(-0.9, 0.9, 7)
        np.testing.assert_allclose(lkj_marginal_density(r, 1.0, 2), 0.5)

    def test_larger_eta_concentrates_at_zero(self):
        assert lkj_marginal_density(0.0, 5.0, 2) > lkj_marginal_density(0.0, 2.0, 2)
        assert lkj_marginal_density(0.8, 5.0, 2) < lkj_marginal_density(0.8, 2.0, 2)

    def test_matches_beta_formula(self):
        eta, n_dim = 2.0, 4
        a = eta - 1 + n_dim / 2
        r = np.array([-0.5, 0.0, 0.3])
        np.testing.assert_allclose(
            lkj_marginal_density(r, eta, n_dim), 0.5 * sps.beta(a, a).pdf((r + 1) / 2)
        )

    @pytest.mark.parametrize(
        ("n_dim", "eta", "size"),
        [
            (2, 1.0, 100_000),
            (2, 2.0, 100_000),
            (3, 1.0, 100_000),
            (3, 2.0, 100_000),
            (4, 1.0, 200_000),
            (4, 2.0, 200_000),
            (5, 1.0, 600_000),
        ],
    )
    def test_is_the_marginal_of_the_lkj_density(self, n_dim, eta, size):
        # From the definition and nothing else: the LKJ(eta) density of a correlation
        # matrix is proportional to det(R)^(eta - 1). Draw every coefficient uniformly,
        # keep the positive definite matrices, weight them by that power, and compare
        # the second moment of each coefficient with that of Beta(a, a),
        # E[r^2] = 1 / (2a + 1). The tolerance is four standard errors, and at most
        # half the gap to a +- 1/2: a wrong exponent in a would fail.
        rng = np.random.default_rng(0)
        upper = np.triu_indices(n_dim, 1)
        corr = np.zeros((size, n_dim, n_dim))
        corr[:, upper[0], upper[1]] = rng.uniform(-1.0, 1.0, size=(size, upper[0].size))
        corr += corr.transpose(0, 2, 1) + np.eye(n_dim)
        corr = corr[np.linalg.eigvalsh(corr)[:, 0] > 0.0]
        weight = np.linalg.det(corr) ** (eta - 1.0)
        weight /= weight.sum()
        a = eta - 1.0 + n_dim / 2.0
        second = 1.0 / (2.0 * a + 1.0)
        gap = min(1.0 / (2.0 * a) - second, second - 1.0 / (2.0 * a + 2.0))
        r_squared = corr[:, upper[0], upper[1]] ** 2
        moment = weight @ r_squared
        se = np.sqrt(weight**2 @ (r_squared - moment) ** 2)
        assert 4.0 * se.max() < 0.5 * gap
        assert np.all(np.abs(moment - second) < 4.0 * se)
        # The density at zero, which is what the Bayes factor divides by: the weighted
        # share of |r| < 0.05, over the width of that interval.
        near = (np.abs(corr[:, upper[0], upper[1]]) < 0.05).astype(float)
        share = weight @ near
        se_share = np.sqrt(weight**2 @ (near - share) ** 2)
        expected = quad(lambda r: float(lkj_marginal_density(r, eta, n_dim)), -0.05, 0.05)[0]
        assert np.all(np.abs(share - expected) < 4.0 * se_share)
        assert se_share.max() < 0.1 * expected

    def test_scalar_and_array_inputs(self):
        assert np.ndim(lkj_marginal_density(0.1, 2.0, 2)) == 0
        assert lkj_marginal_density(np.zeros((2, 3)), 2.0, 2).shape == (2, 3)


# ----------------------------------------------------------------- Bayes factor
class TestBayesFactor:
    def test_far_from_zero_is_large(self, rng):
        # No draw is near zero: there is no estimate, and the lower bound is large.
        samples = rng.normal(0.8, 0.03, size=4000)
        res = bayes_factor(samples, eta=2.0, n_dim=2, details=True)
        assert np.isnan(res.bf10) and res.bf10_lower > 100

    def test_prior_like_posterior_is_near_one(self, rng):
        # Samples drawn from the prior itself give BF ~ 1 (up to KDE error).
        eta, n_dim = 2.0, 2
        a = eta - 1 + n_dim / 2
        samples = 2 * rng.beta(a, a, size=20000) - 1
        bf = bayes_factor(samples, eta=eta, n_dim=n_dim)
        assert 0.7 < bf < 1.4

    def test_concentrated_at_zero_favours_null(self, rng):
        samples = rng.normal(0.0, 0.05, size=4000)
        assert bayes_factor(samples, eta=2.0, n_dim=2) < 0.2

    def test_tiny_sample_is_nan(self, rng):
        assert np.isnan(bayes_factor(rng.normal(size=9), eta=2.0, n_dim=2))
        assert np.isnan(bayes_factor(np.array([]), eta=2.0, n_dim=2))

    @pytest.mark.parametrize("method", ["fisher", "kde"])
    @pytest.mark.parametrize("value", [0.3, 1.0, -1.0])
    def test_degenerate_sample_is_nan(self, method, value):
        assert np.isnan(bayes_factor(np.full(50, value), eta=2.0, n_dim=2, method=method))

    @pytest.mark.parametrize("method", ["fisher", "kde"])
    def test_nan_samples_raise(self, rng, method):
        samples = rng.normal(0.3, 0.1, size=100)
        samples[7] = np.nan
        with pytest.raises(ValueError, match="samples contain NaN"):
            bayes_factor(samples, eta=2.0, n_dim=2, method=method)

    def test_ref_val(self, rng):
        samples = rng.normal(0.5, 0.05, size=4000)
        assert bayes_factor(samples, eta=2.0, n_dim=2, ref_val=0.5) < 1.0
        far = bayes_factor(samples, eta=2.0, n_dim=2, ref_val=0.0, details=True)
        assert np.isnan(far.bf10) and far.bf10_lower > 10

    def test_accepts_2d_input(self, rng):
        samples = rng.normal(0.5, 0.05, size=(4, 1000))
        assert np.isfinite(bayes_factor(samples, eta=2.0, n_dim=2, ref_val=0.5))

    @pytest.mark.parametrize("method", ["fisher", "kde"])
    def test_methods_share_the_basic_behaviour(self, rng, method):
        kw = {"eta": 2.0, "n_dim": 2, "method": method}
        assert bayes_factor(rng.normal(0.0, 0.05, size=4000), **kw) < 0.2
        assert 1.5 < bayes_factor(rng.normal(0.125, 0.05, size=4000), **kw) < 6  # true: 3.4
        far = bayes_factor(rng.normal(0.8, 0.03, size=4000), details=True, **kw)
        assert (far.bf10 if method == "kde" else far.bf10_lower) > 100
        assert np.isnan(bayes_factor(rng.normal(size=9), **kw))
        assert np.isnan(bayes_factor(np.full(50, 0.3), **kw))

    def test_fisher_is_the_default(self, rng):
        samples = np.tanh(rng.normal(0.3, 0.15, size=4000))
        default = bayes_factor(samples, eta=2.0, n_dim=2)
        assert np.isfinite(default)
        assert default == bayes_factor(samples, eta=2.0, n_dim=2, method="fisher")
        assert default != bayes_factor(samples, eta=2.0, n_dim=2, method="kde")

    def test_invalid_arguments(self, rng):
        samples = rng.normal(0.0, 0.1, size=100)
        with pytest.raises(ValueError, match="method must be"):
            bayes_factor(samples, eta=2.0, n_dim=2, method="normal")
        for ref in (1.0, -1.0, 1.5, np.nan):
            with pytest.raises(ValueError, match="ref_val must lie inside"):
                bayes_factor(samples, eta=2.0, n_dim=2, ref_val=ref)

    @pytest.mark.parametrize("ess", [np.nan, 0.0, -3.0, np.inf, True, "40"])
    @pytest.mark.parametrize("method", ["fisher", "kde"])
    def test_invalid_ess_raises(self, rng, ess, method):
        # It used to fail with "cannot convert float NaN to integer", or to count a
        # zero or negative value as a single draw.
        samples = rng.normal(0.0, 0.1, size=100)
        with pytest.raises(ValueError, match="ess must be a positive"):
            bayes_factor(samples, eta=2.0, n_dim=2, ess=ess, method=method)

    def test_numerically_zero_density(self, rng):
        # Zero is hundreds of standard deviations from the draws. The kernel estimate
        # on rho is numerically zero and gives an infinite Bayes factor; the default
        # gives no estimate, the finite lower bound that 2000 draws can show, and an
        # extrapolated value that is finite because it is a logarithm (the value
        # itself, 10 to the power of some twenty thousand, is not a float).
        samples = np.tanh(rng.normal(3.0, 0.01, size=2000))
        assert bayes_factor(samples, eta=2.0, n_dim=2, method="kde") == np.inf
        old = bayes_factor(samples, eta=2.0, n_dim=2, method="kde", details=True)
        assert old.bf10 == np.inf and old.log10_bf10_extrapolated == np.inf
        res = bayes_factor(samples, eta=2.0, n_dim=2, details=True)
        assert np.isnan(res.bf10)
        assert 100 < res.bf10_lower < 1000
        assert np.isfinite(res.log10_bf10_extrapolated)
        assert res.log10_bf10_extrapolated > 1e4

    def test_details(self, rng):
        bulk = bayes_factor(rng.normal(0.1, 0.1, size=2000), eta=2.0, n_dim=2, details=True)
        assert isinstance(bulk, BayesFactorDetails)
        assert bulk._fields == ("bf10", "bf10_lower", "log10_bf10_extrapolated", "n_local")
        assert all(type(v) is float for v in bulk)
        assert np.isfinite(bulk.bf10) and np.isnan(bulk.bf10_lower)
        assert bulk.log10_bf10_extrapolated == pytest.approx(np.log10(bulk.bf10), abs=1e-12)
        assert bulk.n_local > 100
        tail = bayes_factor(rng.normal(0.7, 0.05, size=2000), eta=2.0, n_dim=2, details=True)
        assert np.isnan(tail.bf10) and np.isfinite(tail.bf10_lower) and tail.n_local < 1.0
        assert tail.log10_bf10_extrapolated > np.log10(tail.bf10_lower) + 2
        for method in ("fisher", "kde"):
            few = bayes_factor(rng.normal(size=9), eta=2.0, n_dim=2, details=True, method=method)
            assert all(np.isnan(v) for v in few)
        old = bayes_factor(
            rng.normal(0.7, 0.05, 2000), eta=2.0, n_dim=2, method="kde", details=True
        )
        # The kernel estimate on rho never gives a bound, whatever it returns.
        assert np.isnan(old.bf10_lower) and np.isnan(old.n_local)
        assert old.log10_bf10_extrapolated == pytest.approx(np.log10(old.bf10))

    def test_plain_value_is_the_bound_where_there_is_no_estimate(self, rng):
        # Without details the return value is the estimate. Where the draws support
        # only a lower bound it is that bound, and a warning says that it is one: a
        # threshold that the bound passes is passed by the Bayes factor, where nan
        # would fail every comparison for the strongest correlations.
        samples = rng.normal(0.7, 0.05, size=2000)
        res = bayes_factor(samples, eta=2.0, n_dim=2, details=True)
        with pytest.warns(BayesFactorWarning, match=r"lower bound .*97\.5%") as record:
            plain = bayes_factor(samples, eta=2.0, n_dim=2)
        assert len(record) == 1
        assert plain == res.bf10_lower and plain > 10 and type(plain) is float
        assert f"{res.bf10_lower:.3g}" in str(record[0].message)
        # The warning points at the caller, and can be filtered by its class.
        assert record[0].filename == __file__
        assert issubclass(BayesFactorWarning, UserWarning)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.simplefilter("ignore", BayesFactorWarning)
            assert bayes_factor(samples, eta=2.0, n_dim=2) == plain
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # No warning with details, where an estimate exists, or for the old estimator.
            bayes_factor(samples, eta=2.0, n_dim=2, details=True)
            assert bayes_factor(samples, eta=2.0, n_dim=2, ref_val=0.7) < 1
            assert bayes_factor(samples, eta=2.0, n_dim=2, method="kde") > 1e6
            assert np.isnan(bayes_factor(samples[:9], eta=2.0, n_dim=2))

    def test_estimate_and_bound_are_never_both_given(self, rng):
        # Moving the null value from the mode into the tail: first estimates, then
        # bounds, and at every null value exactly one of the two. The bound just beyond
        # the switch is smaller than the estimate just before it (it is a different
        # quantity), which the single column of the first version showed as a Bayes
        # factor that fell as the null value receded.
        samples = np.tanh(rng.normal(0.5, 0.15, size=4000))
        refs = np.tanh(np.linspace(0.5, -0.3, 161))
        res = [bayes_factor(samples, eta=2.0, n_dim=2, ref_val=r, details=True) for r in refs]
        est = np.array([r.bf10 for r in res])
        low = np.array([r.bf10_lower for r in res])
        assert np.all(np.isfinite(est) != np.isfinite(low))
        first = int(np.isnan(est).argmax())
        assert 0 < first < refs.size - 1
        assert np.isfinite(est[:first]).all() and np.isnan(est[first:]).all()
        assert 0.2 * est[first - 1] < low[first] < est[first - 1]
        # The extrapolated column has a value throughout and does not step down there.
        ext = np.array([r.log10_bf10_extrapolated for r in res])
        assert np.all(np.isfinite(ext))
        np.testing.assert_allclose(ext[:first], np.log10(est[:first]), atol=1e-12)
        assert np.all(ext[first:] >= np.log10(low[first:]) - 1e-12)
        assert ext[first] > ext[first - 1] - 0.3


# ------------------------------------------------- density on the Fisher z scale
def _kde_density(samples, ref_val):
    return float(sps.gaussian_kde(samples).evaluate([ref_val])[0])


def _on_z(dist):
    """Correlation whose Fisher transform has the distribution ``dist``, and its density."""
    return (
        lambda rng, size: np.tanh(dist.rvs(size=size, random_state=rng)),
        lambda r: float(dist.pdf(np.arctanh(r)) / (1.0 - r**2)),
    )


def _normal_z(mean, sd):
    return _on_z(sps.norm(mean, sd))


def _student_z(nu, n_scales, scale=0.15):
    """Student-t on the z scale, centred ``n_scales`` scale units from zero."""
    return _on_z(sps.t(nu, loc=n_scales * scale, scale=scale))


def _scaled_beta(a, b):
    """``2 * Beta(a, b) - 1``, and its density."""
    dist = sps.beta(a, b)
    return (
        lambda rng, size: 2.0 * dist.rvs(size=size, random_state=rng) - 1.0,
        lambda r: float(0.5 * dist.pdf(0.5 * (r + 1.0))),
    )


def _jeffreys(n, r):
    """Jeffreys' approximate posterior of rho for a sample correlation ``r`` of ``n`` points.

    ``p(rho) ∝ (1 - rho^2)^((n-1)/2) / (1 - rho r)^(n-3/2)``, normalised and inverted
    on a fine grid. On the Fisher scale it is close to Normal around its mode, but its
    tail towards zero decays exponentially, more slowly than a Normal tail.
    """
    grid = np.linspace(-1.0 + 1e-9, 1.0 - 1e-9, 200001)
    logp = 0.5 * (n - 1) * np.log1p(-(grid**2)) - (n - 1.5) * np.log1p(-grid * r)
    dens = np.exp(logp - logp.max())
    step = grid[1] - grid[0]
    dens /= dens.sum() * step
    cdf = np.cumsum(dens) * step
    return (
        lambda rng, size: np.interp(rng.uniform(size=size), cdf, grid),
        lambda x: float(np.interp(x, grid, dens)),
    )


def _mixture_z(*components):
    """Mixture of Normals on the Fisher z scale, ``(weight, mean, sd)`` each, and its density."""
    weights = np.array([c[0] for c in components])
    means = np.array([c[1] for c in components])
    sds = np.array([c[2] for c in components])

    def sampler(rng, size):
        which = rng.choice(len(components), size=size, p=weights)
        return np.tanh(rng.normal(means[which], sds[which]))

    def density(r):
        z = np.arctanh(r)
        return float(np.sum(weights * sps.norm(means, sds).pdf(z)) / (1.0 - r**2))

    return sampler, density


def _ar1_z(mean, sd, phi):
    """Autocorrelated draws whose Fisher transform is marginally Normal, and their density."""

    def sampler(rng, size):
        from scipy.signal import lfilter

        noise = rng.normal(size=size) * np.sqrt(1.0 - phi**2)
        noise[0] = rng.normal()
        return np.tanh(mean + sd * lfilter([1.0], [1.0, -phi], noise))

    return sampler, _normal_z(mean, sd)[1]


def _density(samples, ref_val, ess=None):
    """Density at ``ref_val`` as the Fisher estimator gives it, not in logarithms.

    Returns the estimate, or the upper bound where there is no estimate; whether it is
    a bound; the extrapolated density; and the effective number of draws there.
    """
    log_dens, log_bound, log_ext, n_local = _fisher_density(samples, ref_val, ess)
    is_bound = bool(np.isnan(log_dens) and not np.isnan(log_bound))
    assert np.isnan(n_local) or (np.isnan(log_dens) != np.isnan(log_bound))
    value = log_bound if is_bound else log_dens
    return float(np.exp(value)), is_bound, float(np.exp(log_ext)), n_local


def _log10_errors(case, ref_val, n_draws=4000, n_rep=12, seed=11, ess=None):
    """Errors of the estimates of the density over independent samples, in dex.

    Returns log10(estimate / truth) for the kernel estimate on rho (the estimator of
    pybaycor 0.3), for the Fisher estimate or bound, and for the extrapolation, and
    whether the Fisher value is a bound.
    """
    sampler, density = case
    truth = density(ref_val)
    rng = np.random.default_rng(seed)
    out = np.empty((n_rep, 3))
    is_bound = np.empty(n_rep, dtype=bool)
    for k in range(n_rep):
        samples = sampler(rng, n_draws)
        dens, is_bound[k], extrapolated, _ = _density(samples, ref_val, ess)
        with np.errstate(divide="ignore"):
            out[k] = np.log10(
                np.array([_kde_density(samples, ref_val), dens, extrapolated]) / truth
            )
    return out[:, 0], out[:, 1], out[:, 2], is_bound


class TestFisherDensity:
    """The density estimate behind ``bayes_factor(method="fisher")``, where it is an estimate.

    Samples come from distributions of rho whose density is known, so the error of the
    estimate is known without any model fit. Errors are in dex, log10(estimate/truth).
    """

    @pytest.mark.parametrize(
        ("case", "ref_val"),
        [
            pytest.param(_normal_z(0.0, 0.15), 0.0, id="normal-z-mode"),
            pytest.param(_normal_z(0.3, 0.15), 0.0, id="normal-z-2sd"),
            pytest.param(_normal_z(0.6, 0.2), 0.45, id="normal-z-nonzero-ref"),
            pytest.param(_jeffreys(20, 0.0), 0.0, id="jeffreys-mode"),
            pytest.param(_jeffreys(50, 0.3), 0.0, id="jeffreys-2sd"),
            pytest.param(_student_z(3, 2), 0.0, id="student-t3-2-scales"),
            pytest.param(_scaled_beta(3, 3), 0.0, id="beta-broad"),
            pytest.param(_scaled_beta(8, 2), 0.0, id="beta-skewed"),
            pytest.param(_scaled_beta(30, 1.5), 0.9, id="beta-at-boundary"),
            pytest.param(_scaled_beta(1.2, 60), -0.95, id="beta-at-lower-boundary"),
        ],
    )
    def test_accurate_where_draws_surround_the_point(self, case, ref_val):
        # In the bulk both estimators are kernel estimates and both are good: within
        # 0.15 dex (40%) in every sample. This also checks the Jacobian, for null
        # values other than zero. Nothing is marked as a bound.
        kde, fisher, extrapolated, is_bound = _log10_errors(case, ref_val)
        assert not is_bound.any()
        assert np.abs(fisher).max() < 0.15
        assert np.abs(kde).max() < 0.15
        assert abs(np.median(fisher)) < 0.07
        np.testing.assert_array_equal(extrapolated, fisher)

    def test_better_than_the_kernel_estimate_on_rho_next_to_a_boundary(self, rng):
        # A uniform prior sample, null value 0.97: the kernel estimate on rho loses the
        # probability mass that its kernels put beyond +1, and overstates the Bayes
        # factor (which is 1) by two thirds. The Fisher scale has no boundary.
        fisher, kde = [], []
        for _ in range(10):
            samples = rng.uniform(-1.0, 1.0, size=4000)
            kw = {"eta": 1.0, "n_dim": 2, "ref_val": 0.97}
            fisher.append(bayes_factor(samples, **kw))
            kde.append(bayes_factor(samples, method="kde", **kw))
        assert np.median(fisher) == pytest.approx(1.0, abs=0.15)
        assert np.median(kde) > 1.4

    def test_estimate_passes_into_a_bound_without_a_large_step(self, rng):
        # Moving the null value from the bulk into the tail: the density steps up by
        # the safety factor of the bound where it stops being an estimate (by a factor
        # of about two; less than ten), and nowhere else by more.
        samples = np.tanh(rng.normal(0.5, 0.15, size=4000))
        refs = np.tanh(np.linspace(0.5, -0.3, 161))
        res = [_density(samples, r) for r in refs]
        logd = np.log10([r[0] for r in res])
        is_bound = np.array([r[1] for r in res])
        first = int(is_bound.argmax())
        assert 0 < first < refs.size - 1
        assert not is_bound[:first].any() and is_bound[first:].all()
        assert np.all(np.isfinite(logd))
        assert np.abs(np.diff(logd)).max() < 1.0
        assert 0.0 < logd[first] - logd[first - 1] < 1.0
        assert logd[-1] < logd[first] - 0.5  # the bound falls as the null value recedes

    def test_mirror_symmetry(self, rng):
        samples = np.tanh(rng.normal(0.7, 0.15, size=3000))
        for ref in (0.0, 0.2, 0.6):
            mirrored = _density(-samples, -ref)
            direct = _density(samples, ref)
            assert mirrored[1] == direct[1]
            np.testing.assert_allclose(mirrored[0], direct[0], rtol=1e-9)
            np.testing.assert_allclose(mirrored[2], direct[2], rtol=1e-9)

    def test_draws_on_the_boundary_do_not_widen_the_kernel(self, rng):
        # A draw at exactly +1 has an enormous Fisher transform. The bandwidth uses the
        # interquartile range as well as the standard deviation, so one such draw in
        # 4000 changes a Bayes factor in the bulk by less than half a per cent.
        samples = np.tanh(rng.normal(0.3, 0.15, size=4000))
        spoiled = samples.copy()
        spoiled[0] = 1.0
        kw = {"eta": 2.0, "n_dim": 2}
        assert bayes_factor(spoiled, **kw) == pytest.approx(bayes_factor(samples, **kw), rel=5e-3)

    def test_many_draws_on_the_boundary(self, rng):
        # A sixth of the draws clipped to +1, null value at the mode of the rest: the
        # density there is the density of the unclipped Normal, within 15%.
        samples = np.clip(rng.normal(0.9, 0.1, size=4000), -1.0, 1.0)
        assert np.mean(samples == 1.0) > 0.1
        dens, is_bound, _, _ = _density(samples, 0.9)
        assert not is_bound
        assert dens == pytest.approx(sps.norm(0.9, 0.1).pdf(0.9), rel=0.15)


# Null values that the draws do not reach, at 4000 draws. ``max_slack`` is how far above
# the true density the bound may lie, in dex: the price of assuming nothing but
# monotonicity. Far into a tail it is most of the distance to the truth. The limits are
# the largest values seen, rounded up by 0.3 to 0.6 dex: they say how loose the bound
# is in each case without depending on the exact draws.
_UNSUPPORTED = [
    pytest.param(_normal_z(0.525, 0.15), 0.0, 1.5, id="normal-z-3.5sd"),
    pytest.param(_normal_z(0.60, 0.15), 0.0, 2.0, id="normal-z-4sd"),
    pytest.param(_normal_z(0.90, 0.15), 0.0, 6.0, id="normal-z-6sd"),
    pytest.param(_normal_z(1.2, 0.15), 0.5, 2.5, id="normal-z-nonzero-ref"),
    pytest.param(_jeffreys(20, 0.7), 0.0, 1.4, id="jeffreys-n20-r0.7"),
    pytest.param(_jeffreys(20, 0.8), 0.0, 2.1, id="jeffreys-n20-r0.8"),
    pytest.param(_jeffreys(20, 0.9), 0.0, 4.0, id="jeffreys-n20-r0.9"),
    pytest.param(_jeffreys(60, 0.7), 0.0, 6.3, id="jeffreys-n60-r0.7"),
    pytest.param(_jeffreys(30, 0.9), 0.0, 7.5, id="jeffreys-n30-r0.9"),
    pytest.param(_jeffreys(30, 0.95), 0.0, 11.0, id="jeffreys-n30-r0.95"),
    pytest.param(_jeffreys(229, 0.8), 0.0, 48.0, id="jeffreys-n229-r0.8"),
    pytest.param(_jeffreys(229, 0.88), 0.0, 71.0, id="jeffreys-n229-r0.88"),
    pytest.param(_student_z(3, 8), 0.0, 1.3, id="student-t3-8-scales"),
    pytest.param(_student_z(5, 6), 0.0, 1.4, id="student-t5-6-scales"),
    pytest.param(_student_z(10, 4), 0.0, 1.2, id="student-t10-4-scales"),
    pytest.param(_student_z(3, 15), 0.0, 2.0, id="student-t3-15-scales"),
    pytest.param(_mixture_z((0.9, 0.9, 0.15), (0.1, 0.9, 0.35)), 0.0, 1.4, id="scale-mixture"),
    pytest.param(_scaled_beta(30, 1.5), 0.0, 5.3, id="beta-skewed-tail"),
    pytest.param(_mixture_z((0.95, 0.8, 0.1), (0.05, -0.8, 0.1)), 0.0, 12.0, id="two-modes-95-5"),
    pytest.param(_mixture_z((0.99, 0.8, 0.1), (0.01, -0.8, 0.1)), 0.0, 12.0, id="two-modes-99-1"),
    pytest.param(_mixture_z((0.5, 0.8, 0.1), (0.5, -0.8, 0.1)), 0.0, 12.0, id="two-modes-50-50"),
    pytest.param(
        _mixture_z((0.5, 0.3, 0.05), (0.5, 0.8, 0.05)), 0.0, 6.3, id="two-modes-same-side"
    ),
    pytest.param(
        _mixture_z((0.95, 0.8, 0.1), (0.05, -0.8, 0.1)),
        float(np.tanh(-0.45)),
        2.3,
        id="two-modes-null-on-a-slope",
    ),
]


class TestDensityBound:
    """Where the draws do not reach the null value, the Fisher value is an upper bound.

    It bounds the density, so the Bayes factor reported is a lower bound. The cases
    are those of the review of the first version of the estimator: posteriors of a
    real correlation far from zero, heavy tails, mixtures and autocorrelated draws.
    """

    @pytest.mark.parametrize(("case", "ref_val", "max_slack"), _UNSUPPORTED)
    def test_bound_holds_and_is_not_looser_than_stated(self, case, ref_val, max_slack):
        _, fisher, _, is_bound = _log10_errors(case, ref_val, n_rep=25)
        assert is_bound.all()
        assert fisher.min() > 0.0  # the bound is above the true density in every sample
        assert fisher.max() < max_slack

    @pytest.mark.parametrize("n_draws", [20, 40, 100, 200, 400, 1000])
    @pytest.mark.parametrize("sd_away", [2, 3])
    def test_bound_holds_in_small_samples(self, n_draws, sd_away):
        # Short runs: a kernel estimate two or three standard deviations out is wrong by
        # more than a factor of ten in a few per cent of samples of 20 or 40 draws.
        # The Fisher value is then usually a bound, and the bound holds.
        case = _normal_z(0.15 * sd_away, 0.15)
        _, fisher, _, is_bound = _log10_errors(case, 0.0, n_draws=n_draws, n_rep=200)
        assert fisher[is_bound].size == 0 or fisher[is_bound].min() > 0.0
        assert fisher[is_bound].size == 0 or fisher[is_bound].max() < 2.5
        # Where it is given as an estimate it is within a factor of ten. Next to the
        # switch the estimates are biased high in density, by up to 0.5 dex in samples
        # of 20 draws: the samples that still give an estimate there are the ones that
        # happen to hold more draws near the null value.
        assert fisher[~is_bound].size == 0 or np.abs(fisher[~is_bound]).max() < 1.0

    def test_fewer_draws_are_needed_in_a_small_sample(self, rng):
        # 100 draws, null value at the mode: about 50 draws under the kernel, more than
        # the 5 that a sample of this size needs, so the value is an estimate.
        dens, is_bound, _, n_local = _density(np.tanh(rng.normal(0.0, 0.2, 100)), 0.0)
        assert not is_bound and n_local > 5.0
        assert dens == pytest.approx(sps.norm(0.0, 0.2).pdf(0.0), rel=0.4)

    @pytest.mark.parametrize("sd_away", [2, 3, 4, 5])
    def test_autocorrelated_draws(self, sd_away):
        # AR(1) draws with autocorrelation 0.95: 4000 draws are worth about 100. Taken
        # as independent, the bound still held in every sample tried; given the
        # effective sample size it is a bound sooner and by a wider margin.
        case = _ar1_z(0.15 * sd_away, 0.15, 0.95)
        ess = 4000 * (1 - 0.95) / (1 + 0.95)
        _, plain, _, plain_bound = _log10_errors(case, 0.0, n_rep=25)
        _, scaled, _, scaled_bound = _log10_errors(case, 0.0, n_rep=25, ess=ess)
        assert scaled_bound.all()
        assert scaled.min() > 0.0
        assert plain[plain_bound].size == 0 or plain[plain_bound].min() > 0.0
        assert np.all(scaled >= plain - 1e-12)
        assert np.all(plain_bound <= scaled_bound)

    def test_effective_sample_size_scales_the_draw_count(self, rng):
        samples = np.tanh(rng.normal(0.3, 0.15, size=4000))
        full = bayes_factor(samples, eta=2.0, n_dim=2, details=True)
        tenth = bayes_factor(samples, eta=2.0, n_dim=2, details=True, ess=400.0)
        assert np.isfinite(full.bf10) and np.isnan(full.bf10_lower)
        assert tenth.n_local == pytest.approx(full.n_local / 10.0)
        assert bayes_factor(samples, eta=2.0, n_dim=2, ess=4000.0) == full.bf10
        assert bayes_factor(samples, eta=2.0, n_dim=2, ess=1e9) == full.bf10  # at most all
        # The kernel estimate on rho does not use it.
        kw = {"eta": 2.0, "n_dim": 2, "method": "kde"}
        assert bayes_factor(samples, ess=40.0, **kw) == bayes_factor(samples, **kw)

    def test_bound_is_limited_by_the_number_of_draws(self, rng):
        # What a bound can show grows in proportion to the number of draws: the
        # same posterior, ten times the draws, a bound about ten times higher.
        draws = np.tanh(rng.normal(0.9, 0.15, size=40000))
        small = bayes_factor(draws[:4000], eta=2.0, n_dim=2, details=True)
        large = bayes_factor(draws, eta=2.0, n_dim=2, details=True)
        assert np.isnan(small.bf10) and np.isnan(large.bf10)
        assert 20 < small.bf10_lower < 400
        assert 5 < large.bf10_lower / small.bf10_lower < 20


def _shelf_z(n_draws, share, width=0.5):
    """Draws of z with a level shelf of density next to zero, on one side of it.

    The share ``share`` of the draws is uniform on ``(0, width)`` and the rest is far
    away, so the density of z just above zero is ``share / width`` and no draw lies
    below zero. This is the worst case that the assumption behind the bound allows:
    the density does not rise at all from the null value towards the draws.
    """

    def sampler(rng):
        on_shelf = rng.random(n_draws) < share
        return np.where(on_shelf, rng.uniform(0.0, width, n_draws), rng.normal(1.5, 0.1, n_draws))

    return sampler, share / width


class TestBoundLevel:
    """How often the bound is wrong, which is what its confidence level promises.

    The cases above cannot tell: far into a tail the bound holds by orders of
    magnitude whatever the level (with a level of 0.5 they all still pass).
    """

    def test_violation_rate_on_a_level_shelf(self):
        # 4000 samples of 400 draws, 10% of them on a shelf that starts at the null
        # value. The bound from the stretch is its mass to the tenth draw at the upper
        # limit of a one-sided 97.5% interval; the bound reported is also held up by
        # the draws around the null value, which are half of what a level density
        # would put there, so it is wrong less often. Measured on 100,000 samples:
        #
        #   level   below the truth: stretch   reported bound   median bound / truth
        #   0.95                       4.62%            3.40%          1.63
        #   0.975 (the one used)       2.31%            1.30%          1.77
        #   0.99                       0.89%            0.32%          1.95
        #
        # The windows hold the counts at the level used with a probability of 1 - 2.5e-4
        # on each side, so the test fails for a random seed with a probability below
        # 1e-3 in all. Either window on its own rejects a level of 0.95 and one of 0.99
        # with a probability above 0.9999 (the binomial tails of the rates above).
        n_samples = 4000
        sampler, truth = _shelf_z(400, 0.1)
        rng = np.random.default_rng(11)
        bounds, stretch = np.full(n_samples, np.nan), np.empty(n_samples)
        for k in range(n_samples):
            z = sampler(rng)
            dens, is_bound, _, _ = _density(np.tanh(z), 0.0)
            if is_bound:
                bounds[k] = dens
            stretch[k] = _density_bound(z, 0.0, 10.0, 1.0)
        # Now and then enough draws fall next to the null value for an estimate (in
        # 0.05% of samples, two expected here); those rows hold no bound to check.
        reported = ~np.isnan(bounds)
        assert n_samples - reported.sum() < 20
        assert 0.015 < float(np.mean(stretch < truth)) < 0.032
        assert np.all(bounds[reported] >= stretch[reported] * (1.0 - 1e-9))
        assert 0.007 < float(np.mean(bounds[reported] < truth)) < 0.020
        # Nor is the bound loose: a factor of 1.8 above the truth in the median.
        assert 1.5 * truth < np.median(bounds[reported]) < 2.1 * truth

    @pytest.mark.parametrize(
        ("share", "sd", "max_wrong"),
        [(0.001, 0.02, 0.07), (0.0015, 0.02, 0.08), (0.002, 0.02, 0.10), (0.002, 0.05, 0.03)],
    )
    def test_a_minor_mode_at_the_null_value(self, share, sd, max_wrong):
        # A second mode on the null value itself, holding 4 to 8 draws of 4000, as
        # wide as the kernel (0.019) or wider. The assumption fails: the density falls
        # from the null value towards the draws of the main mode. The bound from those
        # draws alone was below the true density in 99% of samples, by a factor of 7,
        # and below the kernel estimate of the same function in 98%. The bound now
        # also respects the draws around the null value: it is never below the kernel
        # estimate, and it is below the true density in 3 to 5% of samples (0.5% for
        # the wider mode; 13 to 14% when the limit for a count of n draws was taken at
        # shape n instead of n + 1). What is left comes from the smoothing by the
        # kernel, which lowers a peak of its own width by a factor 1.4.
        case = _mixture_z((1.0 - share, 1.0, 0.1), (share, 0.0, sd))
        truth = case[1](0.0)
        rng = np.random.default_rng(5)
        slack, contradicted = [], 0
        for _ in range(300):
            samples = case[0](rng, 4000)
            dens, is_bound, _, _ = _density(samples, 0.0)
            if is_bound:
                slack.append(np.log10(dens / truth))
                contradicted += dens < _kernel_density(np.arctanh(samples), 0.0)[0]
        slack = np.array(slack)
        assert slack.size > 250
        assert contradicted == 0
        assert np.mean(slack < 0.0) < max_wrong
        assert np.median(slack) > 0.1

    def test_a_peak_narrower_than_the_kernel_escapes(self):
        # What the limit from the draws around the null value does not cover, stated
        # here so that the documentation cannot drift from it: a mode a quarter as wide
        # as the kernel, with 8 of 4000 draws. The kernel smooths it down by a factor
        # of four, and the bound is below the true density in nearly every sample.
        case = _mixture_z((0.998, 1.0, 0.1), (0.002, 0.0, 0.005))
        truth = case[1](0.0)
        rng = np.random.default_rng(5)
        slack = []
        for _ in range(100):
            dens, is_bound, _, _ = _density(case[0](rng, 4000), 0.0)
            if is_bound:
                slack.append(np.log10(dens / truth))
        slack = np.array(slack)
        assert slack.size > 60
        assert np.mean(slack < 0.0) > 0.9
        assert -0.6 < np.median(slack) < -0.1

    def test_bound_is_never_below_the_kernel_estimate(self):
        # Wherever a bound is given, in tails, between modes and in small samples.
        cases = [
            (_normal_z(0.45, 0.15), 4000),
            (_normal_z(0.3, 0.15), 100),
            (_normal_z(0.0, 0.3), 10),
            (_student_z(3, 8), 4000),
            (_mixture_z((0.95, 0.8, 0.1), (0.05, -0.8, 0.1)), 4000),
        ]
        rng = np.random.default_rng(3)
        n_bounds = 0
        for (sampler, _), n_draws in cases:
            for _ in range(100):
                samples = sampler(rng, n_draws)
                dens, is_bound, _, _ = _density(samples, 0.0)
                if is_bound:
                    n_bounds += 1
                    assert dens >= _kernel_density(np.arctanh(samples), 0.0)[0]
        assert n_bounds > 250

    def test_local_bound(self):
        # The factor over the kernel estimate: the upper limit of a one-sided 97.5%
        # interval for the expectation of a count n in a fixed window, over the count.
        # That is the Gamma quantile of shape n + 1 (Garwood), not n: 5.57, 2.56 and
        # 1.84 for one, four and ten draws, where shape n gave 3.69, 2.19 and 1.71.
        assert _local_bound(2.0, 1.0) == pytest.approx(2.0 * 5.572, rel=1e-3)
        assert _local_bound(2.0, 4.0) == pytest.approx(2.0 * 2.560, rel=1e-3)
        assert _local_bound(2.0, 10.0) == pytest.approx(2.0 * 1.840, rel=1e-3)
        # Nothing where no draw is within reach of the kernel.
        assert _local_bound(2.0, 0.0) == 0.0 and _local_bound(0.0, 0.0) == 0.0
        assert _local_bound(1e-300, 1e-200) == 0.0
        assert _local_bound(1.0, 1e-3) == 0.0 and _local_bound(1.0, 2e-3) > 0.0
        factors = [_local_bound(1.0, n) for n in (0.5, 1.0, 3.0, 9.9)]
        assert all(np.isfinite(factors))
        assert factors[0] > factors[1] > factors[2] > factors[3] > 1.0

    @pytest.mark.parametrize("mean", [1.0, 2.0, 4.0, 8.0])
    def test_local_bound_keeps_its_level_for_a_count(self, mean):
        # Exactly, from the Poisson distribution: the share of counts n whose limit
        # lies below the true expectation. With shape n it was 13.5% at an expectation
        # of 2 and 9.2% at 4, against a nominal 2.5%. A count of zero is left out: the
        # limit is not used there (and the function returns zero).
        counts = np.arange(1, 200)
        limits = np.array([_local_bound(1.0, float(n)) * n for n in counts])
        missed = float(sps.poisson(mean).pmf(counts[limits < mean]).sum())
        assert missed <= 0.025

    def test_local_bound_keeps_its_level_for_kernel_weights(self):
        # The draws do not count 0 or 1 but with a Gaussian weight. Their sum scatters
        # less than a count with the same expectation, so the limit holds with room to
        # spare: it is below the expectation in under 1% of samples that hold a draw
        # within reach.
        rng = np.random.default_rng(1)
        for expected in (2.0, 6.0):
            rate = expected / np.sqrt(2.0 * np.pi)  # draws per kernel width
            missed = 0
            for _ in range(4000):
                u = rng.uniform(-8.0, 8.0, rng.poisson(16.0 * rate))
                n_local = float(np.exp(-0.5 * u * u).sum())
                missed += 0.0 < _local_bound(1.0, n_local) * n_local < expected
            assert missed / 4000 < 0.01

    def test_draws_equal_to_the_null_value_count(self, rng):
        # Draws exactly on the null value (a posterior with an atom there, or rounded
        # draws) used to be left out of the bound altogether. They lie at distance zero
        # on both sides of it.
        z = rng.normal(1.0, 0.1, size=4000)
        z0 = float(z.min()) - 0.2
        without = _density_bound(z, z0, 10.0, 1.0)
        tied = np.append(z, [z0] * 3)
        assert _density_bound(tied, z0, 10.0, 1.0) > without
        # Three ties and the seven nearest draws make the ten of the stretch.
        nearest = np.sort(z - z0)[6]
        expected = sps.gamma.ppf(0.975, 10.0) / tied.size / nearest
        assert _density_bound(tied, z0, 10.0, 1.0) == pytest.approx(expected)
        # As many ties as the stretch needs: no length, and no bound on the density.
        assert _density_bound(np.append(z, [z0] * 10), z0, 10.0, 1.0) == np.inf
        # Through the public function: finite, and a weaker bound than without them.
        kw = {"eta": 2.0, "n_dim": 2, "details": True}
        res = bayes_factor(np.tanh(tied - z0), **kw)
        ref = bayes_factor(np.tanh(z - z0), **kw)
        assert np.isnan(res.bf10) and 0.0 < res.bf10_lower < ref.bf10_lower

    def test_no_bound_is_not_reported_as_at_least_zero(self, rng):
        # A stretch without length (as many draws exactly on the null value as it
        # needs) would leave the density unbounded and the lower bound on the Bayes
        # factor at zero. Draws on the null value count towards an estimate, so the
        # public function gives one in the cases tried; should a bound of zero arise,
        # the warning does not offer "at least 0" as a finding.
        z = np.append(rng.normal(1.0, 0.1, size=4000), [0.0] * 10)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert 1.0 < bayes_factor(np.tanh(z), eta=2.0, n_dim=2) < 100.0  # an estimate
        nan = float("nan")
        with pytest.warns(BayesFactorWarning, match="do not bound it from below") as record:
            plain = _plain_value(BayesFactorDetails(nan, 0.0, nan, 0.0), 0.0)
        assert plain == 0.0 and len(record) == 1
        assert "at least" not in str(record[0].message)

    def test_mass_of_the_stretch_is_at_most_one(self):
        # Ten draws, all on one side: the upper limit on the mass of the stretch to the
        # fifth of them is 10.2 / 10, more than a probability can be. It is 1.
        z = np.linspace(1.0, 2.0, 10)
        assert _density_bound(z, 0.0, 5.0, 1.0) == pytest.approx(1.0 / z[4])
        # Fewer draws than the stretch asks for: it reaches the last one.
        assert _density_bound(z, 0.0, 5.0, 0.1) == pytest.approx(1.0 / 2.0)

    def test_warns_when_no_null_value_could_be_estimated(self, rng):
        # 4000 draws worth 20: fewer than 5 effective draws under the kernel even at
        # the mode. The result is a bound, and the warning says why.
        samples = np.tanh(rng.normal(0.0, 0.3, size=4000))
        with pytest.warns(BayesFactorWarning, match="about 20 effective draws") as record:
            res = bayes_factor(samples, eta=2.0, n_dim=2, ess=20.0, details=True)
        assert len(record) == 1 and record[0].filename == __file__
        assert np.isnan(res.bf10) and 0.0 < res.bf10_lower < 1.0
        # Without details the warning about the bound comes as well.
        with pytest.warns(BayesFactorWarning) as record:
            assert bayes_factor(samples, eta=2.0, n_dim=2, ess=20.0) == res.bf10_lower
        assert len(record) == 2
        assert "effective draws" in str(record[0].message)
        assert "lower bound" in str(record[1].message)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ok = bayes_factor(samples, eta=2.0, n_dim=2, ess=400.0, details=True)
            far = bayes_factor(samples + 0.0, eta=2.0, n_dim=2, ref_val=0.99, details=True)
        assert np.isfinite(ok.bf10)
        assert np.isnan(far.bf10)  # an ordinary bound in a tail does not warn


class TestExtrapolation:
    """The extrapolated value of ``bayes_factor(details=True)``: a Normal tail on z.

    Errors are those of the density, in dex: a negative error overstates the Bayes
    factor.
    """

    @pytest.mark.parametrize(
        ("sd_away", "max_bias", "max_scatter"),
        [(3.5, 0.12, 0.25), (4, 0.15, 0.35), (5, 0.2, 0.5), (6, 0.25, 0.7)],
    )
    def test_accurate_for_a_normal_tail(self, sd_away, max_bias, max_scatter):
        # For a posterior that is Normal on the z scale the extrapolation is within a
        # factor of about three out to 6 standard deviations, where the kernel estimate
        # on rho is wrong by many orders of magnitude.
        kde, _, extrapolated, is_bound = _log10_errors(
            _normal_z(0.15 * sd_away, 0.15), 0.0, n_rep=30
        )
        assert is_bound.all()
        assert abs(np.median(extrapolated)) < max_bias
        assert extrapolated.std() < max_scatter
        assert np.quantile(np.abs(extrapolated), 0.9) < 2.5 * max_scatter
        if sd_away >= 5:
            assert np.median(np.abs(kde)) > 5.0

    @pytest.mark.parametrize(
        ("case", "low", "high"),
        [
            pytest.param(_jeffreys(20, 0.7), -0.25, 0.15, id="n20-r0.7-3.4sd"),
            pytest.param(_jeffreys(20, 0.8), -0.6, 0.1, id="n20-r0.8-4.3sd"),
            pytest.param(_jeffreys(20, 0.9), -1.5, -0.4, id="n20-r0.9-5.7sd"),
            pytest.param(_jeffreys(60, 0.7), -1.3, -0.2, id="n60-r0.7-6.4sd"),
            pytest.param(_jeffreys(30, 0.9), -3.0, -1.0, id="n30-r0.9-7.4sd"),
            pytest.param(_jeffreys(30, 0.95), -6.5, -2.5, id="n30-r0.95-9.2sd"),
            pytest.param(_jeffreys(229, 0.88), -30.0, -8.0, id="n229-r0.88-21sd"),
        ],
    )
    def test_overstates_the_evidence_for_a_real_posterior(self, case, low, high):
        # The posterior of a correlation decays more slowly towards zero than a Normal
        # on the z scale. The extrapolation underestimates the density there, so it
        # overstates the Bayes factor: hardly at 3 to 4 standard deviations, by an
        # order of magnitude at 6, by several at 9, and without limit beyond. This is
        # why it is not the value reported.
        _, _, extrapolated, is_bound = _log10_errors(case, 0.0, n_rep=25)
        assert is_bound.all()
        assert low < np.median(extrapolated) < high

    def test_skewed_tail_errs_the_other_way(self):
        # A posterior pressed against +1 has a thin tail towards zero. The
        # extrapolation overestimates the density there by about two orders of
        # magnitude out of seven; the kernel estimate on rho gives practically zero.
        kde, _, extrapolated, _ = _log10_errors(_scaled_beta(30, 1.5), 0.0)
        assert 1.5 < np.median(extrapolated) < 3.0
        assert (kde < -20).all()

    @pytest.mark.parametrize(
        ("case", "max_bias"),
        [
            pytest.param(_student_z(10, 4), 0.35, id="student-t10-4-scales"),
            pytest.param(_student_z(5, 6), 0.95, id="student-t5-6-scales"),
            pytest.param(_student_z(3, 8), 0.7, id="student-t3-8-scales"),
            pytest.param(_mixture_z((0.9, 0.9, 0.15), (0.1, 0.9, 0.35)), 1.1, id="scale-mixture"),
        ],
    )
    def test_draws_near_the_null_are_not_overridden(self, case, max_bias):
        # Tails heavier than Normal, with a few draws near zero. A Normal fitted to the
        # tail quantiles lies orders of magnitude below those draws (the first version
        # was 1.2 to 2 dex low here, and tightly so). The extrapolation follows the
        # draws to within a factor of ten at worst in the median, and scatters less
        # than the kernel estimate on rho.
        kde, _, extrapolated, is_bound = _log10_errors(case, 0.0, n_rep=40)
        assert is_bound.all()
        # No value is given where no Normal could be fitted and no draw is near zero.
        given = np.isfinite(extrapolated)
        assert given.mean() > 0.7
        assert abs(np.median(extrapolated[given])) < max_bias
        assert extrapolated[given].std() < kde.std()

    @pytest.mark.parametrize("minor", [0.05, 0.01, 0.003])
    def test_no_normal_tail_through_a_second_mode(self, rng, minor):
        # A minor mode beyond the null value holds part of the outer tail probability.
        # A Normal fitted through it would be far too wide (the first version put the
        # density 12 orders of magnitude too high with 5% in the minor mode). None is
        # fitted. No draw is near zero either, so there is no extrapolated value, and
        # the value reported is the bound.
        from pybaycor.stats import _normal_tail_logpdf

        sampler, _ = _mixture_z((1.0 - minor, 0.8, 0.1), (minor, -0.8, 0.1))
        z = np.arctanh(sampler(rng, 4000))
        assert np.isnan(_normal_tail_logpdf(z, 0.0))
        assert np.isnan(_normal_tail_logpdf(-z, 0.0))
        dens, is_bound, extrapolated, n_local = _density(np.tanh(z), 0.0)
        assert is_bound and n_local < 1.0
        assert np.isfinite(dens) and np.isnan(extrapolated)
        res = bayes_factor(np.tanh(z), eta=2.0, n_dim=2, details=True)
        assert np.isnan(res.bf10) and res.bf10_lower > 50
        assert np.isnan(res.log10_bf10_extrapolated)

    def test_normal_tail_needs_400_draws(self, rng):
        # In small samples the tail quantiles are too noisy to fit a Normal to (the
        # first version was wrong by more than a factor of ten in a quarter of
        # samples of 20 draws). Below 400 the extrapolation is the kernel estimate
        # where a draw is near the null value, and is not given where none is.
        from pybaycor.stats import _normal_tail_logpdf

        z = rng.normal(0.6, 0.15, size=399)
        assert np.isnan(_normal_tail_logpdf(z, 0.0))
        assert np.isfinite(_normal_tail_logpdf(np.append(z, 0.6), 0.0))
        dens, is_bound, extrapolated, n_local = _density(np.tanh(z), 0.0)
        assert is_bound and n_local < 1.0 and np.isnan(extrapolated)
        ref = float(np.tanh(0.6 - 2.5 * 0.15))  # 2.5 standard deviations out: a few draws
        dens, is_bound, extrapolated, n_local = _density(np.tanh(z), ref)
        assert is_bound and 1.0 < n_local < 10.0
        kernel = _kernel_density(z, float(np.arctanh(ref)))[0] / (1.0 - ref**2)
        assert extrapolated == pytest.approx(min(kernel, dens), rel=1e-12)

    def test_extrapolation_never_exceeds_the_bound(self):
        for case in (_scaled_beta(30, 1.5), _normal_z(0.5, 0.15), _student_z(3, 8)):
            _, fisher, extrapolated, is_bound = _log10_errors(case, 0.0)
            assert is_bound.all()
            assert not np.any(extrapolated > fisher)
            assert np.isfinite(extrapolated).any()


# ---------------------------------------------------------------- interval measure
class TestProbOutsideRope:
    def test_counts_draws_outside_the_interval(self):
        samples = np.array([-0.3, -0.1, 0.05, 0.1, 0.2, 0.4])
        assert prob_outside_rope(samples, 0.1) == pytest.approx(3 / 6)  # strictly outside
        assert prob_outside_rope(samples, 0.25) == pytest.approx(2 / 6)
        assert prob_outside_rope(samples, 0.12, ref_val=0.2) == pytest.approx(4 / 6)

    def test_matches_the_distribution(self, rng):
        samples = rng.normal(0.3, 0.1, size=200000)
        expected = sps.norm(0.3, 0.1).sf(0.2) + sps.norm(0.3, 0.1).cdf(-0.2)
        assert prob_outside_rope(samples, 0.2) == pytest.approx(expected, abs=0.005)

    def test_shapes_and_empty(self, rng):
        samples = rng.normal(0.3, 0.1, size=(4, 250))
        assert prob_outside_rope(samples, 0.2) == prob_outside_rope(samples.ravel(), 0.2)
        assert np.isnan(prob_outside_rope(np.array([]), 0.1))

    @pytest.mark.parametrize("rope", [0.0, -0.1, np.nan, np.inf])
    def test_rope_must_be_positive(self, rope):
        with pytest.raises(ValueError, match="rope must be a positive number"):
            prob_outside_rope(np.zeros(5), rope)

    @pytest.mark.parametrize("rope", [True, np.True_, "0.1", [0.1], None])
    def test_rope_must_be_a_number(self, rope):
        with pytest.raises(ValueError, match="rope must be a number"):
            prob_outside_rope(np.zeros(5), rope)

    def test_rope_must_leave_something_outside(self):
        # An interval that holds every correlation would give 0 whatever the data.
        for rope, ref_val in ((1.0, 0.0), (2.0, 0.0), (1.5, 0.5), (1.3, -0.3)):
            with pytest.raises(ValueError, match="holds every correlation"):
                prob_outside_rope(np.zeros(5), rope, ref_val=ref_val)
        # One that reaches only one end of the range is a one-sided question.
        samples = np.array([-0.9, -0.2, 0.3, 0.8])
        assert prob_outside_rope(samples, 0.99) == 0.0
        assert prob_outside_rope(samples, 1.2, ref_val=0.5) == pytest.approx(1 / 4)

    @pytest.mark.parametrize("ref_val", [np.nan, 1.5, -1.01, np.inf, True, "0", None])
    def test_ref_val_is_validated(self, ref_val):
        with pytest.raises(ValueError, match="ref_val must"):
            prob_outside_rope(np.zeros(5), 0.1, ref_val=ref_val)

    def test_nan_samples_raise(self):
        with pytest.raises(ValueError, match="samples contain NaN"):
            prob_outside_rope(np.array([np.nan, 0.5, 0.5, 0.5]), 0.1)

    def test_edge_of_the_interval_counts_as_inside(self):
        # The region is the closed interval: a draw exactly at its edge is inside.
        assert prob_outside_rope(np.array([-0.25, 0.25, 0.5]), 0.25) == pytest.approx(1 / 3)


# ----------------------------------------------------------- correlation summary
def _make_idata(rng, chains=2, draws=200, names=("a", "b", "c"), centre=(0.6, -0.2, 0.0)):
    k = len(names)
    corr = np.zeros((chains, draws, k, k))
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    for c in range(chains):
        for d in range(draws):
            m = np.eye(k)
            for (i, j), mu in zip(pairs, centre, strict=True):
                r = np.clip(mu + rng.normal(scale=0.08), -0.99, 0.99)
                m[i, j] = m[j, i] = r
            corr[c, d] = m
    return az.from_dict(
        {"posterior": {"chol_corr": corr}},
        coords={"feature": list(names), "feature2": list(names)},
        dims={"chol_corr": ["feature", "feature2"]},
    )


@pytest.fixture(scope="module")
def idata():
    return _make_idata(np.random.default_rng(1))


class TestCorrelationSamples:
    def test_shape_and_values(self, idata):
        s = correlation_samples(idata, 0, 1)
        assert s.shape == (400,)
        post = idata["posterior"].to_dataset()
        expected = post["chol_corr"].values[:, :, 0, 1].ravel()
        np.testing.assert_allclose(np.sort(s), np.sort(expected))
        np.testing.assert_allclose(correlation_samples(idata, 1, 0), s)

    def test_accepts_dataset(self, idata):
        post = idata["posterior"].to_dataset()
        np.testing.assert_allclose(
            correlation_samples(post, 0, 2), correlation_samples(idata, 0, 2)
        )


class TestCorrelationSummary:
    def test_structure(self, idata):
        df = correlation_summary(idata, ci_prob=0.94, ci_kind="hdi")
        assert isinstance(df, pd.DataFrame)
        assert df.index.name == "pair"
        assert list(df.index) == ["a~b", "a~c", "b~c"]
        expected_cols = {
            "i",
            "j",
            "mean",
            "median",
            "sd",
            "hdi_3%",
            "hdi_97%",
            "prob_positive",
            "bf10",
            "bf10_lower",
            "log10_bf10_extrapolated",
        }
        assert expected_cols == set(df.columns)
        assert df.loc["a~c", ["i", "j"]].tolist() == [0, 2]

    def test_values(self, idata):
        df = correlation_summary(idata, ci_prob=0.94, ci_kind="hdi")
        s = correlation_samples(idata, 0, 1)
        assert df.loc["a~b", "mean"] == pytest.approx(s.mean())
        assert df.loc["a~b", "median"] == pytest.approx(np.median(s))
        assert df.loc["a~b", "sd"] == pytest.approx(s.std(ddof=1))
        assert df.loc["a~b", "prob_positive"] == pytest.approx(np.mean(s > 0))
        assert df.loc["a~b", "hdi_3%"] < df.loc["a~b", "mean"] < df.loc["a~b", "hdi_97%"]
        assert 0.4 < df.loc["a~b", "hdi_3%"] and df.loc["a~b", "hdi_97%"] < 0.8
        assert df.loc["a~b", "prob_positive"] == 1.0
        assert df.loc["a~c", "prob_positive"] < 0.1
        assert 0.3 < df.loc["b~c", "prob_positive"] < 0.7
        # Bayes factors: for a~b no estimate but a lower bound, as high as 400 draws
        # can show; for b~c an estimate, near or below one.
        assert np.isnan(df.loc["a~b", "bf10"]) and df.loc["a~b", "bf10_lower"] > 5
        assert df.loc["b~c", "bf10"] < 2 and np.isnan(df.loc["b~c", "bf10_lower"])
        s_bc = correlation_samples(idata, 1, 2)
        assert df.loc["b~c", "bf10"] == pytest.approx(bayes_factor(s_bc, eta=2.0, n_dim=3))

    def test_names_override(self, idata):
        df = correlation_summary(idata, names=["x", "y", "z"])
        assert list(df.index) == ["x~y", "x~z", "y~z"]

    def test_eti(self, idata):
        df = correlation_summary(idata, ci_kind="eti", ci_prob=0.9)
        assert {"eti_5%", "eti_95%"} <= set(df.columns)
        s = correlation_samples(idata, 0, 1)
        assert df.loc["a~b", "eti_5%"] == pytest.approx(np.quantile(s, 0.05), abs=0.02)
        assert df.loc["a~b", "eti_95%"] == pytest.approx(np.quantile(s, 0.95), abs=0.02)

    def test_ci_prob_labels(self, idata):
        df = correlation_summary(idata, ci_prob=0.5, ci_kind="hdi")
        assert {"hdi_25%", "hdi_75%"} <= set(df.columns)

    def test_defaults_follow_arviz_rcparams(self, idata):
        prob = float(az.rcParams["stats.ci_prob"])
        kind = str(az.rcParams["stats.ci_kind"])
        df = correlation_summary(idata)
        assert f"{kind}_{100 * (1 - prob) / 2:g}%" in df.columns
        with az.rc_context({"stats.ci_prob": 0.8, "stats.ci_kind": "hdi"}):
            df = correlation_summary(idata)
        assert {"hdi_10%", "hdi_90%"} <= set(df.columns)

    def test_invalid_ci_kind_raises(self, idata):
        with pytest.raises(ValueError, match="ci_kind"):
            correlation_summary(idata, ci_kind="bogus")

    def test_ref_val(self, idata):
        df = correlation_summary(idata, ref_val=0.6)
        assert 0.3 < df.loc["a~b", "prob_positive"] < 0.7
        assert df.loc["a~b", "bf10"] < 1.0

    def test_eta_changes_bf(self, idata):
        bf2 = correlation_summary(idata, eta=2.0).loc["b~c", "bf10"]
        bf5 = correlation_summary(idata, eta=5.0).loc["b~c", "bf10"]
        # Larger eta puts more prior mass at zero, so BF10 grows.
        assert bf5 > bf2

    def test_without_coords_uses_default_names(self, rng):
        corr = _make_idata(rng)["posterior"]["chol_corr"].values
        plain = xr.Dataset({"chol_corr": (("chain", "draw", "feature", "feature2"), corr)})
        df = correlation_summary(plain)
        assert list(df.index) == ["x0~x1", "x0~x2", "x1~x2"]

    def test_from_dict_integer_coords_become_names(self, rng):
        corr = _make_idata(rng)["posterior"]["chol_corr"].values
        df = correlation_summary(az.from_dict({"posterior": {"chol_corr": corr}}))
        assert list(df.index) == ["0~1", "0~2", "1~2"]

    def test_single_draw(self):
        corr = np.array([[1.0, 0.3], [0.3, 1.0]])[None, None]
        plain = xr.Dataset({"chol_corr": (("chain", "draw", "feature", "feature2"), corr)})
        df = correlation_summary(plain)
        assert df.loc["x0~x1", "sd"] == 0.0
        assert df.loc["x0~x1", "mean"] == pytest.approx(0.3)
        assert np.isnan(df.loc["x0~x1", "bf10"])


class TestSummaryMeasures:
    def test_rope_column_only_on_request(self, idata):
        assert "prob_outside_rope" not in correlation_summary(idata).columns
        df = correlation_summary(idata, rope=0.3)
        cols = list(df.columns)
        assert cols.index("prob_outside_rope") == cols.index("prob_positive") + 1
        assert cols[-3:] == ["bf10", "bf10_lower", "log10_bf10_extrapolated"]
        for pair, (i, j) in {"a~b": (0, 1), "a~c": (0, 2), "b~c": (1, 2)}.items():
            s = correlation_samples(idata, i, j)
            assert df.loc[pair, "prob_outside_rope"] == np.mean(np.abs(s) > 0.3)
        assert df.loc["a~b", "prob_outside_rope"] > 0.99  # centred on 0.6
        assert df.loc["b~c", "prob_outside_rope"] < 0.01  # centred on 0.0

    def test_rope_is_centred_on_ref_val(self, idata):
        df = correlation_summary(idata, rope=0.3, ref_val=0.6)
        assert df.loc["a~b", "prob_outside_rope"] < 0.01

    def test_invalid_rope_raises(self, idata):
        with pytest.raises(ValueError, match="rope must be a positive number"):
            correlation_summary(idata, rope=0.0)
        with pytest.raises(ValueError, match="rope must be a number"):
            correlation_summary(idata, rope=True)
        with pytest.raises(ValueError, match="holds every correlation"):
            correlation_summary(idata, rope=1.2, ref_val=0.1)

    def test_bf_method(self, idata):
        s = correlation_samples(idata, 0, 1)
        default = correlation_summary(idata)
        old = correlation_summary(idata, bf_method="kde")
        assert old.loc["a~b", "bf10"] == pytest.approx(
            bayes_factor(s, eta=2.0, n_dim=3, method="kde")
        )
        assert np.isnan(default.loc["a~b", "bf10"])
        assert default.loc["b~c", "bf10"] != old.loc["b~c", "bf10"]
        shared = ["bf10", "bf10_lower", "log10_bf10_extrapolated"]
        pd.testing.assert_frame_equal(default.drop(columns=shared), old.drop(columns=shared))
        with pytest.raises(ValueError, match="method must be"):
            correlation_summary(idata, bf_method="bogus")

    def test_estimate_and_lower_bound_columns(self, idata):
        # a~b is centred on 0.6 with sd 0.08: no draw is near zero, so there is no
        # estimate of its Bayes factor, only a lower bound. b~c is centred on zero: an
        # estimate, and no bound. No row has both, so the columns cannot be confused.
        df = correlation_summary(idata)
        assert df["bf10"].dtype == float and df["bf10_lower"].dtype == float
        assert "bf10_is_lower_bound" not in df.columns
        assert (df["bf10"].notna() != df["bf10_lower"].notna()).all()
        assert np.isnan(df.loc["a~b", "bf10"])
        assert 5 < df.loc["a~b", "bf10_lower"] < 100  # what 400 draws can show
        assert df.loc["b~c", "bf10"] < 1 and np.isnan(df.loc["b~c", "bf10_lower"])
        # The kernel estimate on rho never gives a bound, whatever it returns.
        old = correlation_summary(idata, bf_method="kde")
        assert old["bf10_lower"].isna().all() and old["bf10_lower"].dtype == float
        assert old.loc["a~b", "bf10"] > 1e6

    def test_extrapolated_column(self, idata):
        # Three variables: a~b and a~c are far from zero (bounds), b~c straddles it.
        df = correlation_summary(idata)
        assert list(df.columns)[-3:] == ["bf10", "bf10_lower", "log10_bf10_extrapolated"]
        extra = df["log10_bf10_extrapolated"]
        assert extra.dtype == float
        bound = df["bf10"].isna()
        assert bound["a~b"] and not bound["b~c"]
        # An estimate: its logarithm, nothing is extrapolated.
        np.testing.assert_allclose(extra[~bound], np.log10(df.loc[~bound, "bf10"]), atol=1e-12)
        # A bound: never below it, and each row matches bayes_factor(details=True).
        given = bound & extra.notna()
        assert (extra[given] >= np.log10(df.loc[given, "bf10_lower"])).all()
        da = idata["posterior"]["chol_corr"]
        for pair, row in df.iterrows():
            i, j = int(row["i"]), int(row["j"])
            ess = min(
                float(az.ess(da.isel(feature=i, feature2=j), method=m)) for m in ("bulk", "tail")
            )
            res = bayes_factor(
                correlation_samples(idata, i, j), eta=2.0, n_dim=3, ess=ess, details=True
            )
            assert row["bf10"] == pytest.approx(res.bf10, nan_ok=True), pair
            assert row["bf10_lower"] == pytest.approx(res.bf10_lower, nan_ok=True), pair
            assert row["log10_bf10_extrapolated"] == pytest.approx(
                res.log10_bf10_extrapolated, nan_ok=True
            ), pair
        # The kernel estimate on rho extrapolates nothing: the logarithm of bf10.
        old = correlation_summary(idata, bf_method="kde")
        np.testing.assert_allclose(old["log10_bf10_extrapolated"], np.log10(old["bf10"]))

    def test_extrapolated_column_ranks_strong_correlations(self, rng):
        # Three pairs at 5, 7 and 9 standard deviations from zero, 4000 draws. The
        # bounds are all of the same order; the extrapolated values are in order and
        # orders of magnitude apart.
        corr = np.zeros((4, 1000, 3, 3))
        for (i, j), centre in {(0, 1): 0.5, (0, 2): 0.7, (1, 2): 0.9}.items():
            corr[:, :, i, j] = corr[:, :, j, i] = np.tanh(rng.normal(centre, 0.1, (4, 1000)))
        post = xr.Dataset(
            {"chol_corr": (("chain", "draw", "feature", "feature2"), corr)},
            coords={"feature": list("abc"), "feature2": list("abc")},
        )
        df = correlation_summary(post)
        assert df["bf10"].isna().all()
        assert df["bf10_lower"].max() < 10 * df["bf10_lower"].min()
        extra = df["log10_bf10_extrapolated"]
        assert 3 < extra["a~b"] < extra["a~b"] + 2 < extra["a~c"]
        assert extra["a~c"] + 2 < extra["b~c"] and np.isfinite(extra["b~c"])

    def test_extrapolated_column_is_nan_where_nothing_can_be_extrapolated(self, rng):
        # A minor mode beyond zero and no draw near it: flagged, with no point value.
        z = np.where(rng.random((4, 1000)) < 0.05, -0.8, 0.8) + rng.normal(0, 0.1, (4, 1000))
        corr = np.zeros((4, 1000, 2, 2))
        corr[:, :, 0, 1] = corr[:, :, 1, 0] = np.tanh(z)
        post = xr.Dataset(
            {"chol_corr": (("chain", "draw", "feature", "feature2"), corr)},
            coords={"feature": list("ab"), "feature2": list("ab")},
        )
        df = correlation_summary(post)
        assert np.isnan(df.loc["a~b", "bf10"]) and np.isfinite(df.loc["a~b", "bf10_lower"])
        assert np.isnan(df.loc["a~b", "log10_bf10_extrapolated"])

    def test_low_effective_sample_size_warns_once_for_the_table(self, rng):
        # Chains that hardly move: about 10 effective draws for each of the three
        # coefficients, too few for an estimate anywhere. One warning for the table,
        # attributed to the caller, and none where the chains mix.
        steps = rng.normal(0.0, 0.02, (4, 1000, 3))
        z = 0.3 + np.cumsum(steps, axis=1) * 0.1 + rng.normal(0.0, 0.1, (4, 1, 3))
        corr = np.zeros((4, 1000, 3, 3))
        for k, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)]):
            corr[:, :, i, j] = corr[:, :, j, i] = np.tanh(z[:, :, k])
        post = xr.Dataset(
            {"chol_corr": (("chain", "draw", "feature", "feature2"), corr)},
            coords={"feature": list("abc"), "feature2": list("abc")},
        )
        with pytest.warns(BayesFactorWarning, match="3 of 3 correlation coefficients") as record:
            df = correlation_summary(post)
        assert len(record) == 1 and record[0].filename == __file__
        assert df["bf10"].isna().all() and df["bf10_lower"].notna().all()
        corr[:, :, 0, 1] = corr[:, :, 1, 0] = np.tanh(rng.normal(0.1, 0.1, (4, 1000)))
        corr[:, :, 0, 2] = corr[:, :, 2, 0] = np.tanh(rng.normal(0.7, 0.05, (4, 1000)))
        corr[:, :, 1, 2] = corr[:, :, 2, 1] = np.tanh(rng.normal(0.0, 0.1, (4, 1000)))
        post = post.assign(chol_corr=(post["chol_corr"].dims, corr))
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # an ordinary bound in the table does not warn
            df = correlation_summary(post)
        assert np.isnan(df.loc["a~c", "bf10"]) and df.loc["a~c", "bf10_lower"] > 10

    def test_bayes_factor_uses_the_effective_sample_size(self, idata):
        # The table passes the effective sample size of each coefficient (the smaller
        # of ArviZ's bulk and tail values) to the Bayes factor.
        da = idata["posterior"]["chol_corr"].isel(feature=0, feature2=1)
        ess = min(float(az.ess(da, method=m)) for m in ("bulk", "tail"))
        s = correlation_samples(idata, 0, 1)
        expected = bayes_factor(s, eta=2.0, n_dim=3, ess=ess, details=True).bf10_lower
        assert np.isfinite(expected)
        assert correlation_summary(idata).loc["a~b", "bf10_lower"] == pytest.approx(expected)

    def test_autocorrelated_chains_lower_the_bound(self, rng):
        # Two chains of strongly autocorrelated draws around 0.6: fewer effective
        # draws, so less evidence can be shown than with independent draws.
        from scipy.signal import lfilter

        def chains(phi):
            noise = rng.normal(size=(2, 1000)) * np.sqrt(1 - phi**2)
            x = lfilter([1.0], [1.0, -phi], noise, axis=1)
            corr = np.ones((2, 1000, 2, 2))
            corr[..., 0, 1] = corr[..., 1, 0] = np.tanh(0.7 + 0.1 * x)
            return xr.Dataset({"chol_corr": (("chain", "draw", "feature", "feature2"), corr)})

        independent = correlation_summary(chains(0.0)).iloc[0]
        correlated = correlation_summary(chains(0.95)).iloc[0]
        assert np.isnan(independent["bf10"]) and np.isnan(correlated["bf10"])
        assert correlated["bf10_lower"] < 0.3 * independent["bf10_lower"]
