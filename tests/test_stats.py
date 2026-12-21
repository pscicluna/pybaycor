"""Tests for :mod:`pybaycor.stats`."""

from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import stats as sps
from scipy.integrate import quad

from pybaycor.stats import (
    BayesFactorDetails,
    _fisher_density,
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

    def test_scalar_and_array_inputs(self):
        assert np.ndim(lkj_marginal_density(0.1, 2.0, 2)) == 0
        assert lkj_marginal_density(np.zeros((2, 3)), 2.0, 2).shape == (2, 3)


# ----------------------------------------------------------------- Bayes factor
class TestBayesFactor:
    def test_far_from_zero_is_large(self, rng):
        samples = rng.normal(0.8, 0.03, size=4000)
        bf = bayes_factor(samples, eta=2.0, n_dim=2)
        assert bf > 100 or np.isinf(bf)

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
        far = bayes_factor(samples, eta=2.0, n_dim=2, ref_val=0.0)
        assert far > 10 or np.isinf(far)

    def test_accepts_2d_input(self, rng):
        samples = rng.normal(0.5, 0.05, size=(4, 1000))
        assert np.isfinite(bayes_factor(samples, eta=2.0, n_dim=2, ref_val=0.5))

    @pytest.mark.parametrize("method", ["fisher", "kde"])
    def test_methods_share_the_basic_behaviour(self, rng, method):
        kw = {"eta": 2.0, "n_dim": 2, "method": method}
        assert bayes_factor(rng.normal(0.0, 0.05, size=4000), **kw) < 0.2
        assert bayes_factor(rng.normal(0.8, 0.03, size=4000), **kw) > 100
        assert np.isnan(bayes_factor(rng.normal(size=9), **kw))
        assert np.isnan(bayes_factor(np.full(50, 0.3), **kw))

    def test_fisher_is_the_default(self, rng):
        samples = np.tanh(rng.normal(0.45, 0.15, size=4000))
        default = bayes_factor(samples, eta=2.0, n_dim=2)
        assert default == bayes_factor(samples, eta=2.0, n_dim=2, method="fisher")
        assert default != bayes_factor(samples, eta=2.0, n_dim=2, method="kde")

    def test_invalid_arguments(self, rng):
        samples = rng.normal(0.0, 0.1, size=100)
        with pytest.raises(ValueError, match="method must be"):
            bayes_factor(samples, eta=2.0, n_dim=2, method="normal")
        for ref in (1.0, -1.0, 1.5, np.nan):
            with pytest.raises(ValueError, match="ref_val must lie inside"):
                bayes_factor(samples, eta=2.0, n_dim=2, ref_val=ref)

    def test_numerically_zero_density(self, rng):
        # Zero is hundreds of standard deviations from the draws. The kernel estimate
        # on rho is numerically zero and gives an infinite Bayes factor; the default
        # gives the finite lower bound that 2000 draws can show, and says it is one.
        samples = np.tanh(rng.normal(3.0, 0.01, size=2000))
        assert bayes_factor(samples, eta=2.0, n_dim=2, method="kde") == np.inf
        res = bayes_factor(samples, eta=2.0, n_dim=2, details=True)
        assert res.is_lower_bound
        assert 100 < res.bf10 < 1000
        assert res.extrapolated == np.inf
        assert bayes_factor(samples, eta=2.0, n_dim=2) == res.bf10

    def test_details(self, rng):
        bulk = bayes_factor(rng.normal(0.1, 0.1, size=2000), eta=2.0, n_dim=2, details=True)
        assert isinstance(bulk, BayesFactorDetails)
        assert not bulk.is_lower_bound
        assert bulk.extrapolated == bulk.bf10
        assert bulk.n_local > 100
        tail = bayes_factor(rng.normal(0.7, 0.05, size=2000), eta=2.0, n_dim=2, details=True)
        assert tail.is_lower_bound and tail.n_local < 1.0
        assert tail.extrapolated > 100 * tail.bf10
        for method in ("fisher", "kde"):
            few = bayes_factor(rng.normal(size=9), eta=2.0, n_dim=2, details=True, method=method)
            assert np.isnan(few.bf10) and np.isnan(few.extrapolated) and not few.is_lower_bound
        old = bayes_factor(
            rng.normal(0.7, 0.05, 2000), eta=2.0, n_dim=2, method="kde", details=True
        )
        assert not old.is_lower_bound  # the kernel estimate on rho never marks a bound
        assert old.extrapolated == old.bf10 and np.isnan(old.n_local)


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
        dens, is_bound[k], extrapolated, _ = _fisher_density(samples, ref_val, ess)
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
        # Moving the null value from the bulk into the tail: the reported density
        # steps up by the safety factor of the bound where it stops being an estimate
        # (less than 0.6 dex), and nowhere else by more.
        samples = np.tanh(rng.normal(0.5, 0.15, size=4000))
        refs = np.tanh(np.linspace(0.5, -0.3, 161))
        res = [_fisher_density(samples, r) for r in refs]
        logd = np.log10([r[0] for r in res])
        is_bound = np.array([r[1] for r in res])
        first = int(is_bound.argmax())
        assert 0 < first < refs.size - 1
        assert not is_bound[:first].any() and is_bound[first:].all()
        assert np.all(np.isfinite(logd))
        assert np.abs(np.diff(logd)).max() < 0.6
        assert 0.0 < logd[first] - logd[first - 1] < 0.6
        assert logd[-1] < logd[first] - 0.5  # the bound falls as the null value recedes

    def test_mirror_symmetry(self, rng):
        samples = np.tanh(rng.normal(0.7, 0.15, size=3000))
        for ref in (0.0, 0.2, 0.6):
            mirrored = _fisher_density(-samples, -ref)
            direct = _fisher_density(samples, ref)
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
        dens, is_bound, _, _ = _fisher_density(samples, 0.9)
        assert not is_bound
        assert dens == pytest.approx(sps.norm(0.9, 0.1).pdf(0.9), rel=0.15)


# Null values that the draws do not reach, at 4000 draws. ``max_slack`` is how far above
# the true density the bound may lie, in dex: the price of assuming nothing but
# monotonicity. Far into a tail it is most of the distance to the truth.
_UNSUPPORTED = [
    pytest.param(_normal_z(0.525, 0.15), 0.0, 1.1, id="normal-z-3.5sd"),
    pytest.param(_normal_z(0.60, 0.15), 0.0, 1.7, id="normal-z-4sd"),
    pytest.param(_normal_z(0.90, 0.15), 0.0, 5.6, id="normal-z-6sd"),
    pytest.param(_normal_z(1.2, 0.15), 0.5, 2.2, id="normal-z-nonzero-ref"),
    pytest.param(_jeffreys(20, 0.7), 0.0, 0.9, id="jeffreys-n20-r0.7"),
    pytest.param(_jeffreys(20, 0.8), 0.0, 1.7, id="jeffreys-n20-r0.8"),
    pytest.param(_jeffreys(20, 0.9), 0.0, 3.6, id="jeffreys-n20-r0.9"),
    pytest.param(_jeffreys(60, 0.7), 0.0, 5.9, id="jeffreys-n60-r0.7"),
    pytest.param(_jeffreys(30, 0.9), 0.0, 7.0, id="jeffreys-n30-r0.9"),
    pytest.param(_jeffreys(30, 0.95), 0.0, 10.6, id="jeffreys-n30-r0.95"),
    pytest.param(_jeffreys(229, 0.8), 0.0, 47.1, id="jeffreys-n229-r0.8"),
    pytest.param(_jeffreys(229, 0.88), 0.0, 69.8, id="jeffreys-n229-r0.88"),
    pytest.param(_student_z(3, 8), 0.0, 0.8, id="student-t3-8-scales"),
    pytest.param(_student_z(5, 6), 0.0, 0.9, id="student-t5-6-scales"),
    pytest.param(_student_z(10, 4), 0.0, 0.8, id="student-t10-4-scales"),
    pytest.param(_student_z(3, 15), 0.0, 1.1, id="student-t3-15-scales"),
    pytest.param(_mixture_z((0.9, 0.9, 0.15), (0.1, 0.9, 0.35)), 0.0, 0.9, id="scale-mixture"),
    pytest.param(_scaled_beta(30, 1.5), 0.0, 4.9, id="beta-skewed-tail"),
    pytest.param(_mixture_z((0.95, 0.8, 0.1), (0.05, -0.8, 0.1)), 0.0, 11.4, id="two-modes-95-5"),
    pytest.param(_mixture_z((0.99, 0.8, 0.1), (0.01, -0.8, 0.1)), 0.0, 11.4, id="two-modes-99-1"),
    pytest.param(_mixture_z((0.5, 0.8, 0.1), (0.5, -0.8, 0.1)), 0.0, 11.4, id="two-modes-50-50"),
    pytest.param(
        _mixture_z((0.5, 0.3, 0.05), (0.5, 0.8, 0.05)), 0.0, 5.8, id="two-modes-same-side"
    ),
    pytest.param(
        _mixture_z((0.95, 0.8, 0.1), (0.05, -0.8, 0.1)),
        float(np.tanh(-0.45)),
        1.9,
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
        assert fisher[is_bound].size == 0 or fisher[is_bound].max() < 2.0
        # Where it is given as an estimate it is within a factor of four.
        assert fisher[~is_bound].size == 0 or np.abs(fisher[~is_bound]).max() < 0.6

    def test_fewer_draws_are_needed_in_a_small_sample(self, rng):
        # 100 draws, null value at the mode: about 50 draws under the kernel, more than
        # the 5 that a sample of this size needs, so the value is an estimate.
        dens, is_bound, _, n_local = _fisher_density(np.tanh(rng.normal(0.0, 0.2, 100)), 0.0)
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
        assert not full.is_lower_bound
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
        assert small.is_lower_bound and large.is_lower_bound
        assert 20 < small.bf10 < 400
        assert 5 < large.bf10 / small.bf10 < 20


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
        dens, is_bound, extrapolated, n_local = _fisher_density(np.tanh(z), 0.0)
        assert is_bound and n_local < 1.0
        assert np.isfinite(dens) and np.isnan(extrapolated)
        res = bayes_factor(np.tanh(z), eta=2.0, n_dim=2, details=True)
        assert res.is_lower_bound and res.bf10 > 50 and np.isnan(res.extrapolated)

    def test_normal_tail_needs_400_draws(self, rng):
        # In small samples the tail quantiles are too noisy to fit a Normal to (the
        # first version was wrong by more than a factor of ten in a quarter of
        # samples of 20 draws). Below 400 the extrapolation is the kernel estimate
        # where a draw is near the null value, and is not given where none is.
        from pybaycor.stats import _kernel_density, _normal_tail_logpdf

        z = rng.normal(0.6, 0.15, size=399)
        assert np.isnan(_normal_tail_logpdf(z, 0.0))
        assert np.isfinite(_normal_tail_logpdf(np.append(z, 0.6), 0.0))
        dens, is_bound, extrapolated, n_local = _fisher_density(np.tanh(z), 0.0)
        assert is_bound and n_local < 1.0 and np.isnan(extrapolated)
        ref = float(np.tanh(0.6 - 2.5 * 0.15))  # 2.5 standard deviations out: a few draws
        dens, is_bound, extrapolated, n_local = _fisher_density(np.tanh(z), ref)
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
            "bf10_is_lower_bound",
            "bf10_extrapolated",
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
        # Bayes factors: for a~b a lower bound, as high as 400 draws can show; near or
        # below one for b~c.
        assert df.loc["a~b", "bf10"] > 5 and df.loc["a~b", "bf10_is_lower_bound"]
        assert df.loc["b~c", "bf10"] < 2 and not df.loc["b~c", "bf10_is_lower_bound"]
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
        assert cols[-3:] == ["bf10", "bf10_is_lower_bound", "bf10_extrapolated"]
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
        assert default.loc["a~b", "bf10"] != old.loc["a~b", "bf10"]
        shared = ["bf10", "bf10_is_lower_bound", "bf10_extrapolated"]
        pd.testing.assert_frame_equal(default.drop(columns=shared), old.drop(columns=shared))
        with pytest.raises(ValueError, match="method must be"):
            correlation_summary(idata, bf_method="bogus")

    def test_lower_bound_column(self, idata):
        # a~b is centred on 0.6 with sd 0.08: no draw is near zero, so its Bayes factor
        # is a lower bound. b~c is centred on zero: an estimate.
        df = correlation_summary(idata)
        assert df["bf10_is_lower_bound"].dtype == bool
        assert df.loc["a~b", "bf10_is_lower_bound"] and not df.loc["b~c", "bf10_is_lower_bound"]
        assert 5 < df.loc["a~b", "bf10"] < 100  # what 400 draws can show
        assert df.loc["b~c", "bf10"] < 1
        # The kernel estimate on rho never says so, whatever it returns.
        old = correlation_summary(idata, bf_method="kde")
        assert not old["bf10_is_lower_bound"].any()
        assert old.loc["a~b", "bf10"] > 1e6

    def test_extrapolated_column(self, idata):
        # Three variables: a~b and a~c are far from zero (flagged), b~c straddles it.
        df = correlation_summary(idata)
        assert list(df.columns)[-3:] == ["bf10", "bf10_is_lower_bound", "bf10_extrapolated"]
        assert df["bf10_extrapolated"].dtype == float
        flagged = df["bf10_is_lower_bound"]
        assert flagged["a~b"] and not flagged["b~c"]
        # Not flagged: the same value as bf10, nothing is extrapolated.
        assert (df.loc[~flagged, "bf10_extrapolated"] == df.loc[~flagged, "bf10"]).all()
        # Flagged: never below the bound, and each row matches bayes_factor(details=True).
        given = flagged & df["bf10_extrapolated"].notna()
        assert (df.loc[given, "bf10_extrapolated"] >= df.loc[given, "bf10"]).all()
        da = idata["posterior"]["chol_corr"]
        for pair, row in df.iterrows():
            i, j = int(row["i"]), int(row["j"])
            ess = min(
                float(az.ess(da.isel(feature=i, feature2=j), method=m)) for m in ("bulk", "tail")
            )
            res = bayes_factor(
                correlation_samples(idata, i, j), eta=2.0, n_dim=3, ess=ess, details=True
            )
            assert row["bf10"] == pytest.approx(res.bf10), pair
            assert row["bf10_extrapolated"] == pytest.approx(res.extrapolated, nan_ok=True), pair
        # The kernel estimate on rho extrapolates nothing: the column repeats bf10.
        old = correlation_summary(idata, bf_method="kde")
        assert (old["bf10_extrapolated"] == old["bf10"]).all()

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
        assert df["bf10_is_lower_bound"].all()
        assert df["bf10"].max() < 10 * df["bf10"].min()
        extra = df["bf10_extrapolated"]
        assert 1e3 < extra["a~b"] < 1e2 * extra["a~b"] < extra["a~c"]
        assert 1e2 * extra["a~c"] < extra["b~c"] and np.isfinite(extra["b~c"])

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
        assert df.loc["a~b", "bf10_is_lower_bound"]
        assert np.isfinite(df.loc["a~b", "bf10"]) and np.isnan(df.loc["a~b", "bf10_extrapolated"])

    def test_bayes_factor_uses_the_effective_sample_size(self, idata):
        # The table passes the effective sample size of each coefficient (the smaller
        # of ArviZ's bulk and tail values) to the Bayes factor.
        da = idata["posterior"]["chol_corr"].isel(feature=0, feature2=1)
        ess = min(float(az.ess(da, method=m)) for m in ("bulk", "tail"))
        s = correlation_samples(idata, 0, 1)
        expected = bayes_factor(s, eta=2.0, n_dim=3, ess=ess)
        assert correlation_summary(idata).loc["a~b", "bf10"] == pytest.approx(expected)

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
        assert independent["bf10_is_lower_bound"] and correlated["bf10_is_lower_bound"]
        assert correlated["bf10"] < 0.3 * independent["bf10"]
