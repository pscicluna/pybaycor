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

    def test_degenerate_sample_is_nan(self):
        assert np.isnan(bayes_factor(np.full(50, 0.3), eta=2.0, n_dim=2))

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

    def test_samples_on_the_boundary_are_accepted(self, rng):
        samples = np.clip(rng.normal(0.9, 0.1, size=2000), -1.0, 1.0)
        assert (samples == 1.0).any()
        assert np.isfinite(bayes_factor(samples, eta=2.0, n_dim=2, ref_val=0.9))

    def test_numerically_zero_density_is_inf(self, rng):
        samples = np.tanh(rng.normal(3.0, 0.01, size=2000))
        assert bayes_factor(samples, eta=2.0, n_dim=2) == np.inf


# ------------------------------------------------- density on the Fisher z scale
def _kde_density(samples, ref_val):
    return float(sps.gaussian_kde(samples).evaluate([ref_val])[0])


def _normal_z(mean, sd):
    """Correlation whose Fisher transform is Normal, and its density."""
    dist = sps.norm(mean, sd)
    return (
        lambda rng, size: np.tanh(dist.rvs(size=size, random_state=rng)),
        lambda r: float(dist.pdf(np.arctanh(r)) / (1.0 - r**2)),
    )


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
    on a fine grid. Its Fisher transform is close to, but not exactly, Normal.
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


def _bimodal_z(m1, m2, sd):
    """Equal mixture of two Normals on the Fisher z scale, and its density."""

    def sampler(rng, size):
        first = rng.uniform(size=size) < 0.5
        return np.tanh(np.where(first, rng.normal(m1, sd, size), rng.normal(m2, sd, size)))

    def density(r):
        z = np.arctanh(r)
        return float(0.5 * (sps.norm(m1, sd).pdf(z) + sps.norm(m2, sd).pdf(z)) / (1.0 - r**2))

    return sampler, density


def _log10_errors(case, ref_val, n_draws=4000, n_rep=12, seed=11):
    """log10(estimate / truth) of both estimators over independent samples."""
    sampler, density = case
    truth = density(ref_val)
    rng = np.random.default_rng(seed)
    out = np.empty((n_rep, 2))
    for k in range(n_rep):
        samples = sampler(rng, n_draws)
        with np.errstate(divide="ignore"):
            out[k, 0] = np.log10(_kde_density(samples, ref_val) / truth)
            out[k, 1] = np.log10(_fisher_density(samples, ref_val) / truth)
    return out[:, 0], out[:, 1]


class TestFisherDensity:
    """The density estimate behind ``bayes_factor(method="fisher")``.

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
            pytest.param(_scaled_beta(3, 3), 0.0, id="beta-broad"),
            pytest.param(_scaled_beta(8, 2), 0.0, id="beta-skewed"),
            pytest.param(_scaled_beta(30, 1.5), 0.9, id="beta-at-boundary"),
            pytest.param(_scaled_beta(1.2, 60), -0.95, id="beta-at-lower-boundary"),
        ],
    )
    def test_accurate_where_draws_surround_the_point(self, case, ref_val):
        # In the bulk both estimators are kernel estimates and both are good: within
        # 0.15 dex (40%) in every sample. This also checks the Jacobian, for null
        # values other than zero.
        kde, fisher = _log10_errors(case, ref_val)
        assert np.abs(fisher).max() < 0.15
        assert np.abs(kde).max() < 0.15
        assert abs(np.median(fisher)) < 0.07

    @pytest.mark.parametrize(
        ("case", "max_bias", "max_scatter"),
        [
            pytest.param(_normal_z(0.45, 0.15), 0.1, 0.15, id="normal-z-3sd"),
            pytest.param(_normal_z(0.60, 0.15), 0.2, 0.3, id="normal-z-4sd"),
            pytest.param(_normal_z(0.75, 0.15), 0.3, 0.5, id="normal-z-5sd"),
            pytest.param(_normal_z(0.90, 0.15), 0.4, 0.7, id="normal-z-6sd"),
            pytest.param(_jeffreys(20, 0.7), 0.2, 0.25, id="jeffreys-n20-r0.7"),
            pytest.param(_jeffreys(50, 0.5), 0.2, 0.3, id="jeffreys-n50-r0.5"),
            pytest.param(_jeffreys(200, 0.3), 0.2, 0.4, id="jeffreys-n200-r0.3"),
        ],
    )
    def test_tail_is_estimated_within_a_factor_of_a_few(self, case, max_bias, max_scatter):
        # Zero is 3 to 6 standard deviations into the tail. The Fisher estimate stays
        # within a factor of a few of the truth, and it scatters less than the kernel
        # estimate on rho, whose error there grows without bound.
        kde, fisher = _log10_errors(case, 0.0)
        assert abs(np.median(fisher)) < max_bias
        assert fisher.std() < max_scatter
        assert fisher.std() <= kde.std()

    @pytest.mark.parametrize("sd_away", [5, 6])
    def test_kernel_estimate_on_rho_fails_in_the_far_tail(self, sd_away):
        # The reason for the change of default: at 5 standard deviations the kernel
        # estimate is wrong by many orders of magnitude (it underflows towards zero,
        # which gives an enormous or infinite Bayes factor).
        kde, fisher = _log10_errors(_normal_z(0.15 * sd_away, 0.15), 0.0)
        assert np.median(np.abs(kde)) > 5.0
        assert np.abs(fisher).max() < 2.0

    def test_few_draws(self):
        # 400 draws, zero at 4 standard deviations: still the right order of magnitude.
        kde, fisher = _log10_errors(_normal_z(0.6, 0.15), 0.0, n_draws=400, n_rep=20)
        assert abs(np.median(fisher)) < 0.5
        assert fisher.std() < 1.2
        assert fisher.std() < kde.std()

    def test_skewed_tail_is_overestimated_but_finite(self):
        # A posterior pressed against +1 is strongly skewed on the z scale, and its
        # thin tail towards zero is not Normal. The extrapolation overestimates the
        # density there (the Bayes factor is too small, by about two orders of
        # magnitude out of seven); the kernel estimate gives practically zero.
        kde, fisher = _log10_errors(_scaled_beta(30, 1.5), 0.0)
        assert 1.0 < np.median(fisher) < 3.5
        assert (kde < -20).all()

    def test_normal_tail_is_not_used_between_two_modes(self, rng):
        # Zero lies between the modes: few draws near it, but half of them beyond it,
        # so it is not a tail and no Normal is fitted. The result is the kernel
        # estimate on the z scale.
        sampler, _ = _bimodal_z(-0.8, 0.8, 0.1)
        samples = sampler(rng, 4000)
        z = np.arctanh(samples)
        assert _fisher_density(samples, 0.0) == pytest.approx(_kde_density(z, 0.0), rel=1e-12)

    def test_second_mode_on_the_far_side_does_not_distort_the_tail(self):
        # Two modes on the same side of zero. Only the tail facing zero is fitted, so
        # the farther mode does not inflate the width; the error is comparable to the
        # kernel estimate's (both about two orders of magnitude out of seven).
        kde, fisher = _log10_errors(_bimodal_z(0.3, 0.8, 0.05), 0.0)
        assert np.median(np.abs(fisher)) < np.median(np.abs(kde)) + 0.5
        assert np.median(np.abs(fisher)) < 3.0

    def test_blend_is_continuous(self, rng):
        # Moving the null value from the bulk into the tail changes the estimate
        # smoothly: no jump where the Normal tail starts to contribute.
        samples = np.tanh(rng.normal(0.5, 0.15, size=4000))
        refs = np.tanh(np.linspace(0.5, -0.3, 161))
        logd = np.log([_fisher_density(samples, r) for r in refs])
        assert np.all(np.isfinite(logd))
        assert np.abs(np.diff(logd)).max() < 0.6

    def test_mirror_symmetry(self, rng):
        samples = np.tanh(rng.normal(0.7, 0.15, size=3000))
        for ref in (0.0, 0.2, 0.6):
            assert _fisher_density(-samples, -ref) == pytest.approx(
                _fisher_density(samples, ref), rel=1e-9
            )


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
        # Bayes factors: strong for a~b, near/below one for b~c.
        assert df.loc["a~b", "bf10"] > 10
        assert df.loc["b~c", "bf10"] < 2
        assert df.loc["a~b", "bf10"] == pytest.approx(bayes_factor(s, eta=2.0, n_dim=3))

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
        assert cols[-1] == "bf10"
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

    def test_bf_method(self, idata):
        s = correlation_samples(idata, 0, 1)
        default = correlation_summary(idata)
        old = correlation_summary(idata, bf_method="kde")
        for method, df in (("fisher", default), ("kde", old)):
            assert df.loc["a~b", "bf10"] == pytest.approx(
                bayes_factor(s, eta=2.0, n_dim=3, method=method)
            )
        assert default.loc["a~b", "bf10"] != old.loc["a~b", "bf10"]
        pd.testing.assert_frame_equal(default.drop(columns="bf10"), old.drop(columns="bf10"))
        with pytest.raises(ValueError, match="method must be"):
            correlation_summary(idata, bf_method="bogus")
