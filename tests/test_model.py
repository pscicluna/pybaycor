"""Tests for :func:`pybaycor.model.build_model` and the two-piece Normal helpers."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pymc as pm
import pytensor
import pytest
import xarray as xr
from scipy import integrate
from scipy import stats as sps

from conftest import eval_at_point, free_rv_names, make_gaussian_data
from pybaycor import DEFAULT_PRIORS, CorrelationData, Standardisation, build_model
from pybaycor.model import (
    IMPUTATION_ATTR,
    INTEGRATED_OUT_MASK,
    MAX_AUTO_PATTERNS,
    ModelInfo,
    impute_missing,
    set_model_values,
    twopiece_logcdf,
    twopiece_logp,
    twopiece_logsf,
)

N = 20


@pytest.fixture(scope="module", autouse=True)
def fast_compile():
    """Skip the C compilation: these tests evaluate graphs once, they never sample."""
    with pytensor.config.change_flags(mode="FAST_COMPILE"):
        yield


@pytest.fixture(scope="module")
def xdata():
    return make_gaussian_data(N, 0.5, seed=3, mean=(10.0, -2.0), scales=(3.0, 0.5))


def _cens_upper(n_rows, col, shape):
    cens = np.zeros(shape, dtype=int)
    cens[:n_rows, col] = -1
    return cens


def _finite_logps(model):
    logps = model.point_logps()
    assert all(np.isfinite(v) for v in logps.values()), logps
    return logps


# ----------------------------------------------------------------------- cases
class TestCases:
    def test_observed_case(self, xdata):
        model, info = build_model(CorrelationData(xdata, names=["a", "b"]))
        assert isinstance(model, pm.Model)
        assert isinstance(info, ModelInfo)
        assert info.case == "observed"
        assert not info.has_latent
        assert info.n_points == N and info.n_dim == 2 and info.names == ["a", "b"]
        assert info.summary_vars == ["mu", "chol_stds", "chol_corr"]
        assert info.priors == DEFAULT_PRIORS
        names = free_rv_names(model)
        assert "chol_z" in names and "mu_z" in names
        assert not any(n.startswith("theta") for n in names)
        assert "vals" not in model.named_vars
        assert {"mu", "chol_stds", "chol_corr", "cov"} <= set(model.named_vars)
        assert model.named_vars_to_dims["chol_corr"] == ("feature", "feature2")
        assert list(model.coords["feature"]) == ["a", "b"]
        assert len(model.observed_RVs) == 1
        _finite_logps(model)

    def test_latent_case(self, xdata):
        model, info = build_model(CorrelationData(xdata, sigma=0.3))
        assert info.case == "latent"
        assert info.has_latent
        names = free_rv_names(model)
        assert "theta_z" in names
        assert "theta_free" not in names
        assert "vals" in model.named_vars
        assert model.named_vars_to_dims["vals"] == ("point", "feature")
        assert len(model.potentials) == 0
        _finite_logps(model)

    def test_missing_entries_are_latent_without_observation(self, xdata):
        values = xdata.copy()
        values[0, 1] = np.nan
        model, info = build_model(CorrelationData(values), marginalise_missing=False)
        assert info.case == "augmented"
        assert not info.marginalise_missing and info.n_marginalised == 0
        assert "theta_free" in free_rv_names(model)
        assert model["theta_free"].type.shape == (1,)
        assert not model.observed_RVs
        assert {p.name for p in model.potentials} == {"latent_logp"}
        _finite_logps(model)

    def test_missing_entries_of_exact_rows_are_integrated_out(self, xdata):
        values = xdata.copy()
        values[0, 1] = np.nan
        values[[3, 5], 0] = np.nan
        model, info = build_model(CorrelationData(values))
        assert info.case == "marginal"
        assert info.has_latent  # ``vals`` holds the imputed entries
        assert info.marginalise_missing and info.n_marginalised == 3
        assert free_rv_names(model) == {"mu_z", "chol_z"}
        assert not model.potentials
        shapes = {rv.name: tuple(rv.shape.eval()) for rv in model.observed_RVs}
        assert shapes == {
            "obs_marginal_01": (2, 1),
            "obs_marginal_10": (1, 1),
            "obs_marginal_11": (N - 3, 2),
        }
        assert model.named_vars_to_dims["vals"] == ("point", "feature")
        _finite_logps(model)

    def test_only_rows_without_latent_entries_are_integrated_out(self, xdata):
        values = xdata.copy()
        values[0, 1] = np.nan  # the rest of the row is exact: integrated out
        values[1, 1] = np.nan  # the rest of the row is uncertain: sampled
        values[2, 1] = np.nan  # the rest of the row is censored: sampled
        sig = np.zeros(values.shape)
        sig[1, 0] = 0.3
        cens = np.zeros(values.shape, dtype=int)
        cens[2, 0] = -1
        model, info = build_model(CorrelationData(values, sigma=sig, censoring=cens))
        assert info.case == "augmented"
        assert info.n_marginalised == 1
        assert model["theta_free"].type.shape == (3,)  # both entries of row 1, one of row 2
        assert model["theta_upper_raw"].type.shape == (1,)
        assert {rv.name for rv in model.observed_RVs} == {"obs_marginal_10", "obs_z"}
        assert {p.name for p in model.potentials} == {"latent_logp"}
        _finite_logps(model)
        # The old formulation samples all three.
        model, info = build_model(
            CorrelationData(values, sigma=sig, censoring=cens), marginalise_missing=False
        )
        assert info.n_marginalised == 0
        assert model["theta_free"].type.shape == (4,)

    @pytest.mark.filterwarnings("ignore:.*every variable missing:UserWarning")
    def test_row_with_nothing_observed_drops_out(self, xdata):
        values = xdata.copy()
        values[4] = np.nan
        model, info = build_model(CorrelationData(values))
        assert info.case == "marginal" and info.n_marginalised == 2
        shapes = {rv.name: tuple(rv.shape.eval()) for rv in model.observed_RVs}
        assert shapes == {"obs_marginal_11": (N - 1, 2)}
        # In a mixed model the empty row adds no parameters either.
        sig = np.zeros(values.shape)
        sig[:, 0] = 0.3
        model, info = build_model(CorrelationData(values, sigma=sig))
        assert info.case == "augmented" and info.n_marginalised == 2
        assert model["theta_free"].type.shape == (N - 1,)
        assert not any(rv.name.startswith("obs_marginal_") for rv in model.observed_RVs)
        _finite_logps(model)
        # With uncertainties on every entry the model keeps the classic hierarchical
        # structure, in which the empty row is sampled like any other.
        for marginalise in (True, False):
            model, info = build_model(
                CorrelationData(values, sigma=0.3), marginalise_missing=marginalise
            )
            assert info.case == "latent" and info.n_marginalised == 0
            assert tuple(model["theta_z"].shape.eval()) == (N, 2)
            _finite_logps(model)

    def test_missing_uncertain_entry_skips_normal_likelihood(self, xdata):
        values = xdata.copy()
        values[0, 1] = np.nan
        model, info = build_model(CorrelationData(values, sigma=0.3))
        assert info.case == "latent"
        assert model["obs_z"].type.shape == (values.size - 1,)
        _finite_logps(model)

    def test_augmented_free(self, xdata):
        sig = np.zeros(xdata.shape)
        sig[:, 0] = 0.3
        model, info = build_model(CorrelationData(xdata, sigma=sig))
        assert info.case == "augmented"
        names = free_rv_names(model)
        assert "theta_free" in names
        assert "theta_z" not in names
        assert not any(n.endswith("_raw") for n in names)
        assert {p.name for p in model.potentials} == {"latent_logp"}
        assert model["theta_free"].type.shape == (N,)
        _finite_logps(model)

    @pytest.mark.parametrize(
        ("kind", "rv"),
        [("upper", "theta_upper_raw"), ("lower", "theta_lower_raw")],
    )
    def test_augmented_exact_limits(self, xdata, kind, rv):
        cens = np.zeros(xdata.shape, dtype=object)
        cens[:3, 1] = kind
        model, info = build_model(CorrelationData(xdata, censoring=cens))
        assert info.case == "augmented"
        names = free_rv_names(model)
        assert rv in names
        assert model[rv].type.shape == (3,)
        assert "theta_free" not in names
        assert "obs_z" not in model.named_vars  # no uncertain entries, no obs channel
        _finite_logps(model)

    def test_augmented_exact_interval(self, xdata):
        lo = np.full(xdata.shape, np.nan)
        hi = np.full(xdata.shape, np.nan)
        lo[:2, 0] = xdata[:2, 0] - 1.0
        hi[:2, 0] = xdata[:2, 0] + 1.0
        model, info = build_model(CorrelationData(xdata, lower=lo, upper=hi))
        assert info.case == "augmented"
        assert "theta_interval_raw" in free_rv_names(model)
        assert model["theta_interval_raw"].type.shape == (2,)
        _finite_logps(model)

    def test_augmented_all_kinds_at_once(self, xdata):
        sig = np.zeros(xdata.shape)
        sig[:5, 0] = 0.2  # uncertain observed
        sig[6, 1] = 0.3  # uncertain upper limit
        cens = np.zeros(xdata.shape, dtype=int)
        cens[6, 1] = -1  # uncertain upper limit
        cens[7, 1] = -1  # exact upper limit
        cens[8, 0] = 1  # exact lower limit
        lo = np.full(xdata.shape, np.nan)
        hi = np.full(xdata.shape, np.nan)
        lo[9, 1], hi[9, 1] = xdata[9, 1] - 1, xdata[9, 1] + 1  # exact interval
        model, info = build_model(
            CorrelationData(xdata, sigma=sig, censoring=cens, lower=lo, upper=hi)
        )
        assert info.case == "augmented"
        names = free_rv_names(model)
        assert {"theta_free", "theta_upper_raw", "theta_lower_raw", "theta_interval_raw"} <= names
        assert model["theta_free"].type.shape == (6,)
        pots = {p.name for p in model.potentials}
        assert pots == {"latent_logp", "obs_upper_logp"}
        assert "obs_z" in model.named_vars
        _finite_logps(model)


# --------------------------------------------------------------------- options
class TestOptions:
    def test_robust_adds_nu(self, xdata):
        model, info = build_model(CorrelationData(xdata), robust=True)
        assert info.robust
        assert "nu_minus_one" in free_rv_names(model)
        assert "nu" in model.named_vars
        assert info.summary_vars[-1] == "nu"
        _finite_logps(model)

    def test_robust_latent_and_augmented(self, xdata):
        model, _ = build_model(CorrelationData(xdata, sigma=0.3), robust=True)
        assert {"theta_z", "nu_minus_one"} <= free_rv_names(model)
        _finite_logps(model)
        cens = _cens_upper(2, 1, xdata.shape)
        model, _ = build_model(CorrelationData(xdata, censoring=cens), robust=True)
        assert {"theta_upper_raw", "nu_minus_one"} <= free_rv_names(model)
        _finite_logps(model)

    def test_error_scale(self, xdata):
        model, info = build_model(CorrelationData(xdata, sigma=0.3), error_scale=True)
        assert info.error_scale
        assert "error_scale" in free_rv_names(model)
        assert model.named_vars_to_dims["error_scale"] == ("feature",)
        assert "error_scale" in info.summary_vars
        _finite_logps(model)

    def test_error_scale_without_uncertainties(self, xdata):
        # Nothing to scale in the observed case: the model builds without the factor
        # and says so.
        with pytest.warns(UserWarning, match="error_scale=True has no effect"):
            model, info = build_model(CorrelationData(xdata), error_scale=True)
        assert info.case == "observed"
        assert not info.error_scale
        assert "error_scale" not in free_rv_names(model)
        assert "error_scale" not in info.summary_vars

    def test_per_variable_priors(self, xdata):
        # xdata has two variables.
        priors = {"mu": ([0.0, 1.0], [1.0, 2.0]), "sigma": [1.0, 2.0]}
        model, info = build_model(CorrelationData(xdata), priors=priors)
        np.testing.assert_array_equal(info.priors["mu"][1], [1.0, 2.0])
        np.testing.assert_array_equal(info.priors["sigma"], [1.0, 2.0])
        assert np.isfinite(model.compile_logp()(model.initial_point()))

    @pytest.mark.parametrize(
        "priors",
        [
            {"mu": (0.0, 0.0)},
            {"mu": (0.0, [1.0, 2.0, 3.0])},
            {"mu": 3.0},
            {"sigma": -1.0},
            {"sigma": [1.0, 2.0, 3.0]},
            {"eta": 0.0},
            {"nu_rate": [1.0, 2.0]},
        ],
    )
    def test_invalid_priors_raise(self, xdata, priors):
        with pytest.raises(ValueError, match="priors"):
            build_model(CorrelationData(xdata), priors=priors)

    def test_mutable_missing_mask_is_fixed(self, xdata):
        from pybaycor.model import set_model_values

        values = xdata.copy()
        values[0, 0] = np.nan
        model, info = build_model(CorrelationData(values), mutable_values=True)
        with pytest.raises(ValueError, match="is_missing differs"):
            set_model_values(model, info, CorrelationData(xdata))

    def test_mutable_values(self, xdata, rng):
        from pybaycor.model import set_model_values

        sig = np.full(xdata.shape, 0.3)
        sig[:, 1] = 0.0
        cens = np.zeros(xdata.shape, dtype=int)
        cens[:3, 1] = -1
        cd = CorrelationData(xdata, sigma=sig, censoring=cens)
        model, info = build_model(cd, mutable_values=True)
        assert info.mutable_values
        assert {"fixed_values_z", "free_init_z", "obs_values_z"} <= set(model.named_vars)
        logp = model.compile_logp()
        point = model.initial_point()
        before = logp(point)
        # Flag-based limits are the values themselves, so the censored entries keep
        # their values (as null_pvalue does); only the observed values move.
        moved = np.where(cens == 0, xdata + 0.7, xdata)
        shifted = CorrelationData(moved, sigma=sig, censoring=cens)
        set_model_values(model, info, shifted)
        after = logp(point)
        assert np.isfinite(before) and np.isfinite(after) and before != after
        # The fixed entries of ``vals`` now reflect the new data.
        vals = eval_at_point(model, ["vals"], point)["vals"]
        fixed = cd.is_fixed
        np.testing.assert_allclose(vals[fixed], shifted.values[fixed])
        with pytest.raises(ValueError, match="mutable_values"):
            set_model_values(build_model(cd)[0], build_model(cd)[1], shifted)
        with pytest.raises(ValueError, match="same shape"):
            set_model_values(model, info, CorrelationData(xdata[:-1], sigma=sig[:-1]))
        # Same shape but a different uncertainty/censoring pattern must be rejected.
        other_sig = sig.copy()
        other_sig[0, 1] = 0.3
        with pytest.raises(ValueError, match="sigma_lower differs"):
            set_model_values(model, info, CorrelationData(xdata, sigma=other_sig, censoring=cens))
        other_cens = cens.copy()
        other_cens[5, 1] = -1
        with pytest.raises(ValueError, match="censoring differs"):
            set_model_values(model, info, CorrelationData(xdata, sigma=sig, censoring=other_cens))
        # A shifted limit (same flags) is a different censoring pattern too.
        with pytest.raises(ValueError, match="upper differs"):
            set_model_values(model, info, CorrelationData(xdata + 0.7, sigma=sig, censoring=cens))

    def test_independent(self, xdata):
        model, info = build_model(CorrelationData(xdata), independent=True)
        assert info.independent
        names = free_rv_names(model)
        assert "chol_z" not in names
        assert "stds_z" in names
        out = eval_at_point(model, ["chol_corr", "cov", "chol_stds"])
        np.testing.assert_allclose(out["chol_corr"], np.eye(2))
        np.testing.assert_allclose(out["cov"], np.diag(out["chol_stds"] ** 2))
        _finite_logps(model)

    def test_priors_override(self, xdata):
        model, info = build_model(CorrelationData(xdata), priors={"eta": 1.0, "mu": (1.0, 2.0)})
        assert info.priors["eta"] == 1.0
        assert info.priors["mu"] == (1.0, 2.0)
        assert info.priors["sigma"] == DEFAULT_PRIORS["sigma"]
        _finite_logps(model)

    def test_priors_do_not_mutate_defaults(self, xdata):
        before = dict(DEFAULT_PRIORS)
        build_model(CorrelationData(xdata), priors={"eta": 7.0})
        assert DEFAULT_PRIORS == before

    def test_unknown_prior_key_raises(self, xdata):
        with pytest.raises(ValueError, match="Unknown prior keys \\['bogus'\\]"):
            build_model(CorrelationData(xdata), priors={"bogus": 1.0})

    def test_standardize_false_is_identity(self, xdata):
        _, info = build_model(CorrelationData(xdata), standardize=False)
        np.testing.assert_array_equal(info.transform.loc, 0.0)
        np.testing.assert_array_equal(info.transform.scale, 1.0)

    def test_standardize_true_uses_data(self, xdata):
        cd = CorrelationData(xdata)
        _, info = build_model(cd)
        expected = Standardisation.from_data(cd)
        np.testing.assert_allclose(info.transform.loc, expected.loc)
        np.testing.assert_allclose(info.transform.scale, expected.scale)

    def test_explicit_transform(self, xdata):
        tr = Standardisation(np.array([1.0, 2.0]), np.array([3.0, 4.0]))
        model, info = build_model(CorrelationData(xdata), transform=tr)
        assert info.transform is tr
        out = eval_at_point(model, ["mu"])
        # mu_z starts at the prior mean (0), so mu == loc at the initial point.
        np.testing.assert_allclose(out["mu"], tr.loc)

    def test_three_dimensions(self, rng):
        x = rng.normal(size=(15, 3))
        model, info = build_model(CorrelationData(x, names=list("abc")))
        assert info.n_dim == 3
        out = eval_at_point(model, ["chol_corr", "cov"])
        assert out["chol_corr"].shape == (3, 3)
        assert out["cov"].shape == (3, 3)
        _finite_logps(model)


# ------------------------------------------------------------------- finiteness
class TestFiniteLogp:
    def test_asymmetric_sigma(self, xdata):
        lo = np.full(xdata.shape, 0.2)
        hi = np.full(xdata.shape, 0.5)
        model, _ = build_model(CorrelationData(xdata, sigma_lower=lo, sigma_upper=hi))
        assert {p.name for p in model.potentials} == {"obs_asym_logp"}
        _finite_logps(model)

    def test_asymmetric_sigma_augmented(self, xdata):
        lo = np.zeros(xdata.shape)
        hi = np.zeros(xdata.shape)
        lo[:4, 0], hi[:4, 0] = 0.2, 0.5
        model, info = build_model(CorrelationData(xdata, sigma_lower=lo, sigma_upper=hi))
        assert info.case == "augmented"
        assert "obs_asym_logp" in {p.name for p in model.potentials}
        _finite_logps(model)

    def test_uncertain_limits(self, xdata):
        sig = np.full(xdata.shape, 0.3)
        cens = np.zeros(xdata.shape, dtype=int)
        cens[:3, 1] = -1
        cens[3:5, 0] = 1
        model, info = build_model(CorrelationData(xdata, sigma=sig, censoring=cens))
        assert info.case == "latent"
        assert {p.name for p in model.potentials} == {"obs_upper_logp", "obs_lower_logp"}
        _finite_logps(model)

    def test_uncertain_interval(self, xdata):
        sig = np.full(xdata.shape, 0.3)
        lo = np.full(xdata.shape, np.nan)
        hi = np.full(xdata.shape, np.nan)
        lo[:3, 1] = xdata[:3, 1] - 0.5
        hi[:3, 1] = xdata[:3, 1] + 0.5
        model, _ = build_model(CorrelationData(xdata, sigma=sig, lower=lo, upper=hi))
        assert "obs_interval_logp" in {p.name for p in model.potentials}
        _finite_logps(model)

    def test_uncertain_asymmetric_interval_with_error_scale(self, xdata):
        lo_s = np.full(xdata.shape, 0.2)
        hi_s = np.full(xdata.shape, 0.4)
        lo = np.full(xdata.shape, np.nan)
        hi = np.full(xdata.shape, np.nan)
        lo[:3, 1] = xdata[:3, 1] - 0.5
        hi[:3, 1] = xdata[:3, 1] + 0.5
        cd = CorrelationData(xdata, sigma_lower=lo_s, sigma_upper=hi_s, lower=lo, upper=hi)
        model, _ = build_model(cd, error_scale=True, robust=True)
        _finite_logps(model)

    def test_exact_interval(self, xdata):
        lo = np.full(xdata.shape, np.nan)
        hi = np.full(xdata.shape, np.nan)
        lo[:3, 1] = xdata[:3, 1] - 0.5
        hi[:3, 1] = xdata[:3, 1] + 0.5
        model, _ = build_model(CorrelationData(xdata, lower=lo, upper=hi))
        _finite_logps(model)

    def test_robust_model_with_missing_entries(self, xdata):
        data = xdata.copy()
        data[[1, 4], 0] = np.nan
        data[2, 1] = np.nan
        for marginalise, case in ((False, "augmented"), (True, "marginal")):
            model, info = build_model(
                CorrelationData(data), robust=True, marginalise_missing=marginalise
            )
            assert info.case == case and info.robust
            assert "nu_minus_one" in free_rv_names(model)
            assert ("theta_free" in free_rv_names(model)) is not marginalise
            ip = model.initial_point()
            assert np.isfinite(model.compile_logp()(ip))
            assert np.isfinite(model.compile_dlogp()(ip)).all()

    @pytest.mark.parametrize("independent", [False, True])
    def test_raw_units_start_near_the_data(self, independent):
        # Without standardisation the default start (means 0, scales of order 1) is
        # thousands of standard deviations from data like these.
        rng = np.random.default_rng(7)
        data = 1.0e4 + 50.0 * rng.normal(size=(30, 2))
        priors = {"mu": (1.0e4, 1.0e3), "sigma": 100.0}
        model, _ = build_model(
            CorrelationData(data), standardize=False, priors=priors, independent=independent
        )
        ip = model.initial_point()
        np.testing.assert_allclose(ip["mu_z"], np.median(data, axis=0))
        assert model.compile_logp()(ip) > -1.0e4

    def test_standardised_start_is_unchanged(self, xdata):
        model, _ = build_model(CorrelationData(xdata))
        np.testing.assert_array_equal(model.initial_point()["mu_z"], 0.0)

    def test_compiled_logp_and_gradient_finite(self, xdata):
        sig = np.zeros(xdata.shape)
        sig[:5, 0] = 0.2
        cens = _cens_upper(3, 1, xdata.shape)
        model, _ = build_model(CorrelationData(xdata, sigma=sig, censoring=cens), robust=True)
        ip = model.initial_point()
        logp = model.compile_logp()(ip)
        assert np.isfinite(logp)
        dlogp = model.compile_dlogp()(ip)
        assert np.isfinite(dlogp).all()


# ------------------------------------------------------------- back-transform
class TestBackTransform:
    @pytest.mark.parametrize("standardize", [True, False])
    def test_cov_is_consistent(self, xdata, standardize):
        model, _ = build_model(CorrelationData(xdata), standardize=standardize)
        out = eval_at_point(model, ["mu", "chol_stds", "cov", "chol_corr"])
        stds, corr, cov = out["chol_stds"], out["chol_corr"], out["cov"]
        np.testing.assert_allclose(np.diag(corr), 1.0)
        np.testing.assert_allclose(corr, corr.T)
        np.testing.assert_allclose(cov, np.diag(stds) @ corr @ np.diag(stds), rtol=1e-10)
        assert (stds > 0).all()

    def test_mu_and_stds_in_data_units(self, xdata):
        cd = CorrelationData(xdata)
        model, info = build_model(cd)
        out = eval_at_point(model, ["mu", "chol_stds"])
        tr = info.transform
        ip = model.initial_point()
        np.testing.assert_allclose(out["mu"], ip["mu_z"] * tr.scale + tr.loc)
        # chol_stds = stds_z * scale, and the standardised model starts at stds_z = 1.
        np.testing.assert_allclose(out["chol_stds"], tr.scale)
        # In raw units there is no back-transform, and the model starts at the spread of
        # the data, which is that same scale.
        zmodel, _ = build_model(cd, standardize=False)
        zout = eval_at_point(zmodel, ["chol_stds"])
        np.testing.assert_allclose(zout["chol_stds"], tr.scale)

    def test_vals_fixed_entries_equal_data(self, xdata):
        sig = np.zeros(xdata.shape)
        sig[:4, 0] = 0.3
        cens = _cens_upper(3, 1, xdata.shape)
        cd = CorrelationData(xdata, sigma=sig, censoring=cens)
        model, _ = build_model(cd)
        vals = eval_at_point(model, ["vals"])["vals"]
        assert vals.shape == xdata.shape
        np.testing.assert_allclose(vals[cd.is_fixed], xdata[cd.is_fixed], rtol=1e-10, atol=1e-10)
        # Uncertain entries start at the data value.
        np.testing.assert_allclose(vals[:4, 0], xdata[:4, 0], rtol=1e-8)

    def test_vals_respect_limits_at_initial_point(self, xdata):
        cens = np.zeros(xdata.shape, dtype=int)
        cens[:3, 1] = -1
        cens[3:6, 0] = 1
        lo = np.full(xdata.shape, np.nan)
        hi = np.full(xdata.shape, np.nan)
        lo[6:8, 1] = xdata[6:8, 1] - 0.7
        hi[6:8, 1] = xdata[6:8, 1] + 0.3
        cd = CorrelationData(xdata, censoring=cens, lower=lo, upper=hi)
        model, _ = build_model(cd)
        vals = eval_at_point(model, ["vals"])["vals"]
        assert (vals[cd.is_upper_limit] < cd.upper[cd.is_upper_limit]).all()
        assert (vals[cd.is_lower_limit] > cd.lower[cd.is_lower_limit]).all()
        assert (vals[cd.is_interval] > cd.lower[cd.is_interval]).all()
        assert (vals[cd.is_interval] < cd.upper[cd.is_interval]).all()
        np.testing.assert_allclose(vals[cd.is_fixed], xdata[cd.is_fixed])

    def test_vals_respect_limits_at_random_points(self, xdata, rng):
        cens = np.zeros(xdata.shape, dtype=int)
        cens[:3, 1] = -1
        cens[3:6, 0] = 1
        lo = np.full(xdata.shape, np.nan)
        hi = np.full(xdata.shape, np.nan)
        lo[6:8, 1] = xdata[6:8, 1] - 0.7
        hi[6:8, 1] = xdata[6:8, 1] + 0.3
        cd = CorrelationData(xdata, censoring=cens, lower=lo, upper=hi)
        model, _ = build_model(cd)
        point = model.initial_point()
        for _ in range(5):
            for key in ("theta_upper_raw", "theta_lower_raw", "theta_interval_raw"):
                point[key] = rng.normal(scale=3.0, size=point[key].shape)
            vals = eval_at_point(model, ["vals"], point)["vals"]
            assert (vals[cd.is_upper_limit] < cd.upper[cd.is_upper_limit]).all()
            assert (vals[cd.is_lower_limit] > cd.lower[cd.is_lower_limit]).all()
            assert (vals[cd.is_interval] > cd.lower[cd.is_interval]).all()
            assert (vals[cd.is_interval] < cd.upper[cd.is_interval]).all()

    def test_latent_vals_at_initial_point(self, xdata):
        cd = CorrelationData(xdata, sigma=0.3)
        model, _ = build_model(cd)
        vals = eval_at_point(model, ["vals"])["vals"]
        np.testing.assert_allclose(vals, xdata, rtol=1e-8)


# ----------------------------------------------------------- augmented density
class TestAugmentedDensity:
    """The augmented potential must equal the plain multivariate density on the rows."""

    def test_pseudo_prior_cancels(self, xdata, rng):
        sig = np.zeros(xdata.shape)
        sig[:4, 0] = 0.3
        cd = CorrelationData(xdata, sigma=sig)
        model, _ = build_model(cd, standardize=False)
        # The pseudo-prior on theta_free plus the potential must equal the plain
        # multivariate Normal density of the assembled rows.
        point = model.initial_point()
        point["theta_free"] = xdata[:4, 0] + rng.normal(size=4)
        fn = model.compile_fn(
            model.replace_rvs_by_values([model["mu_z"], model["cov"], model["vals"]]),
            inputs=model.value_vars,
            on_unused_input="ignore",
        )
        mu_z, cov, vals = fn(point)
        logps = model.point_logps(point, round_vals=10)
        got = float(logps["latent_logp"]) + float(logps["theta_free"])
        expected = sps.multivariate_normal(mu_z, cov).logpdf(vals).sum()
        assert got == pytest.approx(expected, rel=1e-8)


# ------------------------------------------------- integrated-out missing entries
CHOL = "chol_z_cholesky-cov-packed__"


def _missing_3d():
    """Exact 3-D data with several missingness patterns and one empty row."""
    rng = np.random.default_rng(11)
    cov = np.array([[1.0, 0.5, 0.2], [0.5, 2.0, -0.3], [0.2, -0.3, 1.5]])
    values = rng.multivariate_normal([1.0, 2.0, 3.0], cov, size=14)
    values[[0, 1], 1] = np.nan
    values[2, [0, 2]] = np.nan
    values[3, 2] = np.nan
    values[4, :] = np.nan
    return values


def _perturbed_point(model, seed=5):
    """A point away from the initial one, with non-zero correlations."""
    rng = np.random.default_rng(seed)
    point = model.initial_point()
    point["mu_z"] = point["mu_z"] + rng.normal(scale=0.3, size=point["mu_z"].shape)
    point[CHOL] = point[CHOL] + rng.normal(scale=0.3, size=point[CHOL].shape)
    return point


def _population(model, point):
    """``mu``, ``cov`` and ``vals`` of the model at ``point``, in data units."""
    out = eval_at_point(model, ["mu", "cov", "vals"], point)
    return out["mu"], out["cov"], out["vals"]


def _nu(point):
    return 1.0 + float(np.exp(point["nu_minus_one_log__"]))


def _marginal_logpdf(row, mu, cov, nu=None):
    """Log-density of the observed entries of ``row``; zero if nothing is observed."""
    obs = np.nonzero(~np.isnan(row))[0]
    if obs.size == 0:
        return 0.0
    sub = cov[np.ix_(obs, obs)]
    if nu is None:
        return sps.multivariate_normal(mu[obs], sub).logpdf(row[obs])
    return sps.multivariate_t(mu[obs], sub, df=nu).logpdf(row[obs])


def _conditional(row, mu, cov):
    """Conditional mean and covariance of the missing entries of ``row``.

    Also returns the Mahalanobis distance of the observed entries.
    """
    obs = np.nonzero(~np.isnan(row))[0]
    mis = np.nonzero(np.isnan(row))[0]
    if obs.size == 0:
        return mu[mis], cov[np.ix_(mis, mis)], 0.0
    gain = np.linalg.solve(cov[np.ix_(obs, obs)], cov[np.ix_(obs, mis)])
    resid = row[obs] - mu[obs]
    mean = mu[mis] + resid @ gain
    cond_cov = cov[np.ix_(mis, mis)] - cov[np.ix_(mis, obs)] @ gain
    delta = resid @ np.linalg.solve(cov[np.ix_(obs, obs)], resid)
    return mean, cond_cov, delta


def _expected_means(values, mu, cov):
    """``values`` with every missing entry replaced by its conditional mean."""
    out = values.copy()
    for row in out:
        mis = np.isnan(row)
        if mis.any():
            row[mis] = _conditional(row, mu, cov)[0]
    return out


def _with_mask(idata, mask):
    """Add the constant data that a sampler stores for a model with integrated-out rows."""
    if mask.dtype == bool:
        # The code of the family, as build_model stores it.
        mask = mask * (2 if "nu" in idata["posterior"] else 1)
    constant = xr.Dataset({"integrated_out": (("point", "feature"), mask.astype("int8"))})
    return xr.DataTree.from_dict(
        {"posterior": idata["posterior"].to_dataset(), "constant_data": constant}
    )


def _fake_posterior(mu, cov, vals, n_draws, nu=None):
    """A two-chain posterior in which every draw has the same population parameters."""
    n, d = vals.shape
    post = xr.Dataset(
        {
            "mu": (("chain", "draw", "feature"), np.broadcast_to(mu, (2, n_draws, d)).copy()),
            "cov": (
                ("chain", "draw", "feature", "feature2"),
                np.broadcast_to(cov, (2, n_draws, d, d)).copy(),
            ),
            "vals": (
                ("chain", "draw", "point", "feature"),
                np.broadcast_to(vals, (2, n_draws, n, d)).copy(),
            ),
        }
    )
    if nu is not None:
        post["nu"] = (("chain", "draw"), np.full((2, n_draws), nu))
    return xr.DataTree.from_dict({"posterior": post})


@pytest.mark.filterwarnings("ignore:.*every variable missing:UserWarning")
class TestMarginalisedMissing:
    """Missing entries of exact rows are integrated out analytically."""

    @pytest.mark.parametrize("robust", [False, True])
    def test_density_is_the_marginal_of_the_observed_entries(self, robust):
        values = _missing_3d()
        model, info = build_model(CorrelationData(values), standardize=False, robust=robust)
        assert info.case == "marginal" and info.n_marginalised == 8
        point = _perturbed_point(model)
        mu, cov, _ = _population(model, point)
        assert abs(cov[0, 1]) > 1e-3  # a point with correlations
        nu = _nu(point) if robust else None
        logps = model.point_logps(point, round_vals=12)
        terms = {k: float(v) for k, v in logps.items() if k.startswith("obs_marginal_")}
        assert set(terms) == {
            "obs_marginal_010",
            "obs_marginal_101",
            "obs_marginal_110",
            "obs_marginal_111",
        }
        for name, got in terms.items():
            pattern = np.array([c == "1" for c in name.removeprefix("obs_marginal_")])
            rows = values[(~np.isnan(values) == pattern).all(axis=1)]
            expected = sum(_marginal_logpdf(row, mu, cov, nu) for row in rows)
            assert got == pytest.approx(expected, rel=1e-8), name
        # Nothing else depends on the data: the row without observations drops out.
        assert set(logps) - set(terms) == free_rv_names(model)

    @pytest.mark.parametrize("robust", [False, True])
    def test_equals_the_latent_formulation_integrated_over_the_missing_entry(self, robust, xdata):
        # One missing entry: integrating the joint density of the latent formulation
        # over that entry numerically must give the density of the new formulation.
        values = xdata[:8].copy()
        values[2, 1] = np.nan
        cd = CorrelationData(values)
        marginal, _ = build_model(cd, robust=robust)
        latent, _ = build_model(cd, robust=robust, marginalise_missing=False)
        point = marginal.initial_point()
        point["mu_z"] = np.array([0.2, -0.1])
        point[CHOL] = np.array([0.1, 0.5, -0.2])
        expected = float(marginal.compile_logp()(point))
        latent_logp = latent.compile_logp()

        def joint(value):
            return np.exp(float(latent_logp({**point, "theta_free": np.array([value])})))

        integral, _ = integrate.quad(joint, -np.inf, np.inf, epsabs=0.0, epsrel=1e-10)
        assert np.log(integral) == pytest.approx(expected, rel=1e-7)

    @pytest.mark.parametrize("robust", [False, True])
    def test_mixed_rows(self, robust, rng):
        # Rows with an uncertain entry keep their latent values, also the missing ones.
        values = _missing_3d()
        sig = np.zeros(values.shape)
        sig[[0, 6, 7], 0] = 0.3
        cd = CorrelationData(values, sigma=sig)
        model, info = build_model(cd, standardize=False, robust=robust)
        assert info.case == "augmented"
        assert info.n_marginalised == 7  # rows 1 to 4; row 0 has an uncertain entry
        assert model["theta_free"].type.shape == (4,)
        point = _perturbed_point(model)
        point["theta_free"] = point["theta_free"] + rng.normal(scale=0.3, size=4)
        mu, cov, vals = _population(model, point)
        nu = _nu(point) if robust else None
        logps = model.point_logps(point, round_vals=12)
        integrated = np.array([False, True, True, True, True] + [False] * 9)
        got = sum(float(v) for k, v in logps.items() if k.startswith("obs_marginal_"))
        expected = sum(_marginal_logpdf(row, mu, cov, nu) for row in values[integrated])
        assert got == pytest.approx(expected, rel=1e-8)
        # The other rows: the full density of their assembled true values.
        got = float(logps["latent_logp"]) + float(logps["theta_free"])
        expected = sum(_marginal_logpdf(row, mu, cov, nu) for row in vals[~integrated])
        assert got == pytest.approx(expected, rel=1e-8)
        np.testing.assert_allclose(vals[0, [0, 1]], point["theta_free"][:2])

    @pytest.mark.parametrize("robust", [False, True])
    @pytest.mark.parametrize("standardize", [True, False])
    def test_vals_are_empty_where_entries_are_integrated_out(self, robust, standardize):
        # The integrated-out entries are not in the graph: ``vals`` is NaN there, which
        # cannot be mistaken for an inferred value, and the model says which they are.
        values = _missing_3d()
        model, info = build_model(CorrelationData(values), standardize=standardize, robust=robust)
        _, _, vals = _population(model, _perturbed_point(model))
        present = ~np.isnan(values)
        np.testing.assert_allclose(vals[present], values[present], rtol=1e-10, atol=1e-10)
        assert np.isnan(vals[~present]).all()
        mask = model[INTEGRATED_OUT_MASK]
        assert model.named_vars_to_dims[INTEGRATED_OUT_MASK] == ("point", "feature")
        assert mask in model.data_vars
        np.testing.assert_array_equal(mask.get_value() != 0, ~present)
        assert int((mask.get_value() != 0).sum()) == info.n_marginalised == 8

    def test_mask_marks_only_the_integrated_out_entries(self):
        # In mixed data the missing entries of rows with a latent value are sampled,
        # and a model without integrated-out entries has no mask at all.
        values = _missing_3d()
        sig = np.zeros(values.shape)
        sig[[0, 6, 7], 0] = 0.3
        cd = CorrelationData(values, sigma=sig)
        model, _ = build_model(cd)
        expected = np.isnan(values)
        expected[0] = False  # row 0 has an uncertain entry
        np.testing.assert_array_equal(model[INTEGRATED_OUT_MASK].get_value(), expected)
        vals = eval_at_point(model, ["vals"])["vals"]
        np.testing.assert_array_equal(np.isnan(vals), expected)
        for other in (
            build_model(cd, marginalise_missing=False)[0],
            build_model(CorrelationData(values, sigma=0.3))[0],
            build_model(CorrelationData(np.nan_to_num(values)))[0],
        ):
            assert INTEGRATED_OUT_MASK not in other.named_vars

    def test_mutable_values(self):
        values = _missing_3d()
        cd = CorrelationData(values)
        model, info = build_model(cd, mutable_values=True)
        assert info.case == "marginal"
        assert "fixed_values_z" in model.named_vars
        logp = model.compile_logp()
        point = _perturbed_point(model)
        before = float(logp(point))
        moved = CorrelationData(values * 1.3 + 0.2)
        set_model_values(model, info, moved)
        after = float(logp(point))
        rebuilt, _ = build_model(moved, transform=info.transform)
        assert after != before
        assert after == pytest.approx(float(rebuilt.compile_logp()(point)), rel=1e-10)
        other = values.copy()
        other[5, 0] = np.nan
        with pytest.raises(ValueError, match="is_missing differs"):
            set_model_values(model, info, CorrelationData(other))

    def test_mutable_values_mixed_rows(self):
        values = _missing_3d()
        sig = np.zeros(values.shape)
        sig[[0, 6, 7], 0] = 0.3
        model, info = build_model(CorrelationData(values, sigma=sig), mutable_values=True)
        logp = model.compile_logp()
        point = _perturbed_point(model)
        moved = CorrelationData(values * 1.3 + 0.2, sigma=sig)
        set_model_values(model, info, moved)
        rebuilt, _ = build_model(moved, transform=info.transform)
        # The starting values of the latent entries follow the data, the density at a
        # given point does not depend on them.
        assert set(point) == set(rebuilt.initial_point())
        assert float(logp(point)) == pytest.approx(float(rebuilt.compile_logp()(point)), rel=1e-10)


@pytest.mark.filterwarnings("ignore:.*every variable missing:UserWarning")
class TestImputeMissing:
    """Drawing the integrated-out entries from their conditional distribution."""

    N_DRAWS = 20_000  # per chain, two chains

    def _setup(self, robust):
        values = _missing_3d()
        cd = CorrelationData(values)
        model, info = build_model(cd, robust=robust)
        point = _perturbed_point(model)
        if robust:
            point["nu_minus_one_log__"] = np.log(4.0)  # nu = 5: clearly not Normal
        mu, cov, vals = _population(model, point)
        return values, cd, info, mu, cov, vals, (_nu(point) if robust else None)

    @pytest.mark.parametrize("robust", [False, True])
    def test_conditional_mean_matches_the_model(self, robust):
        values, cd, info, mu, cov, vals, nu = self._setup(robust)
        blank = np.where(np.isnan(values), -99.0, vals)
        idata = _fake_posterior(mu, cov, blank, 3, nu)
        # The placeholders are values: only force=True replaces them.
        out = impute_missing(idata, cd, info, draw=False, force=True)
        assert out is idata
        got = idata["posterior"]["vals"]
        assert got.dims == ("chain", "draw", "point", "feature")
        expected = _expected_means(values, mu, cov)
        np.testing.assert_allclose(got.to_numpy(), np.broadcast_to(expected, got.shape), rtol=1e-8)

    @pytest.mark.parametrize("robust", [False, True])
    def test_trace_alone_is_enough(self, robust):
        # The mask stored with the trace, or failing that the NaN the model leaves in
        # ``vals``, identify the entries; the data and the ModelInfo are not needed.
        values, cd, info, mu, cov, vals, nu = self._setup(robust)
        assert np.isnan(vals[np.isnan(values)]).all()
        reference = _fake_posterior(mu, cov, vals, 50, nu)
        impute_missing(reference, cd, info, random_seed=6)
        expected = reference["posterior"]["vals"].to_numpy()
        assert np.isfinite(expected).all()
        with_mask = _with_mask(_fake_posterior(mu, cov, vals, 50, nu), np.isnan(values))
        assert impute_missing(with_mask, random_seed=6) is with_mask
        np.testing.assert_array_equal(with_mask["posterior"]["vals"].to_numpy(), expected)
        assert with_mask["posterior"]["vals"].attrs[IMPUTATION_ATTR] == "conditional_draw"
        bare = _fake_posterior(mu, cov, vals, 50, nu)
        family = "Student-t" if robust else "Normal"
        with pytest.warns(UserWarning, match=f"no constant_data.*of the {family} model"):
            impute_missing(bare, random_seed=6)
        np.testing.assert_array_equal(bare["posterior"]["vals"].to_numpy(), expected)
        # The mask of the trace is what counts, also when its dimensions are swapped,
        # when it is boolean (as a development version stored it: the family is then
        # read from the presence of nu) and when the entries were filled with
        # something else before, which only force=True replaces.
        filled = np.where(np.isnan(values), -99.0, vals)
        swapped = _fake_posterior(mu, cov, filled, 50, nu)["posterior"].to_dataset()
        constant = xr.Dataset({"integrated_out": (("feature", "point"), np.isnan(values).T)})
        tree = xr.DataTree.from_dict({"posterior": swapped, "constant_data": constant})
        with pytest.warns(UserWarning, match="has a value in every sample.*left unchanged"):
            impute_missing(tree, random_seed=6)
        np.testing.assert_array_equal(
            tree["posterior"]["vals"].to_numpy(), swapped["vals"].to_numpy()
        )
        impute_missing(tree, random_seed=6, force=True)
        np.testing.assert_array_equal(tree["posterior"]["vals"].to_numpy(), expected)

    def test_robust_trace_without_nu_is_not_taken_for_normal(self):
        values, cd, _, mu, cov, vals, nu = self._setup(robust=True)
        miss = np.isnan(values)
        post = _fake_posterior(mu, cov, vals, 2, nu)["posterior"].to_dataset()
        # A mask that records the robust family, and a posterior without any trace
        # of nu: an error, not a Normal draw.
        tree = _with_mask(xr.DataTree.from_dict({"posterior": post.drop_vars("nu")}), miss * 2)
        with pytest.raises(ValueError, match=r"the trace lacks \['nu'\]"):
            impute_missing(tree)
        with pytest.raises(TypeError, match="both data and info"):
            impute_missing(tree, cd)
        # nu_minus_one is enough: nu = 1 + nu_minus_one, whatever the mask records.
        reference = _with_mask(xr.DataTree.from_dict({"posterior": post}), miss * 2)
        impute_missing(reference, random_seed=3)
        expected = reference["posterior"]["vals"].to_numpy()
        post["nu_minus_one"] = post["nu"] - 1.0
        for code in (2, True):
            mask = (miss * 2) if code == 2 else miss
            constant = xr.Dataset({"integrated_out": (("point", "feature"), mask)})
            tree = xr.DataTree.from_dict(
                {"posterior": post.drop_vars("nu"), "constant_data": constant}
            )
            impute_missing(tree, random_seed=3)
            np.testing.assert_array_equal(tree["posterior"]["vals"].to_numpy(), expected)

    def test_covariance_is_rebuilt_from_its_factors(self):
        # var_names without "cov": the standard deviations and the correlation matrix
        # give it back, also when the labels of their axes are in different orders.
        values, _, _, mu, cov, vals, _ = self._setup(robust=False)
        miss = np.isnan(values)
        names = ["a", "b", "c"]
        coords = {"feature": names, "feature2": names}
        post = _fake_posterior(mu, cov, vals, 3)["posterior"].to_dataset().assign_coords(coords)
        sd = np.sqrt(np.diag(cov))
        post["chol_stds"] = (("chain", "draw", "feature"), np.broadcast_to(sd, (2, 3, 3)).copy())
        post["chol_corr"] = post["cov"] / np.outer(sd, sd)
        expected = _expected_means(values, mu, cov)
        tree = _with_mask(xr.DataTree.from_dict({"posterior": post.drop_vars("cov")}), miss)
        impute_missing(tree, draw=False)
        got = tree["posterior"]["vals"]
        np.testing.assert_allclose(got.to_numpy(), np.broadcast_to(expected, got.shape), rtol=1e-8)
        order = [2, 0, 1]
        moved = post.drop_vars("cov").isel(feature=order)
        tree = xr.DataTree.from_dict({"posterior": moved})
        with pytest.warns(UserWarning, match="no constant_data"):
            impute_missing(tree, draw=False)
        got = tree["posterior"]["vals"].transpose("chain", "draw", "point", "feature")
        np.testing.assert_allclose(
            got.to_numpy(), np.broadcast_to(expected[:, order], got.shape), rtol=1e-8
        )
        with pytest.raises(ValueError, match=r"the trace lacks \['cov'\]"):
            impute_missing(
                _with_mask(
                    xr.DataTree.from_dict({"posterior": post.drop_vars(["cov", "chol_corr"])}),
                    miss,
                )
            )

    @pytest.mark.parametrize("nu", [None, 8.0])
    @pytest.mark.parametrize(
        "sd",
        [[1.0, 1.0, 1e8, 1.0], [1.0, 1.0, 1e10, 1.0], [1.0, 1e8, 1e-8, 1.0], [1e-9, 1.0, 1e3, 1e9]],
    )
    def test_draws_do_not_depend_on_the_units_of_the_variables(self, nu, sd):
        # Variables on very different scales: a square root of the conditional
        # covariance taken in data units loses the small variances to rounding (the
        # drawn sd of one entry was 0.5 to 0.6 of the exact one). No model is built.
        corr = np.array(
            [[1.0, 0.5, 0.3, 0.2], [0.5, 1.0, 0.4, 0.1], [0.3, 0.4, 1.0, 0.6], [0.2, 0.1, 0.6, 1.0]]
        )
        sd = np.array(sd)
        mu = 3.0 * sd
        cov = corr * np.outer(sd, sd)
        z0 = 0.3  # the observed entry of the first row, in units of its sd
        values = np.full((2, 4), np.nan)  # three missing entries; nothing observed
        values[0, 0] = mu[0] + z0 * sd[0]
        idata = _with_mask(_fake_posterior(mu, cov, values, self.N_DRAWS, nu), np.isnan(values))
        impute_missing(idata, random_seed=1)
        draws = idata["posterior"]["vals"].to_numpy().reshape(-1, 2, 4)
        assert np.isfinite(draws).all()
        np.testing.assert_array_equal(draws[:, 0, 0], values[0, 0])
        # Exact conditional moments of the first row, from the correlation matrix.
        cond = corr[1:, 1:] - np.outer(corr[1:, 0], corr[0, 1:])
        cond_mean = mu[1:] + sd[1:] * corr[1:, 0] * z0
        if nu is None:
            widen = [1.0, 1.0]
        else:  # scale (nu + delta)/(nu + 1) with nu + 1 degrees of freedom; nu for row 2
            widen = [(nu + z0**2) / (nu + 1) * (nu + 1) / (nu - 1), nu / (nu - 2)]
        exact_sd = sd[1:] * np.sqrt(np.diag(cond) * widen[0])
        z = (draws[:, 0, 1:] - cond_mean) / exact_sd
        np.testing.assert_allclose(z.std(axis=0), 1.0, rtol=0.05)
        assert np.all(np.abs(z.mean(axis=0)) < 0.03)
        expected_corr = cond / np.sqrt(np.outer(np.diag(cond), np.diag(cond)))
        np.testing.assert_allclose(np.corrcoef(z.T), expected_corr, atol=0.04)
        z = (draws[:, 1] - mu) / (sd * np.sqrt(widen[1]))
        np.testing.assert_allclose(z.std(axis=0), 1.0, rtol=0.05)
        assert np.all(np.abs(z.mean(axis=0)) < 0.03)
        np.testing.assert_allclose(np.corrcoef(z.T), corr, atol=0.04)

    def test_mask_records_the_likelihood_family(self):
        # A robust trace that lost every trace of nu (var_names) is not filled in as
        # if the model were Normal: the mask says which model it was.
        values, _, _, mu, cov, vals, _ = self._setup(robust=True)
        miss = np.isnan(values)
        for robust, code in ((False, 1), (True, 2)):
            model, _ = build_model(CorrelationData(values), robust=robust)
            stored = model[INTEGRATED_OUT_MASK].get_value()
            assert np.issubdtype(stored.dtype, np.integer)
            np.testing.assert_array_equal(stored, miss * code)
        tree = _with_mask(_fake_posterior(mu, cov, vals, 2), miss * 2)
        with pytest.raises(ValueError, match=r"the trace lacks \['nu'\]"):
            impute_missing(tree)
        assert np.isnan(tree["posterior"]["vals"].to_numpy()[..., miss]).all()
        normal = _with_mask(_fake_posterior(mu, cov, vals, 2), miss * 1)
        impute_missing(normal, random_seed=1)
        assert np.isfinite(normal["posterior"]["vals"].to_numpy()).all()

    def test_mask_is_not_read_by_the_model(self):
        # The stored mask is a record: replacing it does not turn the NaN of ``vals``
        # into numbers, and new values (null_pvalue) are followed.
        values = _missing_3d()
        miss = np.isnan(values)
        cd = CorrelationData(values)
        model, info = build_model(cd, mutable_values=True)
        with model:
            pm.set_data({INTEGRATED_OUT_MASK: np.zeros(values.shape, dtype="int8")})
        _, _, vals = _population(model, _perturbed_point(model))
        assert np.isnan(vals[miss]).all()
        moved = np.where(miss, np.nan, values + 100.0)
        set_model_values(model, info, CorrelationData(moved))
        _, _, vals = _population(model, _perturbed_point(model))
        np.testing.assert_allclose(vals[~miss], moved[~miss], rtol=1e-10)
        assert np.isnan(vals[miss]).all()

    def test_mask_is_aligned_on_the_coordinates(self):
        # A posterior group whose points were reordered or subset on its own: the mask
        # is matched by the labels of the points, not by position.
        values, _, _, mu, cov, vals, _ = self._setup(robust=False)
        n = len(values)
        names = ["a", "b", "c"]
        coords = {"point": np.arange(n), "feature": names, "feature2": names}
        post = _fake_posterior(mu, cov, vals, 3)["posterior"].to_dataset().assign_coords(coords)
        constant = xr.Dataset(
            {"integrated_out": (("point", "feature"), np.isnan(values).astype("int8"))},
            coords=coords,
        )
        expected = _expected_means(values, mu, cov)
        order = np.array([4, 2, 0, 3, 9, 1])
        tree = xr.DataTree.from_dict(
            {"posterior": post.isel(point=order), "constant_data": constant}
        )
        impute_missing(tree, draw=False)
        got = tree["posterior"]["vals"]
        np.testing.assert_array_equal(got["point"].to_numpy(), order)
        np.testing.assert_allclose(
            got.to_numpy(), np.broadcast_to(expected[order], got.shape), rtol=1e-8
        )
        # Labels that cannot be matched are refused, not paired by position.
        for bad in (
            post.assign_coords(point=np.arange(n) + 100),
            post.assign_coords(feature=["a", "b", "x"]),
            post.isel(point=[0, 0, 1]),
        ):
            tree = xr.DataTree.from_dict({"posterior": bad, "constant_data": constant})
            with pytest.raises(ValueError, match="cannot be matched one to one"):
                impute_missing(tree)
        # The message names the types when strings meet integers (a trace whose
        # labels were converted on the way).
        tree = xr.DataTree.from_dict(
            {
                "posterior": post.assign_coords(point=[str(i) for i in range(n)]),
                "constant_data": constant,
            }
        )
        with pytest.raises(ValueError, match="'vals' are strings, those of the mask are integers"):
            impute_missing(tree)
        # A mask with other dimensions is refused as well.
        odd = constant.rename({"point": "row"})
        tree = xr.DataTree.from_dict({"posterior": post, "constant_data": odd})
        with pytest.raises(ValueError, match=r"needs \['point', 'feature'\]"):
            impute_missing(tree)

    @pytest.mark.parametrize("with_mask", [True, False])
    def test_reordered_variables_keep_their_covariances(self, with_mask):
        # Reordering "feature" in the posterior group leaves the second axis of cov
        # ("feature2") as it was. Pairing the two by position would use the wrong
        # covariances and give wrong numbers without any error.
        values, _, _, mu, cov, vals, _ = self._setup(robust=False)
        names = ["a", "b", "c"]
        coords = {"point": np.arange(len(values)), "feature": names, "feature2": names}
        post = _fake_posterior(mu, cov, vals, 3)["posterior"].to_dataset().assign_coords(coords)
        constant = xr.Dataset(
            {"integrated_out": (("point", "feature"), np.isnan(values).astype("int8"))},
            coords={"point": coords["point"], "feature": names},
        )
        expected = _expected_means(values, mu, cov)
        order = [2, 0, 1]
        moved = post.isel(feature=order)
        assert list(moved["feature2"].to_numpy()) == names  # not reordered with it
        groups = {"posterior": moved}
        if with_mask:
            groups["constant_data"] = constant
        tree = xr.DataTree.from_dict(groups)
        if with_mask:
            impute_missing(tree, draw=False)
        else:
            with pytest.warns(UserWarning, match="no constant_data"):
                impute_missing(tree, draw=False)
        got = tree["posterior"]["vals"]
        assert list(got["feature"].to_numpy()) == ["c", "a", "b"]
        np.testing.assert_allclose(
            got.to_numpy(), np.broadcast_to(expected[:, order], got.shape), rtol=1e-8
        )
        # The wrong pairing is what an alignment by position gives: it differs.
        blind = moved.drop_vars(["feature", "feature2"])
        wrong = xr.DataTree.from_dict({"posterior": blind})
        with pytest.warns(UserWarning, match="no constant_data"):
            impute_missing(wrong, draw=False)
        assert not np.allclose(wrong["posterior"]["vals"].to_numpy(), got.to_numpy())
        # A subset of the variables cannot be filled in: the conditional distribution
        # needs every observed variable of the row. The message says so.
        subset = post.isel(feature=[0, 1])
        groups = {"posterior": subset}
        if with_mask:
            groups["constant_data"] = constant
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # the fallback announces itself
            with pytest.raises(ValueError, match="subset") as err:
                impute_missing(xr.DataTree.from_dict(groups), draw=False)
        assert "fill the whole trace first" in str(err.value)
        assert "reshape" not in str(err.value)
        # Also when both axes of cov were subset together, if the mask or the data say
        # how many variables there are.
        both = post.isel(feature=[0, 1], feature2=[0, 1])
        if with_mask:
            groups = {"posterior": both, "constant_data": constant}
            with pytest.raises(ValueError, match="2 of the 3 variables"):
                impute_missing(xr.DataTree.from_dict(groups), draw=False)
        else:
            # The data name the variables as the posterior does, and are matched to it
            # by these labels.
            cd = CorrelationData(values, names=names)
            _, info = build_model(cd)
            with pytest.raises(ValueError, match="2 of the 3 variables of the data"):
                impute_missing(xr.DataTree.from_dict({"posterior": both}), cd, info, draw=False)
            # Data that name the variables otherwise cannot be matched to it at all.
            _, other, other_info, *_ = self._setup(robust=False)
            with pytest.raises(ValueError, match="cannot be matched one to one"):
                impute_missing(
                    xr.DataTree.from_dict({"posterior": both}), other, other_info, draw=False
                )
            # Without either, such a posterior cannot be told from a complete fit of
            # two variables. It is filled in as one, as the warning and the
            # documentation say, which is not what the full model gives.
            tree = xr.DataTree.from_dict({"posterior": both})
            with pytest.warns(UserWarning, match="taken to hold every variable of the model"):
                impute_missing(tree, draw=False)
            lone = tree["posterior"]["vals"].to_numpy()
            assert np.isfinite(lone).all()
            assert not np.allclose(lone, np.broadcast_to(expected[:, :2], lone.shape))
        # Labels along one of the two axes only: they are paired by position, which
        # cannot be checked, and a warning says so.
        for gone in ("feature", "feature2"):
            if with_mask and gone == "feature":
                continue  # the mask could not be matched to 'vals' by label either
            groups = {"posterior": moved.drop_vars(gone)}
            if with_mask:
                groups["constant_data"] = constant
            with pytest.warns(UserWarning, match="paired by position") as record:
                impute_missing(xr.DataTree.from_dict(groups), draw=False)
            assert any("only one of 'feature' and 'feature2'" in str(w.message) for w in record)

    def test_invalid_mask_values_are_refused(self):
        values, _, _, mu, cov, vals, _ = self._setup(robust=False)
        miss = np.isnan(values)
        for bad in (miss * 3, miss * -1, miss * 0.5):
            tree = _fake_posterior(mu, cov, vals, 2)
            constant = xr.Dataset({"integrated_out": (("point", "feature"), bad)})
            tree = xr.DataTree.from_dict(
                {"posterior": tree["posterior"].to_dataset(), "constant_data": constant}
            )
            with pytest.raises(ValueError, match=r"must hold 0 .*, 1 .* or 2"):
                impute_missing(tree)
            assert np.isnan(tree["posterior"]["vals"].to_numpy()[..., miss]).all()
        # Whole numbers stored as floats (a file format may do that) are read.
        constant = xr.Dataset({"integrated_out": (("point", "feature"), miss * 1.0)})
        tree = xr.DataTree.from_dict(
            {
                "posterior": _fake_posterior(mu, cov, vals, 2)["posterior"].to_dataset(),
                "constant_data": constant,
            }
        )
        impute_missing(tree, random_seed=1)
        assert np.isfinite(tree["posterior"]["vals"].to_numpy()).all()

    def test_mask_that_does_not_cover_the_empty_entries_is_detected(self):
        # pymc.set_data can replace the stored mask (the graph does not read it). A
        # mask of zeros on a trace whose "vals" has empty entries is not believed.
        values, cd, info, mu, cov, vals, _ = self._setup(robust=False)
        miss = np.isnan(values)
        partial = miss.copy()
        partial[np.argwhere(miss)[0][0]] = False
        for stored in (np.zeros_like(miss), partial):
            tree = _with_mask(_fake_posterior(mu, cov, vals, 2), stored)
            with pytest.raises(ValueError, match="is not that of the model the trace comes from"):
                impute_missing(tree)
            assert np.isnan(tree["posterior"]["vals"].to_numpy()[..., miss]).all()
            # The data and the description of the model settle it.
            impute_missing(tree, cd, info, random_seed=1)
            assert np.isfinite(tree["posterior"]["vals"].to_numpy()).all()

    def _labelled(self, cd, mu, cov, vals, mask):
        """A trace labelled like one from a fit: points 0, 1, ... and the data's names."""
        tree = _with_mask(_fake_posterior(mu, cov, vals, 4), mask)
        names = list(cd.names)
        post = (
            tree["posterior"]
            .to_dataset()
            .assign_coords(point=np.arange(vals.shape[0]), feature=names, feature2=names)
        )
        constant = (
            tree["constant_data"]
            .to_dataset()
            .assign_coords(point=np.arange(vals.shape[0]), feature=names)
        )
        return post, constant

    @staticmethod
    def _check_filled(tree, values, names):
        """No observed value replaced, no integrated-out entry left empty."""
        got = (
            tree["posterior"]["vals"]
            .transpose("chain", "draw", "point", "feature")
            .sel(point=np.arange(values.shape[0]), feature=names)
            .to_numpy()
        )
        observed = ~np.isnan(values)
        expected = np.broadcast_to(values[observed], got[..., observed].shape)
        np.testing.assert_array_equal(got[..., observed], expected)
        assert np.isfinite(got).all()

    @pytest.mark.parametrize("force", [False, True])
    def test_data_are_matched_to_a_reordered_posterior(self, force):
        # The data and info say which entries were integrated out in the order of the
        # model; a posterior whose points or variables were reordered on its own is
        # matched by its labels, as the stored mask is, and filled at the right entries.
        values, cd, info, mu, cov, vals, _ = self._setup(robust=False)
        miss = np.isnan(values)
        names = list(cd.names)
        n = values.shape[0]
        order = np.r_[1:n, 0]
        for select in ({"point": order}, {"feature": [2, 0, 1]}):
            post, constant = self._labelled(cd, mu, cov, vals, miss)
            post = post.isel(select)
            tree = xr.DataTree.from_dict({"posterior": post, "constant_data": constant})
            if force:
                impute_missing(tree, cd, info, random_seed=1)
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                impute_missing(tree, cd, info, random_seed=2, force=force)
            self._check_filled(tree, values, names)
            # Without the stored mask the data alone are matched the same way.
            tree = xr.DataTree.from_dict({"posterior": post.copy(deep=True)})
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                impute_missing(tree, cd, info, random_seed=2)
            self._check_filled(tree, values, names)

    @pytest.mark.parametrize("force", [False, True])
    def test_data_that_disagree_with_the_mask_are_refused(self, force):
        # Data of the same shape with another pattern of missing entries are not
        # those of the fit: following them would replace an observed value and leave
        # an integrated-out entry empty, following the mask would ignore them.
        values, cd, _, mu, cov, vals, _ = self._setup(robust=False)
        miss = np.isnan(values)
        other = values.copy()
        gone = tuple(np.argwhere(miss)[0])
        other[gone] = 0.5
        new = tuple(np.argwhere(~miss)[0])
        other[new] = np.nan
        wrong = CorrelationData(other)
        _, wrong_info = build_model(wrong)
        post, constant = self._labelled(cd, mu, cov, vals, miss)
        tree = xr.DataTree.from_dict({"posterior": post, "constant_data": constant})
        if force:
            impute_missing(tree, random_seed=1)
        before = tree["posterior"]["vals"].to_numpy().copy()
        with pytest.raises(ValueError, match="disagree on 2 entries"):
            impute_missing(tree, wrong, wrong_info, random_seed=2, force=force)
        np.testing.assert_array_equal(tree["posterior"]["vals"].to_numpy(), before)
        # Without the stored mask, data that leave an empty entry unmarked are refused
        # too, and (without force) data that mark an entry holding a value.
        bare = xr.DataTree.from_dict({"posterior": post.copy(deep=True)})
        with pytest.raises(ValueError, match="1 entries of 'vals' that are NaN in every sample"):
            impute_missing(bare, wrong, wrong_info, random_seed=2)
        superset = values.copy()
        superset[new] = np.nan
        more = CorrelationData(superset)
        _, more_info = build_model(more)
        with pytest.raises(ValueError, match=r"1 of the entries they mark.*hold a value in every"):
            impute_missing(bare, more, more_info, random_seed=2)
        got = bare["posterior"]["vals"].to_numpy()
        np.testing.assert_array_equal(
            got[..., ~miss], np.broadcast_to(values[~miss], got[..., ~miss].shape)
        )

    def test_info_must_agree_with_the_trace(self):
        values, cd, info, mu, cov, vals, nu = self._setup(robust=True)
        miss = np.isnan(values)
        _, normal_info = build_model(cd, robust=False)
        # The mask records a robust model; info describes a Normal one.
        tree = _with_mask(_fake_posterior(mu, cov, vals, 2, nu), miss * 2)
        with pytest.raises(ValueError, match=r"info describes a Normal model.*records a robust"):
            impute_missing(tree, cd, normal_info)
        # No mask: nu in the posterior implies a robust model.
        tree = _fake_posterior(mu, cov, vals, 2, nu)
        with pytest.raises(ValueError, match=r"info describes a Normal model.*has 'nu'"):
            impute_missing(tree, cd, normal_info)
        # The mask records a Normal model; info describes a robust one.
        tree = _with_mask(_fake_posterior(mu, cov, vals, 2, nu), miss * 1)
        with pytest.raises(ValueError, match=r"info describes a robust.*records a Normal"):
            impute_missing(tree, cd, info)
        assert np.isnan(tree["posterior"]["vals"].to_numpy()[..., miss]).all()
        # The same mask without info contradicts the posterior, which has nu: it is
        # not filled in as Student-t on the word of nu, nor as Normal on that of the mask.
        with pytest.raises(ValueError, match=r"records a Normal model.*posterior has 'nu'"):
            impute_missing(tree, random_seed=1)
        assert np.isnan(tree["posterior"]["vals"].to_numpy()[..., miss]).all()
        # A boolean mask records no family and takes it from nu.
        legacy = xr.DataTree.from_dict(
            {
                "posterior": _fake_posterior(mu, cov, vals, 2, nu)["posterior"].to_dataset(),
                "constant_data": xr.Dataset({"integrated_out": (("point", "feature"), miss)}),
            }
        )
        impute_missing(legacy, random_seed=1)
        assert np.isfinite(legacy["posterior"]["vals"].to_numpy()).all()
        # Agreement: filled in.
        tree = _with_mask(_fake_posterior(mu, cov, vals, 2, nu), miss * 2)
        impute_missing(tree, cd, info, random_seed=1)
        assert np.isfinite(tree["posterior"]["vals"].to_numpy()).all()

    def test_non_finite_result_is_not_stored(self):
        values, _, _, mu, cov, vals, _ = self._setup(robust=False)
        miss = np.isnan(values)
        post = _fake_posterior(mu, cov, vals, 3)["posterior"].to_dataset()
        broken = post["mu"].to_numpy().copy()
        broken[1, 2] = np.nan  # one posterior sample without a mean
        post["mu"] = post["mu"].copy(data=broken)
        tree = _with_mask(xr.DataTree.from_dict({"posterior": post}), miss)
        for draw in (True, False):
            with pytest.raises(ValueError, match="1 of the 6 posterior samples give non-finite"):
                impute_missing(tree, draw=draw, random_seed=1)
            got = tree["posterior"]["vals"]
            assert IMPUTATION_ATTR not in got.attrs
            assert np.isnan(got.to_numpy()[..., miss]).all()

    def test_trace_without_mask_is_filled_only_when_it_is_recognisable(self):
        _, _, _, mu, cov, vals, _ = self._setup(robust=False)
        bare = _fake_posterior(mu, cov, vals, 4)
        with pytest.warns(UserWarning, match="8 entries of 'vals' that are NaN in every"):
            impute_missing(bare, random_seed=1)
        assert np.isfinite(bare["posterior"]["vals"].to_numpy()).all()
        # NaN in a row whose other entries vary between samples are something else (a
        # latent value on which the sampler failed): nothing is filled in.
        post = _fake_posterior(mu, cov, vals, 4)["posterior"].to_dataset()
        varying = post["vals"].to_numpy().copy()
        varying[..., 3, 0] += np.arange(4)
        post["vals"] = post["vals"].copy(data=varying)
        tree = xr.DataTree.from_dict({"posterior": post})
        with pytest.raises(ValueError, match="vary between samples"):
            impute_missing(tree)
        assert np.isnan(tree["posterior"]["vals"].to_numpy()[..., 3, 2]).all()
        # Differences of rounding (a trace that went through a format or a
        # transformation that does not keep the last bit) are not a variation; a
        # relative difference of 1e-9 is.
        for size, accepted in ((3e-15, True), (1e-9, False)):
            post = _fake_posterior(mu, cov, vals, 4)["posterior"].to_dataset()
            jittered = post["vals"].to_numpy().copy()
            jittered[..., 3, 0] *= 1.0 + size * np.arange(4)
            assert not np.array_equal(jittered[0, 0, 3, 0], jittered[0, 3, 3, 0])
            post["vals"] = post["vals"].copy(data=jittered)
            tree = xr.DataTree.from_dict({"posterior": post})
            if accepted:
                with pytest.warns(UserWarning, match="NaN in every"):
                    impute_missing(tree, random_seed=1)
                assert np.isfinite(tree["posterior"]["vals"].to_numpy()).all()
            else:
                with pytest.raises(ValueError, match="vary between samples"):
                    impute_missing(tree)

    def test_filled_trace_is_left_alone_without_force(self):
        from pybaycor.model import _needs_imputation

        values, cd, info, mu, cov, vals, _ = self._setup(robust=False)
        miss = np.isnan(values)
        idata = _with_mask(_fake_posterior(mu, cov, vals, 3), miss)
        impute_missing(idata, random_seed=1)
        first = idata["posterior"]["vals"].to_numpy().copy()
        for kwargs in ({"random_seed": 2}, {"draw": False}):
            with pytest.warns(UserWarning, match="already holds draws.*force=True"):
                assert impute_missing(idata, **kwargs) is idata
            np.testing.assert_array_equal(idata["posterior"]["vals"].to_numpy(), first)
            assert idata["posterior"]["vals"].attrs[IMPUTATION_ATTR] == "conditional_draw"
        impute_missing(idata, random_seed=2, force=True)
        second = idata["posterior"]["vals"].to_numpy().copy()
        assert not np.array_equal(second, first)
        np.testing.assert_array_equal(second[..., ~miss], first[..., ~miss])
        impute_missing(idata, draw=False, force=True)
        assert idata["posterior"]["vals"].attrs[IMPUTATION_ATTR] == "conditional_mean"
        with pytest.warns(UserWarning, match="already holds the means of"):
            impute_missing(idata, random_seed=3)
        assert idata["posterior"]["vals"].attrs[IMPUTATION_ATTR] == "conditional_mean"
        # A filled and an unfilled trace put together: the result carries the mark of
        # the first but is not filled, and every integrated-out entry is drawn.
        filled = _fake_posterior(mu, cov, vals, 3)
        impute_missing(filled, cd, info, random_seed=1)
        unfilled = _fake_posterior(mu, cov, vals, 3)
        both = xr.concat(
            [filled["posterior"].to_dataset(), unfilled["posterior"].to_dataset()], dim="chain"
        )
        both["vals"].attrs[IMPUTATION_ATTR] = "conditional_draw"
        assert _needs_imputation(both, cd, info)
        tree = _with_mask(xr.DataTree.from_dict({"posterior": both}), miss)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            impute_missing(tree, random_seed=5)
        got = tree["posterior"]["vals"]
        assert np.isfinite(got.to_numpy()).all()
        assert not _needs_imputation(tree["posterior"], cd, info)
        # The draws the filled half held are kept; only the empty samples are drawn.
        np.testing.assert_array_equal(
            got.isel(chain=slice(0, 2)).to_numpy(), filled["posterior"]["vals"].to_numpy()
        )
        # The same without the constant data: the entries are recognised although
        # they are NaN in half of the samples only, and the warning says how many.
        bare = xr.DataTree.from_dict({"posterior": both.copy(deep=True)})
        assert np.isnan(bare["posterior"]["vals"].to_numpy()).any()
        with pytest.warns(
            UserWarning,
            match=rf"no constant_data.*\({int(miss.sum())} of them in some samples only, "
            r"which are filled in those samples only\)",
        ):
            impute_missing(bare, random_seed=5)
        got = bare["posterior"]["vals"]
        assert np.isfinite(got.to_numpy()).all()
        assert got.attrs[IMPUTATION_ATTR] == "conditional_draw"
        np.testing.assert_array_equal(got.to_numpy(), tree["posterior"]["vals"].to_numpy())
        # The marks of a trace that was not filled do not stand in the way either.
        for mark in ("not_imputed", "failed"):
            post = _fake_posterior(mu, cov, vals, 3)["posterior"].to_dataset()
            post["vals"].attrs[IMPUTATION_ATTR] = mark
            tree = _with_mask(xr.DataTree.from_dict({"posterior": post}), miss)
            assert _needs_imputation(tree["posterior"], cd, info)
            impute_missing(tree, random_seed=5)
            assert tree["posterior"]["vals"].attrs[IMPUTATION_ATTR] == "conditional_draw"

    def test_trace_of_sampled_missing_values_is_left_alone(self):
        # A trace of pybaycor 0.3, or of marginalise_missing=False: the missing values
        # were sampled, there is no mask and no NaN, and nothing is overwritten.
        values, _, _, mu, cov, vals, _ = self._setup(robust=False)
        sampled = np.where(np.isnan(values), 7.5, vals)
        idata = _fake_posterior(mu, cov, sampled, 4)
        assert impute_missing(idata, random_seed=1) is idata
        got = idata["posterior"]["vals"]
        np.testing.assert_array_equal(got.to_numpy(), np.broadcast_to(sampled, got.shape))
        assert IMPUTATION_ATTR not in got.attrs
        # Also when it is passed with the data and the description of a model that
        # integrates those entries out: the trace has a value for each of them, so it
        # counts as filled and only force=True replaces the sampled values.
        _, cd, info, *_ = self._setup(robust=False)
        with pytest.warns(UserWarning, match="has a value in every sample.*force=True"):
            assert impute_missing(idata, cd, info, random_seed=1) is idata
        got = idata["posterior"]["vals"]
        np.testing.assert_array_equal(got.to_numpy(), np.broadcast_to(sampled, got.shape))
        assert IMPUTATION_ATTR not in got.attrs
        impute_missing(idata, cd, info, random_seed=1, force=True)
        got = idata["posterior"]["vals"]
        assert got.attrs[IMPUTATION_ATTR] == "conditional_draw"
        assert not np.any(got.to_numpy()[..., np.isnan(values)] == 7.5)
        with pytest.raises(ValueError, match="has shape"):
            impute_missing(_with_mask(idata, np.isnan(values)[:-1]))

    @pytest.mark.parametrize("robust", [False, True])
    def test_draws_follow_the_conditional_distribution(self, robust):
        values, cd, info, mu, cov, vals, nu = self._setup(robust)
        idata = _fake_posterior(mu, cov, vals, self.N_DRAWS, nu)
        impute_missing(idata, cd, info, random_seed=8)
        draws = idata["posterior"]["vals"].to_numpy().reshape(-1, *values.shape)
        n = draws.shape[0]
        present = ~np.isnan(values)
        expected = np.broadcast_to(values[present], (n, present.sum()))
        np.testing.assert_allclose(draws[:, present], expected)
        for i, row in enumerate(values):
            mis = np.isnan(row)
            if not mis.any():
                continue
            mean, cond_cov, delta = _conditional(row, mu, cov)
            n_obs = int((~mis).sum())
            if nu is not None:
                # Student-t with nu + |O| degrees of freedom and a scale matrix that
                # grows with the Mahalanobis distance of the observed entries.
                dof = nu + n_obs
                cond_cov = cond_cov * (nu + delta) / dof * dof / (dof - 2.0)
            sd = np.sqrt(np.diag(cond_cov))
            sample = draws[:, i, mis]
            # Five standard errors for the mean. The variance of a Student-t sample
            # variance is larger than the Normal one, hence the wider tolerance.
            np.testing.assert_allclose(sample.mean(axis=0), mean, atol=5 * sd.max() / np.sqrt(n))
            np.testing.assert_allclose(sample.std(axis=0), sd, rtol=0.03 if nu is None else 0.1)
            if mis.sum() > 1:
                corr = np.corrcoef(sample.T)[0, 1]
                expected_corr = cond_cov[0, 1] / (sd[0] * sd[1])
                assert corr == pytest.approx(expected_corr, abs=0.03)

    def test_student_t_draws_have_the_right_tails(self):
        values, cd, info, mu, cov, vals, nu = self._setup(robust=True)
        idata = _fake_posterior(mu, cov, vals, self.N_DRAWS, nu)
        impute_missing(idata, cd, info, random_seed=9)
        draws = idata["posterior"]["vals"].to_numpy().reshape(-1, *values.shape)
        # Row 4 has nothing observed: its draws follow the population Student-t.
        sample = (draws[:, 4, 0] - mu[0]) / np.sqrt(cov[0, 0])
        assert sps.kstest(sample, sps.t(df=nu).cdf).pvalue > 1e-3
        assert sps.kstest(sample, sps.norm.cdf).pvalue < 1e-6
        # Row 3 observes two entries: Student-t with nu + 2 degrees of freedom.
        mean, cond_cov, delta = _conditional(values[3], mu, cov)
        scale = np.sqrt(cond_cov[0, 0] * (nu + delta) / (nu + 2.0))
        sample = (draws[:, 3, 2] - mean[0]) / scale
        assert sps.kstest(sample, sps.t(df=nu + 2.0).cdf).pvalue > 1e-3

    def test_no_op_when_nothing_was_integrated_out(self):
        values = _missing_3d()
        cd = CorrelationData(values)
        _, info = build_model(cd, marginalise_missing=False)
        vals = np.nan_to_num(values)
        idata = _fake_posterior(np.zeros(3), np.eye(3), vals, 2)
        impute_missing(idata, cd, info, random_seed=1)
        got = idata["posterior"]["vals"].to_numpy()
        np.testing.assert_array_equal(got, np.broadcast_to(vals, got.shape))

    def test_reproducible(self):
        _, cd, info, mu, cov, vals, _ = self._setup(robust=False)
        results = []
        for seed in (3, 3, 4):
            idata = _fake_posterior(mu, cov, vals, 5)
            impute_missing(idata, cd, info, random_seed=seed)
            results.append(idata["posterior"]["vals"].to_numpy())
        np.testing.assert_array_equal(results[0], results[1])
        assert not np.array_equal(results[0], results[2])

    def test_near_singular_conditional_covariance(self):
        # A posterior draw in which a missing variable is (numerically) a linear
        # function of the observed ones: the conditional covariance is zero up to
        # rounding, a Cholesky factorisation of it fails, and the draw is the mean.
        values = _missing_3d()
        cd = CorrelationData(values)
        _, info = build_model(cd)
        sd = np.array([1.0, 2.0, 0.5])
        cov = np.outer(sd, sd) * (1.0 - 1e-17)  # every correlation is 1 in floating point
        cov[np.diag_indices(3)] = sd**2
        mu = np.array([1.0, 2.0, 3.0])
        mis = [0, 2]  # row 2 observes the second variable only
        cond_cov = cov[np.ix_(mis, mis)] - np.outer(cov[mis, 1], cov[1, mis]) / cov[1, 1]
        with pytest.raises(np.linalg.LinAlgError):
            np.linalg.cholesky(cond_cov)
        idata = _fake_posterior(mu, cov, np.nan_to_num(values), 4)
        impute_missing(idata, cd, info, random_seed=2, force=True)
        got = idata["posterior"]["vals"].to_numpy()
        assert np.isfinite(got).all()
        # The other two variables of row 2 follow the observed one exactly.
        expected = mu[mis] + sd[mis] / sd[1] * (values[2, 1] - mu[1])
        np.testing.assert_allclose(got[:, :, 2][..., mis], np.broadcast_to(expected, (2, 4, 2)))
        # Only some of the draws are degenerate: the others are drawn as usual.
        stack = np.broadcast_to(cov, (2, 4, 3, 3)).copy()
        stack[0, :2] = np.diag(sd**2)
        post = idata["posterior"].to_dataset()
        post["cov"] = (("chain", "draw", "feature", "feature2"), stack)
        post["vals"] = post["vals"].copy(data=np.broadcast_to(np.nan_to_num(values), (2, 4, 14, 3)))
        mixed = xr.DataTree.from_dict({"posterior": post})
        impute_missing(mixed, cd, info, random_seed=2, force=True)
        got = mixed["posterior"]["vals"].to_numpy()
        assert np.isfinite(got).all()
        assert got[0, 0, 2, 0] != got[0, 1, 2, 0]
        np.testing.assert_allclose(got[1][:, 2][:, mis], np.broadcast_to(expected, (4, 2)))

    def test_missing_posterior_variables_are_reported(self):
        values, cd, info, mu, cov, vals, nu = self._setup(robust=True)
        post = _fake_posterior(mu, cov, vals, 2, nu)["posterior"].to_dataset()
        idata = xr.DataTree.from_dict({"posterior": post.drop_vars(["cov", "nu"])})
        with pytest.raises(ValueError, match=r"the trace lacks \['cov', 'nu'\]"):
            impute_missing(idata, cd, info)
        # Without "vals" there is nothing to fill.
        idata = xr.DataTree.from_dict({"posterior": post.drop_vars("vals")})
        assert impute_missing(idata, cd, info) is idata
        with pytest.raises(ValueError, match="built from data of shape"):
            impute_missing(
                _fake_posterior(mu, cov, vals, 2, nu), CorrelationData(values[:-2]), info
            )

    @pytest.mark.parametrize("robust", [False, True])
    def test_parameters_and_values_of_a_draw_stay_paired(self, robust):
        # Every posterior draw has its own parameters, on scales that differ by orders
        # of magnitude, and the dimensions of the trace are in an unusual order (and not
        # the same order for every variable). Each draw of the missing values must
        # follow the conditional distribution of the parameters of the same draw.
        values = _missing_3d()
        cd = CorrelationData(values)
        _, info = build_model(cd, robust=robust)
        rng = np.random.default_rng(21)
        n_chain, n_draw = 3, 7
        size = 10.0 ** rng.uniform(-3, 3, size=(n_chain, n_draw))
        mu = rng.normal(size=(n_chain, n_draw, 3)) * 5.0
        a = rng.normal(size=(n_chain, n_draw, 3, 3))
        cov = (a @ np.swapaxes(a, -1, -2) + np.eye(3)) * size[..., None, None] ** 2
        nu = rng.uniform(3.0, 30.0, size=(n_chain, n_draw))
        filler = np.where(np.isnan(values), -99.0, values)
        post = xr.Dataset(
            {
                "mu": (("draw", "feature", "chain"), mu.transpose(1, 2, 0)),
                "cov": (("feature2", "chain", "feature", "draw"), cov.transpose(3, 0, 2, 1)),
                "vals": (
                    ("feature", "draw", "point", "chain"),
                    np.broadcast_to(filler.T[:, None, :, None], (3, n_draw, 14, n_chain)).copy(),
                ),
            }
        )
        if robust:
            post["nu"] = (("chain", "draw"), nu)

        def impute(draw, seed=0):
            idata = xr.DataTree.from_dict({"posterior": post.copy(deep=True)})
            impute_missing(idata, cd, info, random_seed=seed, draw=draw, force=True)
            out = idata["posterior"]["vals"]
            assert out.dims == ("feature", "draw", "point", "chain")  # as in the trace
            return out.transpose("chain", "draw", "point", "feature").to_numpy()

        means = impute(draw=False)
        draws = np.stack([impute(draw=True, seed=seed) for seed in range(40)])
        present = ~np.isnan(values)
        zscores = []
        for c in range(n_chain):
            for k in range(n_draw):
                np.testing.assert_allclose(means[c, k][present], values[present])
                np.testing.assert_allclose(draws[:, c, k][:, present] - values[present], 0.0)
                for i, row in enumerate(values):
                    mis = np.isnan(row)
                    if not mis.any():
                        continue
                    # An independent computation, one row and one draw at a time.
                    mean, cond_cov, delta = _conditional(row, mu[c, k], cov[c, k])
                    np.testing.assert_allclose(means[c, k, i, mis], mean, rtol=1e-8)
                    scale = np.sqrt(np.diag(cond_cov))
                    if robust:
                        n_obs = int((~mis).sum())
                        scale = scale * np.sqrt((nu[c, k] + delta) / (nu[c, k] + n_obs))
                    zscores.append((draws[:, c, k, i, mis] - mean) / scale)
        z = np.concatenate([zs.ravel() for zs in zscores])
        # Standardised with the parameters of their own draw, the values are standard
        # Normal (or Student-t with at least 3 degrees of freedom) variates. Pairing
        # them with the parameters of another draw would be off by orders of magnitude.
        assert z.size == 40 * n_chain * n_draw * 8
        assert np.abs(z).max() < 200.0
        assert np.median(np.abs(z)) == pytest.approx(0.69, abs=0.06)
        assert abs(z.mean()) < 0.1

    def test_result_is_marked_and_the_mark_survives(self, tmp_path):
        from pybaycor.model import _needs_imputation

        _, cd, info, mu, cov, vals, _ = self._setup(robust=False)
        idata = _fake_posterior(mu, cov, vals, 3)
        assert IMPUTATION_ATTR not in idata["posterior"]["vals"].attrs
        assert _needs_imputation(idata["posterior"], cd, info)  # still NaN
        impute_missing(idata, cd, info, draw=False)
        assert idata["posterior"]["vals"].attrs[IMPUTATION_ATTR] == "conditional_mean"
        # Means stored on purpose (draw=False) are respected: nothing is redrawn.
        assert not _needs_imputation(idata["posterior"], cd, info)
        impute_missing(idata, cd, info, random_seed=1, force=True)
        vals_da = idata["posterior"]["vals"]
        assert vals_da.attrs[IMPUTATION_ATTR] == "conditional_draw"
        assert not _needs_imputation(idata["posterior"], cd, info)
        # Indexing, stacking and transposing keep the mark; so does a file.
        stacked = vals_da.stack(sample=("chain", "draw")).isel(sample=slice(0, 2))
        assert stacked.transpose().attrs[IMPUTATION_ATTR] == "conditional_draw"
        path = tmp_path / "posterior.nc"
        idata["posterior"].to_dataset().to_netcdf(path, engine="scipy")
        with xr.open_dataset(path, engine="scipy") as back:
            assert back["vals"].attrs[IMPUTATION_ATTR] == "conditional_draw"
            assert not _needs_imputation(back, cd, info)
        # A point estimate gets conditional means as well.
        single = _fake_posterior(mu, cov, vals, 1).isel(chain=[0])
        assert _needs_imputation(single["posterior"], cd, info)  # still NaN
        impute_missing(single, cd, info, draw=False)
        assert not _needs_imputation(single["posterior"], cd, info)
        # Nothing integrated out: nothing to draw.
        _, latent_info = build_model(cd, marginalise_missing=False)
        sampled = _fake_posterior(mu, cov, np.nan_to_num(vals), 3)["posterior"]
        assert not _needs_imputation(sampled, cd, latent_info)
        # Values that were sampled (a trace of pybaycor 0.3) are not second-guessed.
        assert not _needs_imputation(sampled, cd, info)

    def test_reading_an_unfilled_trace_draws_the_values_and_warns(self):
        from pybaycor.model import _reported_vals

        values, cd, info, mu, cov, vals, _ = self._setup(robust=False)
        idata = _fake_posterior(mu, cov, vals, 2000)
        before = idata["posterior"]["vals"].to_numpy().copy()
        with pytest.warns(UserWarning, match="has no posterior draws of the 8 missing values"):
            drawn = _reported_vals(idata["posterior"], cd, info)
        np.testing.assert_array_equal(idata["posterior"]["vals"].to_numpy(), before)  # untouched
        assert drawn.attrs[IMPUTATION_ATTR] == "conditional_draw"
        miss = np.isnan(values)
        assert np.isfinite(drawn.to_numpy()).all()
        sd = drawn.std(("chain", "draw")).to_numpy()
        assert np.all(sd[miss] > 0) and np.all(sd[~miss] < 1e-12)
        _, cond_cov, _ = _conditional(values[3], mu, cov)
        assert sd[3, 2] == pytest.approx(np.sqrt(cond_cov[0, 0]), rel=0.05)
        with pytest.warns(UserWarning, match="no posterior draws"):
            again = _reported_vals(idata["posterior"], cd, info)
        np.testing.assert_array_equal(drawn.to_numpy(), again.to_numpy())  # seeded
        # If they cannot be drawn, the trace is returned as it is, with a different
        # warning.
        without = idata["posterior"].to_dataset().drop_vars("cov")
        with pytest.warns(UserWarning, match="could not be drawn here"):
            kept = _reported_vals(without, cd, info)
        np.testing.assert_array_equal(kept.to_numpy(), before)
        # Draws are passed through silently, and so are values that were sampled and
        # conditional means that were stored on purpose (draw=False).
        idata = _fake_posterior(mu, cov, vals, 3)
        impute_missing(idata, cd, info, random_seed=1)
        sampled = _fake_posterior(mu, cov, np.where(miss, 7.5, vals), 3)
        means = _fake_posterior(mu, cov, vals, 3)
        impute_missing(means, cd, info, draw=False)
        assert means["posterior"]["vals"].attrs[IMPUTATION_ATTR] == "conditional_mean"
        for tree in (idata, sampled, means):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                out = _reported_vals(tree["posterior"], cd, info)
            np.testing.assert_array_equal(out.to_numpy(), tree["posterior"]["vals"].to_numpy())

    def test_draws_on_the_fly_are_fixed_for_a_trace_and_differ_between_traces(self):
        from pybaycor.model import _report_seed, _reported_vals

        values, cd, info, mu, cov, vals, _ = self._setup(robust=False)
        miss = np.isnan(values)
        first = _fake_posterior(mu, cov, vals, 50)
        # Another trace of the same model: the same parameters but for one draw.
        other_mu = np.broadcast_to(mu, (2, 50, 3)).copy()
        other_mu[0, 0, 0] += 1e-3
        post = first["posterior"].to_dataset()
        post["mu"] = post["mu"].copy(data=other_mu)
        second = xr.DataTree.from_dict({"posterior": post})
        assert _report_seed(first["posterior"]) == _report_seed(first["posterior"])
        assert _report_seed(first["posterior"]) != _report_seed(second["posterior"])
        # The order of the dimensions and the form of the group do not matter: the
        # plot (a Dataset) and the table (a tree node) get the same seed, and so does
        # a posterior whose sample dimensions are the other way round.
        assert _report_seed(first["posterior"].to_dataset()) == _report_seed(first["posterior"])
        turned = first["posterior"].to_dataset().transpose("draw", "feature2", "chain", ...)
        assert turned["mu"].dims == ("draw", "chain", "feature")
        assert _report_seed(turned) == _report_seed(first["posterior"])
        with pytest.warns(UserWarning, match="no posterior draws"):
            plain = _reported_vals(first["posterior"], cd, info)
        with pytest.warns(UserWarning, match="no posterior draws"):
            other = _reported_vals(turned, cd, info)
        assert other.dims == turned["vals"].dims != plain.dims
        np.testing.assert_array_equal(other.transpose(*plain.dims).to_numpy(), plain.to_numpy())
        drawn = []
        for tree in (first, first, second):
            with pytest.warns(UserWarning, match="no posterior draws"):
                drawn.append(_reported_vals(tree["posterior"], cd, info).to_numpy())
        np.testing.assert_array_equal(drawn[0], drawn[1])
        # Unrelated noise in the two traces: in the draws whose parameters are the
        # same (the second chain), every value differs.
        assert not np.any(drawn[0][1][:, miss] == drawn[2][1][:, miss])

    def test_single_sample_is_read_with_conditional_means(self):
        # A point estimate that was not filled (method="map" with impute=False): one
        # random draw would be reported as the estimate. The readers use the
        # conditional means, which is what fit_model stores for such a fit.
        from pybaycor.model import _reported_vals

        values, cd, info, mu, cov, vals, _ = self._setup(robust=False)
        single = _fake_posterior(mu, cov, vals, 1).isel(chain=[0])
        with pytest.warns(UserWarning, match="single sample.*conditional means.*draw=False"):
            got = _reported_vals(single["posterior"], cd, info)
        expected = _expected_means(values, mu, cov)
        np.testing.assert_allclose(got.to_numpy()[0, 0], expected, rtol=1e-8)
        assert got.attrs[IMPUTATION_ATTR] == "conditional_mean"
        assert np.isnan(single["posterior"]["vals"].to_numpy()).any()  # not modified
        # Two samples are draws.
        double = _fake_posterior(mu, cov, vals, 1)
        with pytest.warns(UserWarning, match="drawn for this call only"):
            drawn = _reported_vals(double["posterior"], cd, info)
        assert drawn.attrs[IMPUTATION_ATTR] == "conditional_draw"
        assert not np.allclose(drawn.to_numpy()[0, 0], expected)

    def test_only_numerical_errors_are_reported_as_warnings(self, monkeypatch):
        import pybaycor.model as model_module
        from pybaycor.model import _reported_vals

        _, cd, info, mu, cov, vals, _ = self._setup(robust=False)
        post = _fake_posterior(mu, cov, vals, 3)["posterior"]

        def broken(*args, **kwargs):
            raise KeyError("a programming error")

        monkeypatch.setattr(model_module, "_conditional_values", broken)
        with pytest.raises(KeyError, match="a programming error"):
            _reported_vals(post, cd, info)


@pytest.mark.filterwarnings("ignore:.*every variable missing:UserWarning")
class TestPatternGroupCoordinates:
    """Each ``obs_marginal_*`` variable knows which rows and variables it holds."""

    @pytest.mark.parametrize("mutable", [False, True])
    def test_marginal_case(self, mutable):
        values = _missing_3d()
        cd = CorrelationData(values, names=["a", "b", "c"])
        model, info = build_model(cd, mutable_values=mutable)
        assert info.case == "marginal"
        present = ~np.isnan(values)
        seen = []
        for rv in model.observed_RVs:
            pattern = rv.name.removeprefix("obs_marginal_")
            dims = tuple(model.named_vars_to_dims[rv.name])
            assert dims == (f"point_{pattern}", f"feature_{pattern}")
            rows = np.asarray(model.coords[dims[0]])
            names = list(model.coords[dims[1]])
            mask = np.array([c == "1" for c in pattern])
            assert names == [n for n, keep in zip("abc", mask, strict=True) if keep]
            np.testing.assert_array_equal(rows, np.nonzero((present == mask).all(axis=1))[0])
            # The observed values are those rows and columns of the standardised data.
            observed = model.rvs_to_values[rv].eval()
            z = cd.standardised(info.transform).values
            np.testing.assert_allclose(observed, z[np.ix_(rows, mask)])
            seen.extend(rows)
        # Every row with an observation is in exactly one group.
        assert sorted(seen) == [i for i in range(14) if present[i].any()]
        assert tuple(model.named_vars_to_dims["vals"]) == ("point", "feature")

    def test_mixed_case(self):
        values = _missing_3d()
        sig = np.zeros(values.shape)
        sig[[0, 6, 7], 0] = 0.3
        model, info = build_model(CorrelationData(values, sigma=sig))
        assert info.case == "augmented"
        coords = {k: list(np.asarray(v)) for k, v in model.coords.items() if k.startswith("point_")}
        assert coords == {"point_010": [2], "point_101": [1], "point_110": [3]}
        assert list(model.coords["feature_101"]) == ["x0", "x2"]

    def test_automatic_choice_follows_the_number_of_patterns(self, monkeypatch):
        import pybaycor.model as model_module

        # Three patterns with something observed (the row without observations has no
        # term of its own and is not counted).
        cd = CorrelationData(_missing_3d())
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            model, info = build_model(cd)
        assert info.n_patterns == 3 <= MAX_AUTO_PATTERNS
        assert info.marginalise_missing and info.case == "marginal" and info.n_marginalised == 8
        monkeypatch.setattr(model_module, "MAX_AUTO_PATTERNS", 3)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            assert build_model(cd, marginalise_missing="auto")[1].marginalise_missing
        monkeypatch.setattr(model_module, "MAX_AUTO_PATTERNS", 2)
        with pytest.warns(UserWarning, match="3 distinct patterns of missing entries, more than 2"):
            model, info = build_model(cd)
        assert not info.marginalise_missing and info.n_patterns == 3
        assert info.case == "augmented" and info.n_marginalised == 0
        assert model["theta_free"].type.shape == (8,)
        assert not model.observed_RVs and INTEGRATED_OUT_MASK not in model.named_vars
        # Either formulation can be forced; forcing the costly one says what it costs.
        with pytest.warns(UserWarning, match=r"have 3 distinct patterns of missing entries"):
            _, info = build_model(cd, marginalise_missing=True)
        assert info.marginalise_missing and info.n_patterns == 3
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            _, info = build_model(cd, marginalise_missing=False)
        assert not info.marginalise_missing and info.n_patterns == 3

    def test_automatic_choice_counts_only_rows_that_can_be_integrated_out(self):
        # Rows with an uncertain entry are sampled in any case: their patterns do not
        # count. Data without missing entries have none.
        values = _missing_3d()
        sig = np.zeros(values.shape)
        sig[[0, 6, 7], 0] = 0.3
        assert build_model(CorrelationData(values, sigma=sig))[1].n_patterns == 3
        sig[1, 0] = 0.3  # the other row of the pattern "101"
        assert build_model(CorrelationData(values, sigma=sig))[1].n_patterns == 2
        info = build_model(CorrelationData(values, sigma=0.3))[1]
        assert info.n_patterns == 0 and info.marginalise_missing
        info = build_model(CorrelationData(np.nan_to_num(values)))[1]
        assert info.n_patterns == 0 and info.marginalise_missing and info.case == "observed"

    @pytest.mark.parametrize("setting", ["yes", "Auto", 1, 0, None])
    def test_invalid_setting_is_rejected(self, setting):
        cd = CorrelationData(_missing_3d())
        with pytest.raises((TypeError, ValueError), match="must be True, False or 'auto'"):
            build_model(cd, marginalise_missing=setting)

    def test_many_patterns_are_sampled_by_default(self):
        # One observed variable per pattern: compiling many of them takes long, so the
        # default leaves such data to the latent formulation and says so.
        rng = np.random.default_rng(0)
        values = rng.normal(size=(200, 8))
        values[rng.uniform(size=values.shape) < 0.15] = np.nan
        cd = CorrelationData(values)
        small = CorrelationData(_missing_3d())
        with pytest.warns(
            UserWarning, match=r"\d+ distinct patterns of missing entries, more than"
        ):
            model, info = build_model(cd)
        assert info.n_patterns > MAX_AUTO_PATTERNS and not info.marginalise_missing
        assert info.case == "augmented" and info.n_marginalised == 0
        assert model["theta_free"].type.shape == (int(np.isnan(values).sum()),)
        with pytest.warns(UserWarning, match=r"have \d+ distinct patterns of missing entries"):
            model, info = build_model(cd, marginalise_missing=True)
        assert info.marginalise_missing and len(model.observed_RVs) == info.n_patterns + 1
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            build_model(cd, marginalise_missing=False)
            build_model(small)

    def test_all_uncertain_data_keep_the_latent_structure(self):
        # No entry is exact: the classic hierarchical model, in which an empty row is
        # sampled like the others (as in pybaycor 0.3), whatever marginalise_missing is.
        values = _missing_3d()
        cd = CorrelationData(values, sigma=0.3)
        for marginalise in (True, False):
            model, info = build_model(cd, marginalise_missing=marginalise)
            assert info.case == "latent" and info.n_marginalised == 0
            assert free_rv_names(model) == {"mu_z", "chol_z", "theta_z"}
            assert tuple(model.named_vars_to_dims["theta_z"]) == ("point", "feature")
        idata = _fake_posterior(np.zeros(3), np.eye(3), np.nan_to_num(values), 2)
        before = idata["posterior"]["vals"].to_numpy().copy()
        _, info = build_model(cd)
        impute_missing(idata, cd, info, random_seed=1)
        np.testing.assert_array_equal(idata["posterior"]["vals"].to_numpy(), before)


# ----------------------------------------------------------- two-piece Normal
# Location, and the scales where x is below and above it.
TP_MU, TP_S_BELOW, TP_S_ABOVE = 0.5, 1.0, 2.0


@pytest.fixture(scope="module")
def grid():
    x = np.linspace(-25.0, 25.0, 100_001)
    lp = twopiece_logp(x, TP_MU, TP_S_BELOW, TP_S_ABOVE).eval()
    return x, lp


class TestTwoPiece:
    MU, S_BELOW, S_ABOVE = TP_MU, TP_S_BELOW, TP_S_ABOVE

    def test_integrates_to_one(self, grid):
        x, lp = grid
        assert np.trapezoid(np.exp(lp), x) == pytest.approx(1.0, abs=1e-6)

    def test_continuous_at_mode(self):
        eps = 1e-9
        below = twopiece_logp(self.MU - eps, self.MU, self.S_BELOW, self.S_ABOVE).eval()
        above = twopiece_logp(self.MU + eps, self.MU, self.S_BELOW, self.S_ABOVE).eval()
        assert below == pytest.approx(above, abs=1e-8)

    def test_reduces_to_normal(self):
        x = np.linspace(-6.0, 6.0, 101)
        for s in (0.3, 1.0, 2.5):
            lp = twopiece_logp(x, self.MU, s, s).eval()
            np.testing.assert_allclose(lp, sps.norm.logpdf(x, self.MU, s), rtol=1e-6)
            lc = twopiece_logcdf(x, self.MU, s, s).eval()
            np.testing.assert_allclose(lc, sps.norm.logcdf(x, self.MU, s), rtol=1e-6)
            ls = twopiece_logsf(x, self.MU, s, s).eval()
            np.testing.assert_allclose(ls, sps.norm.logsf(x, self.MU, s), rtol=1e-6)

    def test_logcdf_matches_numerical_integration(self, grid):
        x, lp = grid
        cdf = np.cumsum(np.exp(lp)) * (x[1] - x[0])
        pts = np.array([-4.0, -1.0, 0.0, self.MU, 1.0, 3.0, 8.0])
        lc = twopiece_logcdf(pts, self.MU, self.S_BELOW, self.S_ABOVE).eval()
        np.testing.assert_allclose(np.exp(lc), np.interp(pts, x, cdf), atol=2e-4)
        # Analytic value at the mode: mass below mu is s_below / (s_below + s_above).
        at_mode = twopiece_logcdf(self.MU, self.MU, self.S_BELOW, self.S_ABOVE).eval()
        assert np.exp(at_mode) == pytest.approx(self.S_BELOW / (self.S_BELOW + self.S_ABOVE))

    def test_logsf_is_log1m_cdf(self):
        pts = np.linspace(-5.0, 8.0, 27)
        lc = twopiece_logcdf(pts, self.MU, self.S_BELOW, self.S_ABOVE).eval()
        ls = twopiece_logsf(pts, self.MU, self.S_BELOW, self.S_ABOVE).eval()
        np.testing.assert_allclose(ls, np.log1p(-np.exp(lc)), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(np.exp(lc) + np.exp(ls), 1.0, rtol=1e-10)

    def test_monotone_cdf(self):
        pts = np.linspace(-6.0, 8.0, 200)
        lc = twopiece_logcdf(pts, self.MU, self.S_BELOW, self.S_ABOVE).eval()
        assert (np.diff(lc) > 0).all()

    def test_broadcasts_over_arrays(self):
        x = np.array([-1.0, 0.0, 2.0])
        mu = np.array([0.0, 0.5, 1.0])
        s_below = np.array([1.0, 0.5, 2.0])
        s_above = np.array([2.0, 0.5, 1.0])
        lp = twopiece_logp(x, mu, s_below, s_above).eval()
        expected = [twopiece_logp(x[i], mu[i], s_below[i], s_above[i]).eval() for i in range(3)]
        np.testing.assert_allclose(lp, expected)

    def test_scales_are_named_by_the_side_of_x(self):
        # s_below applies where x < mu, s_above where x > mu, in all three helpers.
        kw = {"s_below": 0.5, "s_above": 2.0}
        norm = np.log(2.0 / 2.5)
        assert twopiece_logp(-1.0, 0.0, **kw).eval() == pytest.approx(
            norm + sps.norm.logpdf(-1.0 / 0.5)
        )
        assert twopiece_logp(1.0, 0.0, **kw).eval() == pytest.approx(
            norm + sps.norm.logpdf(1.0 / 2.0)
        )
        assert np.exp(twopiece_logcdf(-1.0, 0.0, **kw).eval()) == pytest.approx(
            2 * 0.5 / 2.5 * sps.norm.cdf(-1.0 / 0.5)
        )
        assert np.exp(twopiece_logsf(1.0, 0.0, **kw).eval()) == pytest.approx(
            2 * 2.0 / 2.5 * sps.norm.sf(1.0 / 2.0)
        )


# -------------------------------------------------- censored likelihood terms
class TestCensoredLikelihood:
    """The censored observation channels of the model equal scipy's Normal values."""

    def _potential(self, model, name, point):
        fn = model.compile_fn(
            model.replace_rvs_by_values([model[name]]),
            inputs=model.value_vars,
            on_unused_input="ignore",
        )
        return float(fn(point)[0])

    def test_symmetric_upper_and_lower_limits(self, xdata, rng):
        sig = np.full(xdata.shape, 0.4)
        cens = np.zeros(xdata.shape, dtype=int)
        cens[:3, 1] = -1
        cens[3:6, 0] = 1
        cd = CorrelationData(xdata, sigma=sig, censoring=cens)
        model, _ = build_model(cd, standardize=False)  # data units == model units
        point = model.initial_point()
        point["theta_z"] = xdata + rng.normal(scale=0.5, size=xdata.shape)
        theta = point["theta_z"]
        up = self._potential(model, "obs_upper_logp", point)
        expected_up = sps.norm.logcdf(cd.upper[:3, 1], theta[:3, 1], 0.4).sum()
        assert up == pytest.approx(expected_up, rel=1e-6)
        lo = self._potential(model, "obs_lower_logp", point)
        expected_lo = sps.norm.logsf(cd.lower[3:6, 0], theta[3:6, 0], 0.4).sum()
        assert lo == pytest.approx(expected_lo, rel=1e-6)

    def test_symmetric_interval(self, xdata, rng):
        sig = np.full(xdata.shape, 0.4)
        lo = np.full(xdata.shape, np.nan)
        hi = np.full(xdata.shape, np.nan)
        lo[:3, 1] = xdata[:3, 1] - 0.5
        hi[:3, 1] = xdata[:3, 1] + 0.8
        cd = CorrelationData(xdata, sigma=sig, lower=lo, upper=hi)
        model, _ = build_model(cd, standardize=False)
        point = model.initial_point()
        point["theta_z"] = xdata + rng.normal(scale=0.5, size=xdata.shape)
        theta = point["theta_z"]
        got = self._potential(model, "obs_interval_logp", point)
        expected = np.log(
            sps.norm.cdf(hi[:3, 1], theta[:3, 1], 0.4) - sps.norm.cdf(lo[:3, 1], theta[:3, 1], 0.4)
        ).sum()
        assert got == pytest.approx(expected, rel=1e-6)

    def test_symmetric_observed_channel(self, xdata, rng):
        sig = np.full(xdata.shape, 0.4)
        cd = CorrelationData(xdata, sigma=sig)
        model, _ = build_model(cd, standardize=False)
        point = model.initial_point()
        point["theta_z"] = xdata + rng.normal(scale=0.5, size=xdata.shape)
        logps = model.point_logps(point, round_vals=12)
        expected = sps.norm.logpdf(xdata, point["theta_z"], 0.4).sum()
        assert float(logps["obs_z"]) == pytest.approx(expected, rel=1e-8)

    def test_asymmetric_observed_channel(self, xdata, rng):
        lo_s = np.full(xdata.shape, 0.2)
        hi_s = np.full(xdata.shape, 0.6)
        cd = CorrelationData(xdata, sigma_lower=lo_s, sigma_upper=hi_s)
        model, _ = build_model(cd, standardize=False)
        point = model.initial_point()
        point["theta_z"] = xdata + rng.normal(scale=0.5, size=xdata.shape)
        got = self._potential(model, "obs_asym_logp", point)
        # The measurement scatters below the true value with the upper uncertainty.
        expected = twopiece_logp(xdata, point["theta_z"], s_below=hi_s, s_above=lo_s).eval().sum()
        assert got == pytest.approx(expected, rel=1e-8)

    def test_asymmetric_uncertainties_follow_the_quoted_convention(self, xdata):
        # x (+0.6, -0.2): a true value 0.5 above the measurement is far more likely
        # than one 0.5 below it, and each side is a Normal with the quoted scale.
        lo_s = np.full(xdata.shape, 0.2)
        hi_s = np.full(xdata.shape, 0.6)
        model, _ = build_model(
            CorrelationData(xdata, sigma_lower=lo_s, sigma_upper=hi_s), standardize=False
        )
        point = model.initial_point()

        def logp(offset):
            point["theta_z"] = xdata + offset
            return self._potential(model, "obs_asym_logp", point)

        n = xdata.size
        assert logp(0.5) - logp(0.0) == pytest.approx(-0.5 * n * (0.5 / 0.6) ** 2, rel=1e-8)
        assert logp(-0.5) - logp(0.0) == pytest.approx(-0.5 * n * (0.5 / 0.2) ** 2, rel=1e-8)

    # Quoted uncertainties of the censored tests below: x (+0.6, -0.2).
    S_MINUS, S_PLUS = 0.2, 0.6

    def _asymmetric_censored_model(self, xdata, **censoring):
        cd = CorrelationData(
            xdata,
            sigma_lower=np.full(xdata.shape, self.S_MINUS),
            sigma_upper=np.full(xdata.shape, self.S_PLUS),
            **censoring,
        )
        model, _ = build_model(cd, standardize=False)  # data units == model units
        return cd, model, model.initial_point()

    def test_asymmetric_upper_limit_uses_the_quoted_sides(self, xdata):
        # The measurement lies below the true value with probability
        # s_plus / (s_minus + s_plus) = 0.75, so an upper limit U with the true value
        # exactly at U has P(measurement < U) = 0.75. The mirrored model gives 0.25.
        cens = _cens_upper(3, 1, xdata.shape)
        cd, model, point = self._asymmetric_censored_model(xdata, censoring=cens)
        theta = xdata.copy()
        theta[:3, 1] = cd.upper[:3, 1]
        point["theta_z"] = theta
        got = self._potential(model, "obs_upper_logp", point)
        assert got == pytest.approx(3 * np.log(0.75), rel=1e-6)
        # Away from the limit each side has its own scale: for a true value above U
        # the measurement has to scatter down, with the scale s_plus.
        point["theta_z"] = theta + 0.5
        got = self._potential(model, "obs_upper_logp", point)
        expected = 3 * np.log(1.5 * sps.norm.cdf(-0.5 / self.S_PLUS))
        assert got == pytest.approx(expected, rel=1e-6)

    def test_asymmetric_lower_limit_uses_the_quoted_sides(self, xdata):
        # A lower limit L with the true value at L: P(measurement > L) = 0.25.
        cens = -_cens_upper(3, 0, xdata.shape)
        cd, model, point = self._asymmetric_censored_model(xdata, censoring=cens)
        assert cd.is_lower_limit[:3, 0].all()
        theta = xdata.copy()
        theta[:3, 0] = cd.lower[:3, 0]
        point["theta_z"] = theta
        got = self._potential(model, "obs_lower_logp", point)
        assert got == pytest.approx(3 * np.log(0.25), rel=1e-6)
        # A true value below L: the measurement scatters up with the scale s_minus.
        point["theta_z"] = theta - 0.3
        got = self._potential(model, "obs_lower_logp", point)
        expected = 3 * np.log(0.5 * sps.norm.sf(0.3 / self.S_MINUS))
        assert got == pytest.approx(expected, rel=1e-6)

    def test_asymmetric_interval_matches_the_integrated_density(self, xdata):
        # The probability of an interval, by numerical integration of the density of
        # the measurement given the true value, written out here without the helpers.
        s_minus, s_plus = self.S_MINUS, self.S_PLUS
        lo = np.full(xdata.shape, np.nan)
        hi = np.full(xdata.shape, np.nan)
        lo[:4, 1] = xdata[:4, 1] - 0.5
        hi[:4, 1] = xdata[:4, 1] + 0.8
        _, model, point = self._asymmetric_censored_model(xdata, lower=lo, upper=hi)
        # True values inside the interval on both sides of its middle, and outside it.
        offsets = np.array([-0.3, 0.1, 0.4, 1.0])
        theta = xdata.copy()
        theta[:4, 1] += offsets
        point["theta_z"] = theta
        got = self._potential(model, "obs_interval_logp", point)

        def density(m, true):
            scale = s_plus if m < true else s_minus
            return 2.0 / (s_minus + s_plus) * sps.norm.pdf((m - true) / scale)

        probs = []
        for low, high, true in zip(lo[:4, 1], hi[:4, 1], theta[:4, 1], strict=True):
            # Split the integral at the true value, where the scale changes.
            edges = [low, *([true] if low < true < high else []), high]
            probs.append(
                sum(
                    integrate.quad(density, a, b, args=(true,), epsabs=1e-13, epsrel=1e-13)[0]
                    for a, b in itertools.pairwise(edges)
                )
            )
        # Worked out separately with scipy (offset: quoted sides, mirrored sides):
        # -0.3: 0.4458, 0.8706;  0.1: 0.7619, 0.8168;  0.4: 0.8884, 0.6213;
        # 1.0: 0.5448, 0.0793.
        np.testing.assert_allclose(probs, [0.4458, 0.7619, 0.8884, 0.5448], atol=5e-5)
        assert got == pytest.approx(np.log(probs).sum(), rel=1e-6)

    def test_censoring_is_informative(self, xdata):
        # Moving a latent value far above its upper limit must lower the likelihood.
        sig = np.full(xdata.shape, 0.4)
        cens = _cens_upper(3, 1, xdata.shape)
        cd = CorrelationData(xdata, sigma=sig, censoring=cens)
        model, _ = build_model(cd, standardize=False)
        point = model.initial_point()
        base = self._potential(model, "obs_upper_logp", point)
        point["theta_z"][:3, 1] = cd.upper[:3, 1] + 3.0
        moved = self._potential(model, "obs_upper_logp", point)
        assert moved < base - 10


def test_latent_case_exact_censored_entries_are_constrained(xdata):
    """Exact censored entries force the bounded reparameterisation even if all is latent."""
    sig = np.full(xdata.shape, 0.3)
    sig[:3, 1] = 0.0  # censored entries quoted without an error bar
    cens = _cens_upper(3, 1, xdata.shape)
    cd = CorrelationData(xdata, sigma=sig, censoring=cens)
    assert cd.is_latent.all()
    model, info = build_model(cd, standardize=False)
    assert info.case == "augmented"
    names = free_rv_names(model)
    assert "theta_upper_raw" in names
    assert "theta_z" not in names
    rng = np.random.default_rng(0)
    point = model.initial_point()
    for _ in range(5):
        point["theta_upper_raw"] = rng.normal(scale=3.0, size=point["theta_upper_raw"].shape)
        vals = eval_at_point(model, ["vals"], point)["vals"]
        assert np.all(vals[:3, 1] < cd.upper[:3, 1])
