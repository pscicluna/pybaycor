"""Tests of the :class:`pybaycor.BayesianCorrelation` API (no MCMC: MAP fits only)."""

from __future__ import annotations

import importlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytensor
import pytest
import xarray as xr

import pybaycor as pbc
import pybaycor.correlation as correlation_module
from conftest import make_gaussian_data, posterior_tree
from pybaycor import (
    BayesianCorrelation,
    CorrelationData,
    HierarchicalBayesianCorrelation,
    HierarchicalRobustBayesianCorrelation,
    RobustBayesianCorrelation,
)

N = 30
RHO = 0.6


@pytest.fixture(scope="module", autouse=True)
def fast_compile():
    """No MCMC here: skip the C compilation of the few MAP fits."""
    with pytensor.config.change_flags(mode="FAST_COMPILE"):
        yield


@pytest.fixture(scope="module")
def xy():
    return make_gaussian_data(N, RHO, seed=11)


@pytest.fixture(scope="module")
def map_observed(xy):
    bc = BayesianCorrelation(xy, names=["a", "b"])
    bc.fit(method="map", progressbar=False)
    return bc


@pytest.fixture(scope="module")
def map_latent(xy):
    bc = BayesianCorrelation(xy, sigma=0.25, names=["a", "b"])
    bc.fit(method="map", progressbar=False)
    return bc


# ----------------------------------------------------------------- construction
class TestConstruction:
    def test_from_data(self, xy):
        bc = BayesianCorrelation(xy)
        assert bc.ndim == 2
        assert bc.npoints == N
        assert bc.names == ["x0", "x1"]
        assert isinstance(bc.data, CorrelationData)
        assert bc.info.case == "observed"
        assert not bc.fitted
        assert bc.trace is None and bc.idata is None
        assert bc.summary is None
        assert bc.transform is bc.info.transform

    def test_from_xy(self, xy):
        bc = BayesianCorrelation(x=xy[:, 0], y=xy[:, 1])
        assert bc.names == ["x", "y"]
        np.testing.assert_array_equal(bc.data.values, xy)
        bc = BayesianCorrelation(x=xy[:, 0], y=xy[:, 1], names=["u", "v"])
        assert bc.names == ["u", "v"]

    def test_identifiability_warning_points_at_caller(self):
        data = np.arange(12.0).reshape(6, 2)
        data[:4, 1] = np.nan  # only two points have both variables
        with pytest.warns(UserWarning, match="weakly identified") as record:
            BayesianCorrelation(data)
        (warning,) = [w for w in record if "weakly identified" in str(w.message)]
        assert Path(warning.filename).name == Path(__file__).name

    def test_missing_input_raises(self, xy):
        with pytest.raises(ValueError, match="Either data must be given"):
            BayesianCorrelation()
        with pytest.raises(ValueError, match="Either data must be given"):
            BayesianCorrelation(x=xy[:, 0])

    def test_correlation_data_instance(self, xy):
        cd = CorrelationData(xy, sigma=0.2, names=["p", "q"])
        bc = BayesianCorrelation(cd)
        assert bc.data is cd
        assert bc.names == ["p", "q"]
        assert bc.info.case == "latent"

    def test_ndim_mismatch_raises(self, xy):
        with pytest.raises(ValueError, match="same number of features and ndim"):
            BayesianCorrelation(xy, ndim=3)
        assert BayesianCorrelation(xy, ndim=2).ndim == 2

    def test_options_forwarded(self, xy):
        bc = BayesianCorrelation(xy, sigma=0.2, robust=True, error_scale=True, priors={"eta": 3.0})
        assert bc.robust and bc.info.robust
        assert bc.error_scale and bc.info.error_scale
        assert bc.info.priors["eta"] == 3.0
        assert bc.priors == {"eta": 3.0}
        assert "nu" in bc.model.named_vars
        assert "error_scale" in bc.model.named_vars

    def test_censoring_and_bounds_forwarded(self, xy):
        cens = np.zeros(xy.shape, dtype=int)
        cens[:3, 1] = -1
        lo = np.full(xy.shape, np.nan)
        lo[4, 0] = xy[4, 0] - 1
        hi = np.full(xy.shape, np.nan)
        hi[4, 0] = xy[4, 0] + 1
        bc = BayesianCorrelation(xy, censoring=cens, lower=lo, upper=hi)
        assert bc.data.n_censored == 4
        assert bc.info.case == "augmented"

    def test_unknown_prior_raises(self, xy):
        with pytest.raises(ValueError, match="Unknown prior keys"):
            BayesianCorrelation(xy, priors={"nope": 1})

    def test_correlation_data_with_extra_arguments_raises(self, xy):
        cd = CorrelationData(xy)
        with pytest.raises(ValueError, match=r"would be ignored.*sigma"):
            BayesianCorrelation(cd, sigma=0.5)
        with pytest.raises(ValueError, match="names"):
            BayesianCorrelation(cd, names=["a", "b"])
        bc = BayesianCorrelation(cd)
        assert bc.data is cd

    def test_xy_with_errors(self, xy):
        xerr = np.full(N, 0.1)
        bc = BayesianCorrelation(x=xy[:, 0], y=xy[:, 1], x_err=xerr, y_err=0.2)
        np.testing.assert_array_equal(bc.data.sigma[:, 0], 0.1)
        np.testing.assert_array_equal(bc.data.sigma[:, 1], 0.2)
        assert not bc.data.is_asymmetric.any()
        bc = BayesianCorrelation(x=xy[:, 0], y=xy[:, 1], y_err=0.2)
        assert bc.data.is_exact[:, 0].all()
        with pytest.raises(ValueError, match="not both"):
            BayesianCorrelation(x=xy[:, 0], y=xy[:, 1], x_err=0.1, sigma=0.1)
        with pytest.raises(ValueError, match="cannot be combined"):
            BayesianCorrelation(xy, x_err=0.1)
        with pytest.raises(ValueError, match="same length"):
            BayesianCorrelation(x=xy[:, 0], y=xy[:-1, 1])

    def test_asymmetric_sigma_keywords(self, xy):
        bc = BayesianCorrelation(xy, sigma_lower=0.1, sigma_upper=0.3)
        assert bc.data.is_asymmetric.all()
        assert "obs_asym_logp" in {p.name for p in bc.model.potentials}

    def test_deprecated_per_variable_priors(self, xy):
        with pytest.warns(DeprecationWarning):
            bc = BayesianCorrelation(
                xy, mu_prior=[[0.0, 0.0], [1000.0, 1000.0]], sigma_prior=[100.0, 5.0]
            )
        np.testing.assert_array_equal(bc.info.priors["mu"][1], [1000.0, 1000.0])
        np.testing.assert_array_equal(bc.info.priors["sigma"], [100.0, 5.0])
        assert np.isfinite(bc.model.compile_logp()(bc.model.initial_point()))
        with (
            pytest.raises(ValueError, match="mu_prior must be"),
            pytest.warns(DeprecationWarning),
        ):
            BayesianCorrelation(xy, mu_prior=[0.0, 1.0, 2.0])
        with (
            pytest.raises(ValueError, match="sigma_prior must be"),
            pytest.warns(DeprecationWarning),
        ):
            BayesianCorrelation(xy, sigma_prior=[1.0, 2.0, 3.0])

    def test_correlation_data_equality_does_not_raise(self, xy):
        cd = CorrelationData(xy)
        assert cd == cd
        assert not (cd == CorrelationData(xy))  # identity semantics, never a ValueError
        assert cd.standardised(pbc.Standardisation.identity(2)) != cd

    def test_error_scale_without_uncertainties_is_reported(self, xy):
        with pytest.warns(UserWarning, match="error_scale=True has no effect"):
            bc = BayesianCorrelation(xy, error_scale=True)
        assert bc.error_scale is False
        assert bc.info.error_scale is False
        assert "error-scale" not in bc.describe()

    def test_deprecated_priors_warn_and_disable_standardisation(self, xy):
        with pytest.warns(DeprecationWarning, match="mu_prior/sigma_prior are deprecated"):
            bc = BayesianCorrelation(xy, mu_prior=[1.0, 3.0], sigma_prior=4.0)
        assert bc.standardize is False
        assert bc.info.priors["mu"] == (1.0, 3.0)
        assert bc.info.priors["sigma"] == 4.0
        np.testing.assert_array_equal(bc.transform.loc, 0.0)
        np.testing.assert_array_equal(bc.transform.scale, 1.0)

    def test_deprecated_sigma_prior_alone(self, xy):
        with pytest.warns(DeprecationWarning):
            bc = BayesianCorrelation(xy, sigma_prior=[2.0])
        assert bc.info.priors["sigma"] == 2.0
        assert bc.info.priors["mu"] == pbc.DEFAULT_PRIORS["mu"]
        assert not bc.standardize

    def test_explicit_priors_win_over_deprecated(self, xy):
        with pytest.warns(DeprecationWarning):
            bc = BayesianCorrelation(xy, priors={"sigma": 9.0}, sigma_prior=4.0)
        assert bc.info.priors["sigma"] == 9.0

    def test_standardize_false(self, xy):
        bc = BayesianCorrelation(xy, standardize=False)
        assert not bc.standardize
        np.testing.assert_array_equal(bc.transform.scale, 1.0)


# ------------------------------------------------------------------- strings
class TestStrings:
    def test_repr(self, xy):
        bc = BayesianCorrelation(xy)
        r = repr(bc)
        assert r.startswith("<BayesianCorrelation Gaussian")
        assert f"{N} points x 2 variables" in r
        assert "observed model" in r
        assert "not fitted" in r
        assert "robust Student-t" in repr(BayesianCorrelation(xy, robust=True))

    def test_repr_fitted(self, map_observed):
        assert repr(map_observed).endswith("fitted>")
        assert "not fitted" not in repr(map_observed)

    def test_describe(self, xy):
        bc = BayesianCorrelation(xy, sigma=0.2, robust=True, error_scale=True, names=["a", "b"])
        text = bc.describe()
        assert text.startswith(bc.data.describe())
        assert f"Model: latent, {2 * N} latent values" in text
        assert "robust (Student-t)" in text
        assert "error-scale factors" in text
        assert "standardised" in text
        plain = BayesianCorrelation(xy, standardize=False).describe()
        assert "Model: observed, 0 latent values" in plain
        assert "standardised" not in plain

    def test_describe_missing_entries(self, xy):
        data = xy.copy()
        data[[1, 4, 8], 1] = np.nan
        bc = BayesianCorrelation(data)
        assert "marginal model" in repr(bc)
        assert "Model: marginal, 0 latent values, 3 missing values integrated out" in bc.describe()
        sampled = BayesianCorrelation(data, marginalise_missing=False)
        assert "augmented model" in repr(sampled)
        assert "Model: augmented, 3 latent values, standardised" in sampled.describe()


# ----------------------------------------------------------------- before fit
class TestRequireFit:
    @pytest.mark.parametrize(
        "call",
        [
            lambda bc: bc.summarise(printout=False),
            lambda bc: bc.summarize(printout=False),
            lambda bc: bc.data_summary(printout=False),
            lambda bc: bc.correlation_summary(),
            lambda bc: bc.correlation(),
            lambda bc: bc.bayes_factor(),
            lambda bc: bc.prob_outside_rope(rope=0.1),
            lambda bc: bc.inferred_values(),
            lambda bc: bc.null_pvalue(n_sim=1),
        ],
    )
    def test_methods_raise_before_fit(self, xy, call):
        bc = BayesianCorrelation(xy)
        with pytest.raises(RuntimeError, match="run fit\\(\\)"):
            call(bc)


# ------------------------------------------------------------------ fit (MAP)
class TestMapFit:
    def test_returns_datatree(self, map_observed):
        idata = map_observed.trace
        assert isinstance(idata, xr.DataTree)
        assert map_observed.idata is idata
        assert map_observed.fitted
        post = idata["posterior"]
        assert "chol_corr" in post.data_vars
        assert post["chol_corr"].dims == ("chain", "draw", "feature", "feature2")
        assert post["chol_corr"].shape == (1, 1, 2, 2)
        assert list(post["feature"].values) == ["a", "b"]
        for name in ("mu", "chol_stds", "cov"):
            assert name in post.data_vars
        assert map_observed.fit_kwargs["method"] == "map"
        assert map_observed.approx is not None  # the raw MAP point

    def test_map_is_sensible(self, map_observed, xy):
        corr = float(map_observed.trace["posterior"]["chol_corr"].values[0, 0, 0, 1])
        naive = np.corrcoef(xy.T)[0, 1]
        assert abs(corr - naive) < 0.15
        mu = map_observed.trace["posterior"]["mu"].values[0, 0]
        np.testing.assert_allclose(mu, xy.mean(axis=0), atol=0.3)

    def test_summarise(self, map_observed):
        df = map_observed.summarise(printout=False)
        assert isinstance(df, pd.DataFrame)
        assert map_observed.summary is df
        assert "chol_corr[a, b]" in df.index
        assert "mu[a]" in df.index and "chol_stds[b]" in df.index
        assert "mean" in df.columns
        assert df.loc["chol_corr[a, a]", "mean"] == pytest.approx(1.0)

    def test_summarise_var_names_and_round(self, map_observed):
        df = map_observed.summarise(var_names=["mu"], printout=False, round_to=2)
        assert list(df.index) == ["mu[a]", "mu[b]"]

    def test_summarise_prints(self, map_observed, capsys):
        map_observed.summarise()
        assert "chol_corr" in capsys.readouterr().out

    def test_null_pvalue_preserves_missing_mask(self, monkeypatch):
        rng = np.random.default_rng(17)
        data = rng.normal(size=(12, 2))
        data[[1, 4, 8], 1] = np.nan
        bc = BayesianCorrelation(data)
        bc.fit(method="map", progressbar=False)

        original_build_model = correlation_module.build_model
        simulated_masks = []

        def recording_build_model(input_data, **kwargs):
            if kwargs.get("mutable_values"):
                simulated_masks.append(input_data.is_missing.copy())
            return original_build_model(input_data, **kwargs)

        monkeypatch.setattr(correlation_module, "build_model", recording_build_model)
        bc.null_pvalue(n_sim=1, method="map", progressbar=False, random_seed=3)

        assert len(simulated_masks) == 1
        np.testing.assert_array_equal(simulated_masks[0], bc.data.is_missing)

    def test_marginalise_missing_is_read_only_and_survives_old_pickles(self, monkeypatch):
        import cloudpickle as pickle

        rng = np.random.default_rng(17)
        data = rng.normal(size=(12, 2))
        data[[1, 4, 8], 1] = np.nan
        bc = BayesianCorrelation(data)
        assert bc.marginalise_missing is True and bc.info.marginalise_missing
        assert BayesianCorrelation(data, marginalise_missing=False).marginalise_missing is False
        with pytest.raises(AttributeError, match="marginalise_missing is read-only"):
            bc.marginalise_missing = False
        assert bc.marginalise_missing is True
        assert "marginalise_missing" not in vars(bc)
        bc.fit(method="map", progressbar=False)
        # An object pickled by pybaycor 0.3. Its model samples every missing value
        # (the only formulation then), and neither the object nor its ModelInfo has
        # the attributes that came with the integrated-out formulation: unpickling
        # restores the instance dictionaries as they were stored, without them.
        old = BayesianCorrelation(data, marginalise_missing=False)
        old.fit(method="map", progressbar=False)
        state = pickle.loads(pickle.dumps(old))
        for name in ("marginalise_missing", "n_marginalised", "n_patterns"):
            del vars(state.info)[name]
        assert "marginalise_missing" not in vars(state)
        old = pickle.loads(pickle.dumps(state))
        assert not {"marginalise_missing", "n_marginalised", "n_patterns"} & set(vars(old.info))
        assert old.info.n_marginalised == 0 and old.info.n_patterns == 0
        assert "theta_free" in old.model.named_vars
        # Its trace is read as it is: the missing values were sampled.
        mean, _ = old.inferred_values()
        assert np.isfinite(mean).all()
        assert "integrated_out_values" not in old.trace["posterior"]["vals"].attrs
        # An object pickled when marginalise_missing was an ordinary attribute of a
        # development version: the stale value is ignored, the model description rules.
        stale = pickle.loads(pickle.dumps(bc))
        vars(stale)["marginalise_missing"] = False  # as that version stored it
        stale = pickle.loads(pickle.dumps(stale))
        built = []
        original_build_model = correlation_module.build_model

        def recording_build_model(input_data, **kwargs):
            built.append(kwargs["marginalise_missing"])
            return original_build_model(input_data, **kwargs)

        monkeypatch.setattr(correlation_module, "build_model", recording_build_model)
        for restored, expected in ((old, False), (stale, True)):
            assert restored.marginalise_missing is expected
            with pytest.raises(AttributeError, match="marginalise_missing is read-only"):
                restored.marginalise_missing = not expected
            pvalue = restored.null_pvalue(n_sim=1, method="map", progressbar=False, random_seed=3)
            assert 0.0 < pvalue <= 1.0
        # The null model and the model of the simulated data keep the formulation of
        # the restored object.
        assert built == [False, False, True, True]

    @pytest.mark.parametrize("marginalise", [True, False])
    def test_null_pvalue_keeps_the_missing_data_formulation(self, monkeypatch, marginalise):
        rng = np.random.default_rng(17)
        data = rng.normal(size=(12, 2))
        data[[1, 4, 8], 1] = np.nan
        bc = BayesianCorrelation(data, marginalise_missing=marginalise)
        assert bc.info.case == ("marginal" if marginalise else "augmented")
        bc.fit(method="map", progressbar=False)

        original_build_model = correlation_module.build_model
        built = []

        def recording_build_model(input_data, **kwargs):
            model, info = original_build_model(input_data, **kwargs)
            built.append((kwargs, info, {rv.name for rv in model.free_RVs}))
            return model, info

        monkeypatch.setattr(correlation_module, "build_model", recording_build_model)
        pvalue = bc.null_pvalue(n_sim=2, method="map", progressbar=False, random_seed=3)
        assert 0.0 < pvalue <= 1.0
        assert len(built) == 2  # the null model and one model for all simulated data sets
        for _, info, free in built:
            assert info.n_marginalised == (3 if marginalise else 0)
            assert ("theta_free" in free) is not marginalise
        assert built[1][0]["mutable_values"]

    def test_null_pvalue_passes_fit_options_to_every_fit(self, monkeypatch):
        rng = np.random.default_rng(19)
        bc = BayesianCorrelation(rng.normal(size=(15, 2)))
        bc.fit(method="map", progressbar=False)

        original_fit_model = correlation_module.fit_model
        calls = []

        def recording_fit_model(model, **kwargs):
            calls.append(kwargs)
            return original_fit_model(model, **kwargs)

        monkeypatch.setattr(correlation_module, "fit_model", recording_fit_model)
        pvalue = bc.null_pvalue(
            n_sim=2,
            method="map",
            progressbar=False,
            random_seed=3,
            target_accept=0.95,
            vi_iterations=123,
            maxeval=500,  # a pymc.find_MAP option, passed through
        )
        assert 0.0 < pvalue <= 1.0
        assert len(calls) == 3  # the null model and the two simulated data sets
        for kwargs in calls:
            assert kwargs["method"] == "map"
            assert kwargs["target_accept"] == 0.95
            assert kwargs["vi_iterations"] == 123
            assert kwargs["maxeval"] == 500
            assert kwargs["impute"] is False

    def test_null_pvalue_rejects_impute(self):
        rng = np.random.default_rng(19)
        bc = BayesianCorrelation(rng.normal(size=(15, 2)))
        bc.fit(method="map", progressbar=False)
        with pytest.raises(TypeError, match="impute"):
            bc.null_pvalue(n_sim=1, method="map", impute=True)

    def test_missing_entries_are_imputed_after_the_fit(self):
        rng = np.random.default_rng(29)
        data = rng.multivariate_normal([1.0, -2.0], [[1.0, 0.7], [0.7, 1.0]], size=25)
        data[[2, 7, 19], 1] = np.nan
        data[11, 0] = np.nan
        miss = np.isnan(data)
        bc = BayesianCorrelation(data)
        assert bc.info.case == "marginal"
        bc.fit(method="map", progressbar=False)
        vals = bc.trace["posterior"]["vals"]
        assert vals.dims == ("chain", "draw", "point", "feature")
        assert vals.attrs["integrated_out_values"] == "conditional_mean"
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)  # a point estimate: no warning
            mean, sd = bc.inferred_values()
        assert mean.shape == data.shape and np.isfinite(mean).all()
        np.testing.assert_allclose(mean[~miss], data[~miss])
        np.testing.assert_array_equal(sd, 0.0)  # a point estimate
        # At a point estimate the imputed value is the conditional expectation.
        post = bc.trace["posterior"]
        mu = post["mu"].to_numpy().reshape(2)
        cov = post["cov"].to_numpy().reshape(2, 2)
        expected = mu[1] + cov[0, 1] / cov[0, 0] * (data[[2, 7, 19], 0] - mu[0])
        np.testing.assert_allclose(mean[[2, 7, 19], 1], expected, rtol=1e-6)
        expected = mu[0] + cov[0, 1] / cov[1, 1] * (data[11, 1] - mu[1])
        np.testing.assert_allclose(mean[11, 0], expected, rtol=1e-6)
        import matplotlib.pyplot as plt

        plt.close(bc.plot_data(n_ellipses=0))

    @pytest.mark.parametrize("kind", ["marginal", "marginal-robust", "mixed", "mixed-robust"])
    def test_map_fit_stores_the_mask_of_integrated_out_entries(self, kind):
        # find_MAP stores no constant data; fit_model adds the mask, with the
        # coordinates of the model and the code of its likelihood family.
        robust = kind.endswith("robust")
        rng = np.random.default_rng(31)
        if kind.startswith("marginal"):
            data = rng.multivariate_normal([1.0, -2.0], [[1.0, 0.7], [0.7, 1.0]], size=25)
            data[[2, 7, 19], 1] = np.nan
            data[11, 0] = np.nan
            sigma = None
            expected = np.isnan(data)
            names = ["u", "v"]
        else:
            cov = [[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]]
            data = rng.multivariate_normal([0.0, 1.0, -1.0], cov, size=30)
            sigma = np.zeros(data.shape)
            sigma[:8, 0] = 0.3  # the first rows are uncertain: their values are sampled
            data[5:12, 1] = np.nan  # rows 5 to 7 are uncertain, rows 8 to 11 are exact
            data[10:14, 2] = np.nan
            expected = np.isnan(data)
            expected[:8] = False
            names = ["u", "v", "w"]
        bc = BayesianCorrelation(data, sigma=sigma, robust=robust, names=names)
        assert bc.info.case == ("marginal" if sigma is None else "augmented")
        assert bc.info.n_marginalised == expected.sum()
        bc.fit(method="map", progressbar=False)
        stored = bc.trace["constant_data"]["integrated_out"]
        assert stored.dims == ("point", "feature")
        assert stored.dtype.kind == "i"
        np.testing.assert_array_equal(stored["point"].to_numpy(), np.arange(len(data)))
        assert list(stored["feature"].to_numpy()) == names
        np.testing.assert_array_equal(stored.to_numpy(), expected * (2 if robust else 1))
        vals = bc.trace["posterior"]["vals"]
        assert vals.attrs["integrated_out_values"] == "conditional_mean"
        assert list(vals["feature"].to_numpy()) == names
        point = vals.to_numpy().reshape(data.shape)
        assert np.isfinite(point).all()
        fixed = bc.data.is_fixed
        np.testing.assert_allclose(point[fixed], data[fixed], rtol=1e-10)
        # The trace alone reproduces the stored means, and leaves them without force.
        with pytest.warns(UserWarning, match="already holds the means of"):
            pbc.impute_missing(bc.trace)
        again = bc.trace.copy(deep=True)
        pbc.impute_missing(again, draw=False, force=True)
        np.testing.assert_allclose(
            again["posterior"]["vals"].to_numpy().reshape(data.shape), point, rtol=1e-12
        )
        # The posterior predictive simulation needs nothing more than this fit.
        ppc = bc.sample_posterior_predictive(draws=20, random_seed=1)
        rep = ppc["posterior_predictive"]["obs"].to_numpy()[0]
        missing = np.broadcast_to(np.isnan(data), rep.shape)
        assert np.isnan(rep[missing]).all() and np.isfinite(rep[~missing]).all()
        # impute=False: the same mask, the entries empty and marked as such, and no
        # warning about draws that were never attempted.
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            bare, _ = pbc.fit_model(bc.model, method="map", progressbar=False, impute=False)
        np.testing.assert_array_equal(
            bare["constant_data"]["integrated_out"].to_numpy(), stored.to_numpy()
        )
        vals = bare["posterior"]["vals"]
        assert vals.attrs["integrated_out_values"] == "not_imputed"
        empty = np.isnan(vals.to_numpy().reshape(data.shape))
        np.testing.assert_array_equal(empty, expected)

    def test_null_pvalue_does_not_repeat_identifiability_warning(self):
        rng = np.random.default_rng(23)
        data = rng.normal(size=(12, 2))
        data[:10, 1] = np.nan  # only two points have both variables
        data[0, 0] = np.nan  # and one point has neither
        with pytest.warns(UserWarning) as creation:
            bc = BayesianCorrelation(data)
        messages = " ".join(str(w.message) for w in creation)
        assert "weakly identified" in messages and "every variable missing" in messages
        bc.fit(method="map", progressbar=False)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            bc.null_pvalue(n_sim=2, method="map", progressbar=False, random_seed=5)
        repeated = [
            str(w.message)
            for w in record
            if "weakly identified" in str(w.message) or "every variable missing" in str(w.message)
        ]
        assert not repeated

    def test_asymmetric_uncertainties_with_missing_entries(self):
        rng = np.random.default_rng(31)
        data = rng.normal(size=(20, 2))
        data[[3, 11], 1] = np.nan
        bc = BayesianCorrelation(data, sigma_lower=0.2, sigma_upper=0.4)
        assert bc.data.n_missing == 2 and bc.data.is_asymmetric.any()
        assert np.isfinite(bc.model.compile_logp()(bc.model.initial_point()))
        bc.fit(method="map", progressbar=False)
        mean, _ = bc.inferred_values()
        assert mean.shape == data.shape and np.isfinite(mean).all()

    def test_summarize_alias(self):
        assert BayesianCorrelation.summarize is BayesianCorrelation.summarise

    def test_correlation_summary(self, map_observed):
        df = map_observed.correlation_summary()
        assert list(df.index) == ["a~b"]
        assert df.loc["a~b", "sd"] == 0.0
        assert df.loc["a~b", "mean"] == pytest.approx(map_observed.correlation()[0])
        assert np.isnan(df.loc["a~b", "bf10"])  # degenerate single draw
        assert np.isnan(df.loc["a~b", "bf10_lower"])
        assert np.isnan(df.loc["a~b", "log10_bf10_extrapolated"])
        df2 = map_observed.correlation_summary(names=["u", "v"], ci_kind="eti", ci_prob=0.94)
        assert list(df2.index) == ["u~v"]
        assert "eti_3%" in df2.columns

    def test_correlation_and_bayes_factor(self, map_observed):
        s = map_observed.correlation()
        assert s.shape == (1,)
        np.testing.assert_allclose(map_observed.correlation(1, 0), s)
        assert np.isnan(map_observed.bayes_factor())
        assert np.isnan(map_observed.bayes_factor(method="kde"))
        res = map_observed.bayes_factor(details=True)
        assert all(np.isnan(v) for v in res)
        with pytest.raises(ValueError, match="method must be"):
            map_observed.bayes_factor(method="bogus")

    def test_prob_outside_rope(self, map_observed):
        r = float(map_observed.correlation()[0])
        assert map_observed.prob_outside_rope(rope=abs(r) / 2) == 1.0
        assert map_observed.prob_outside_rope(rope=(1 + abs(r)) / 2) == 0.0
        with pytest.raises(ValueError, match="holds every correlation"):
            map_observed.prob_outside_rope(rope=1.0)
        assert map_observed.prob_outside_rope(0, 1, rope=0.01, ref_val=r) == 0.0
        with pytest.raises(ValueError, match="rope must be a positive number"):
            map_observed.prob_outside_rope(rope=-0.1)
        with pytest.raises(TypeError):
            map_observed.prob_outside_rope()  # no default threshold
        df = map_observed.correlation_summary(rope=abs(r) / 2, bf_method="kde")
        assert df.loc["a~b", "prob_outside_rope"] == 1.0
        assert "prob_outside_rope" not in map_observed.correlation_summary().columns

    def test_inferred_values_observed(self, map_observed, xy):
        mean, sd = map_observed.inferred_values()
        np.testing.assert_array_equal(mean, xy)
        np.testing.assert_array_equal(sd, 0.0)
        assert mean is not map_observed.data.values

    def test_data_summary_raises_for_observed(self, map_observed):
        with pytest.raises(ValueError, match="no latent values"):
            map_observed.data_summary(printout=False)

    def test_latent_fit(self, map_latent, xy):
        post = map_latent.trace["posterior"]
        assert "vals" in post.data_vars
        assert post["vals"].dims == ("chain", "draw", "point", "feature")
        mean, sd = map_latent.inferred_values()
        assert mean.shape == xy.shape and sd.shape == xy.shape
        # MAP of the true values shrinks slightly towards the data: close to it.
        np.testing.assert_allclose(mean, xy, atol=0.6)
        np.testing.assert_array_equal(sd, 0.0)

    def test_data_summary_latent(self, map_latent):
        df = map_latent.data_summary(printout=False)
        assert len(df) == 2 * N
        assert "vals[0, a]" in df.index

    def test_fit_summarise_flag(self, map_latent, capsys):
        out = map_latent.fit(method="map", progressbar=False, summarise=True)
        assert isinstance(out, tuple) and len(out) == 2
        idata, summary = out
        assert isinstance(idata, xr.DataTree)
        assert isinstance(summary, pd.DataFrame)
        assert map_latent.summary is summary
        assert "chol_corr" in capsys.readouterr().out

    def test_refit_resets_summary(self, map_observed):
        map_observed.summarise(printout=False)
        assert map_observed.summary is not None
        map_observed.fit(method="map", progressbar=False)
        assert map_observed.summary is None

    def test_steps_deprecated(self, xy):
        bc = BayesianCorrelation(xy)
        with pytest.warns(DeprecationWarning, match="steps= is deprecated"):
            bc.fit(method="map", progressbar=False, steps=5)
        assert bc.fit_kwargs["draws"] == 5


# -------------------------------------------------------------- fit arguments
def _missing_xy():
    rng = np.random.default_rng(37)
    data = rng.multivariate_normal([1.0, -2.0], [[1.0, 0.7], [0.7, 2.0]], size=25)
    data[[2, 7, 19], 1] = np.nan
    data[11, 0] = np.nan
    return data


def _fake_trace(values, names, *, n_chain=2, n_draw=60, seed=0, drop=()):
    """A posterior with distinct parameters per draw, as a sampler returns it.

    The missing values are NaN, which is what the model computes for entries that are
    integrated out.
    """
    rng = np.random.default_rng(seed)
    n, d = values.shape
    a = rng.normal(size=(n_chain, n_draw, d, d))
    post = xr.Dataset(
        {
            "mu": (("chain", "draw", "feature"), rng.normal(size=(n_chain, n_draw, d))),
            "cov": (
                ("chain", "draw", "feature", "feature2"),
                a @ np.swapaxes(a, -1, -2) + np.eye(d),
            ),
            "vals": (
                ("chain", "draw", "point", "feature"),
                np.broadcast_to(values, (n_chain, n_draw, n, d)).copy(),
            ),
        },
        coords={"feature": names, "feature2": names, "point": np.arange(n)},
    )
    return xr.DataTree.from_dict({"posterior": post.drop_vars(list(drop))})


class TestImputationAfterFit:
    """fit_model draws the integrated-out values; a failure never costs the fit."""

    NAMES = ["a", "b"]

    def _patch_run(self, monkeypatch, values, **kwargs):
        calls = []

        def fake_run(model, **options):
            calls.append(options)
            return _fake_trace(values, self.NAMES, **kwargs), None

        monkeypatch.setattr(pbc.inference, "_run", fake_run)
        return calls

    def test_fit_model_draws_the_values(self, monkeypatch):
        values = _missing_xy()
        miss = np.isnan(values)
        data = CorrelationData(values, names=self.NAMES)
        model, info = pbc.build_model(data)
        self._patch_run(monkeypatch, values)
        results = {}
        for key, seed in (("a", 4), ("b", 4), ("c", 5)):
            idata, extra = pbc.fit_model(model, random_seed=seed)
            assert extra is None
            vals = idata["posterior"]["vals"]
            assert vals.attrs["integrated_out_values"] == "conditional_draw"
            sd = vals.std(("chain", "draw")).to_numpy()
            assert np.all(sd[miss] > 0) and np.all(sd[~miss] < 1e-12)
            results[key] = vals.to_numpy()
        np.testing.assert_array_equal(results["a"], results["b"])  # reproducible
        assert not np.array_equal(results["a"], results["c"])
        # The draws do not reuse the random stream of the sampler's seed.
        direct = _fake_trace(values, self.NAMES)
        pbc.impute_missing(direct, data, info, random_seed=4)
        assert not np.array_equal(direct["posterior"]["vals"].to_numpy(), results["a"])
        # The trace says which entries were integrated out, whichever algorithm ran.
        np.testing.assert_array_equal(idata["constant_data"]["integrated_out"].to_numpy(), miss)
        # impute=False leaves the entries empty; the trace alone is enough to fill them.
        idata, _ = pbc.fit_model(model, random_seed=4, impute=False)
        vals = idata["posterior"]["vals"]
        assert vals.attrs["integrated_out_values"] == "not_imputed"
        assert np.isnan(vals.to_numpy()[..., miss]).all()
        with pytest.warns(UserWarning, match=r"no posterior draws.*fitted with impute=False"):
            reported = pbc.model._reported_vals(idata["posterior"], data, info)
        assert np.isfinite(reported.to_numpy()).all()
        np.testing.assert_array_equal(idata["constant_data"]["integrated_out"].to_numpy(), miss)
        pbc.impute_missing(idata, random_seed=pbc.inference._imputation_rng(4))
        np.testing.assert_array_equal(idata["posterior"]["vals"].to_numpy(), results["a"])
        # A point estimate gets the conditional mean.
        idata, _ = pbc.fit_model(model, method="map")
        vals = idata["posterior"]["vals"]
        assert vals.attrs["integrated_out_values"] == "conditional_mean"
        assert np.isfinite(vals.to_numpy()).all()

    def test_imputation_seeds(self):
        from pybaycor.inference import _imputation_rng

        def first(seed):
            return _imputation_rng(seed).normal(size=3)

        np.testing.assert_array_equal(first(7), first(7))
        np.testing.assert_array_equal(first([1, 2]), first(np.array([1, 2])))
        assert not np.array_equal(first(7), np.random.default_rng(7).normal(size=3))
        assert not np.array_equal(first(7), first(8))
        assert not np.array_equal(first([1, 2]), first([2, 1]))
        generator = np.random.default_rng(3)
        assert _imputation_rng(generator) is generator
        assert np.isfinite(first(None)).all()
        assert np.isfinite(first(np.random.RandomState(1))).all()
        assert np.isfinite(first(np.random.SeedSequence(1))).all()

    def test_models_from_elsewhere_are_left_alone(self, monkeypatch):
        import pymc as pm

        values = _missing_xy()
        self._patch_run(monkeypatch, values)
        with pm.Model() as other:
            pm.Normal("x")
        idata, _ = pbc.fit_model(other, random_seed=1)
        assert "integrated_out_values" not in idata["posterior"]["vals"].attrs
        assert np.isnan(idata["posterior"]["vals"].to_numpy()[..., 2, 1]).all()
        assert "constant_data" not in idata.children

    def test_replaced_values_are_used(self, monkeypatch):
        # null_pvalue() swaps data sets into one model: the draws follow the swap.
        values = _missing_xy()
        data = CorrelationData(values, names=self.NAMES)
        model, info = pbc.build_model(data, mutable_values=True)
        moved = CorrelationData(values + 100.0, names=self.NAMES)
        pbc.model.set_model_values(model, info, moved)
        self._patch_run(monkeypatch, values + 100.0)
        idata, _ = pbc.fit_model(model, random_seed=2)
        expected = _fake_trace(values + 100.0, self.NAMES)
        pbc.impute_missing(expected, moved, info, random_seed=pbc.inference._imputation_rng(2))
        np.testing.assert_array_equal(
            idata["posterior"]["vals"].to_numpy(), expected["posterior"]["vals"].to_numpy()
        )

    def test_fit_keeps_the_trace_when_variables_are_missing(self, monkeypatch):
        # fit(var_names=[...]) without mu or cov: the values cannot be drawn. The fit
        # is kept and the trace says what "vals" holds.
        values = _missing_xy()
        bc = BayesianCorrelation(values, names=self.NAMES)
        calls = self._patch_run(monkeypatch, values, drop=("cov",))
        with pytest.warns(UserWarning, match=r"could not be drawn afterwards.*lacks \['cov'\]"):
            out = bc.fit(var_names=["mu", "vals"], random_seed=1)
        assert calls[0]["var_names"] == ["mu", "vals"]
        assert out is bc.trace and bc.fitted and bc._require_fit() is out
        miss = np.isnan(values)
        assert out["posterior"]["vals"].attrs["integrated_out_values"] == "failed"
        assert np.isnan(out["posterior"]["vals"].to_numpy()[..., miss]).all()
        assert bc.fit_kwargs["draws"] == 1000
        with pytest.warns(UserWarning, match="could not be drawn here"):
            mean, _ = bc.inferred_values()
        assert np.isfinite(mean[~miss]).all() and np.isnan(mean[miss]).all()
        # Without "vals" in the trace there is nothing to draw and nothing to say.
        self._patch_run(monkeypatch, values, drop=("cov", "vals"))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            bc.fit(var_names=["mu"], random_seed=1)
        assert bc.fitted

    def test_fit_survives_a_failing_imputation(self, monkeypatch):
        values = _missing_xy()
        miss = np.isnan(values)
        bc = BayesianCorrelation(values, names=self.NAMES)
        self._patch_run(monkeypatch, values)

        def failing(*args, **kwargs):
            raise np.linalg.LinAlgError("Matrix is not positive definite")

        monkeypatch.setattr(pbc.inference, "_impute", failing)
        with pytest.warns(UserWarning, match="LinAlgError: Matrix is not positive definite"):
            out = bc.fit(random_seed=1)
        assert out is bc.trace and bc.fitted
        assert "fitted" in repr(bc) and "not fitted" not in repr(bc)
        vals = out["posterior"]["vals"]
        assert vals.attrs["integrated_out_values"] == "failed"
        assert np.isnan(vals.to_numpy()[..., miss]).all()
        # The readers of "vals" draw the values on the fly, and say so.
        with pytest.warns(
            UserWarning,
            match="has no posterior draws of the 4 missing values.*drawing them failed",
        ):
            mean, sd = bc.inferred_values()
        assert np.all(sd[miss] > 0.3) and np.all(sd[~miss] < 1e-12)
        np.testing.assert_allclose(mean[~miss], values[~miss])
        with pytest.warns(UserWarning, match="has no posterior draws"):
            summary = bc.data_summary(printout=False)
        assert len(summary) == values.size
        assert summary.loc["vals[2, b]", "sd"] > 0.3
        import matplotlib.pyplot as plt

        with pytest.warns(UserWarning, match="has no posterior draws"):
            fig = bc.plot_data()
        plt.close(fig)
        assert np.isnan(vals.to_numpy()[..., miss]).all()  # the trace is untouched
        # The trace has what impute_missing needs once the cause is removed.
        monkeypatch.undo()
        pbc.impute_missing(out, random_seed=3)
        assert out["posterior"]["vals"].attrs["integrated_out_values"] == "conditional_draw"
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            _, sd = bc.inferred_values()
        assert np.all(sd[miss] > 0.3)

    def test_fit_survives_a_trace_of_another_shape(self, monkeypatch):
        # A back-end that returns "vals" without the dimensions of the model, or a
        # trace to which the mask cannot be added: a warning, never a lost fit.
        values = _missing_xy()
        miss = np.isnan(values)
        bc = BayesianCorrelation(values, names=self.NAMES)

        def fake_run(model, **options):
            tree = _fake_trace(values, self.NAMES)
            post = tree["posterior"].to_dataset()
            post = post.rename({"point": "vals_dim_0"})
            return xr.DataTree.from_dict({"posterior": post}), None

        monkeypatch.setattr(pbc.inference, "_run", fake_run)
        with pytest.warns(UserWarning, match=r"could not be drawn afterwards.*needs \['point'"):
            out = bc.fit(random_seed=1)
        assert bc.fitted and out is bc.trace
        vals = out["posterior"]["vals"]
        assert vals.attrs["integrated_out_values"] == "failed"
        assert np.isnan(vals.to_numpy()[..., miss]).all()

        self._patch_run(monkeypatch, values)

        def failing_store(*args, **kwargs):
            raise ValueError("cannot add the mask")

        monkeypatch.setattr(pbc.inference, "_store_mask", failing_store)
        with pytest.warns(UserWarning, match="could not be drawn afterwards.*cannot add the mask"):
            out = bc.fit(random_seed=1)
        assert bc.fitted
        assert out["posterior"]["vals"].attrs["integrated_out_values"] == "failed"

    def test_impute_false_never_reports_a_failed_draw(self, monkeypatch):
        # With impute=False nothing is drawn. If the mask cannot be stored, that is
        # what the warning says, and the trace is marked "not_imputed", not "failed".
        values = _missing_xy()
        miss = np.isnan(values)
        data = CorrelationData(values, names=self.NAMES)
        model, info = pbc.build_model(data)
        self._patch_run(monkeypatch, values)

        def failing_store(*args, **kwargs):
            raise ValueError("cannot add the mask")

        monkeypatch.setattr(pbc.inference, "_store_mask", failing_store)
        with pytest.warns(UserWarning) as record:
            idata, _ = pbc.fit_model(model, random_seed=1, impute=False)
        messages = [str(w.message) for w in record]
        assert len(messages) == 1
        assert "could not be stored in the trace (ValueError: cannot add the mask)" in messages[0]
        assert "could not be drawn" not in messages[0]
        vals = idata["posterior"]["vals"]
        assert vals.attrs["integrated_out_values"] == "not_imputed"
        assert np.isnan(vals.to_numpy()[..., miss]).all()
        assert "constant_data" not in idata.children
        # As the message says, the data and the description of the model fill it in.
        pbc.impute_missing(idata, data, info, random_seed=1)
        assert idata["posterior"]["vals"].attrs["integrated_out_values"] == "conditional_draw"

    def test_replaced_mask_is_detected_after_the_fit(self, monkeypatch):
        # The stored mask is a record that pymc.set_data can overwrite. A mask of zeros
        # on a model that integrates entries out must not pass for "nothing to draw".
        import pymc as pm

        values = _missing_xy()
        miss = np.isnan(values)
        data = CorrelationData(values, names=self.NAMES)
        model, info = pbc.build_model(data)
        with model:
            pm.set_data({"integrated_out": np.zeros(values.shape, dtype="int32")})
        self._patch_run(monkeypatch, values)
        # The message counts the entries that are empty in the trace, not those of the
        # replaced mask (none).
        with pytest.warns(
            UserWarning,
            match=f"the {int(miss.sum())} missing values that were integrated out could not "
            "be drawn afterwards.*is not that of the model",
        ):
            idata, _ = pbc.fit_model(model, random_seed=1)
        vals = idata["posterior"]["vals"]
        assert vals.attrs["integrated_out_values"] == "failed"
        assert np.isnan(vals.to_numpy()[..., miss]).all()
        pbc.impute_missing(idata, data, info, random_seed=1)
        assert np.isfinite(idata["posterior"]["vals"].to_numpy()).all()
        # With impute=False nothing is drawn, and the trace is still marked as holding
        # NaN although the mask of the model says that nothing was integrated out.
        idata, _ = pbc.fit_model(model, random_seed=1, impute=False)
        vals = idata["posterior"]["vals"]
        assert vals.attrs["integrated_out_values"] == "not_imputed"
        assert np.isnan(vals.to_numpy()[..., miss]).all()

    def test_mask_that_marks_observed_entries_does_not_overwrite_them(self, monkeypatch):
        # A replaced mask can also mark too much. Straight after a fit every
        # integrated-out entry is NaN, so a marked entry with a value is an observed
        # one, and drawing it would silently replace exact data.
        import pymc as pm

        values = _missing_xy()
        miss = np.isnan(values)
        data = CorrelationData(values, names=self.NAMES)
        model, info = pbc.build_model(data)
        wrong = miss.astype("int32")
        assert not miss[3, 0]
        wrong[3, 0] = 1
        with model:
            pm.set_data({"integrated_out": wrong})
        self._patch_run(monkeypatch, values)
        with pytest.warns(
            UserWarning,
            match=f"the {int(miss.sum())} missing values.*could not be drawn afterwards.*"
            "marks 1 entries of 'vals' that hold a value",
        ):
            idata, _ = pbc.fit_model(model, random_seed=1)
        vals = idata["posterior"]["vals"]
        assert vals.attrs["integrated_out_values"] == "failed"
        got = vals.transpose("chain", "draw", "point", "feature").to_numpy()
        np.testing.assert_array_equal(
            got[..., ~miss], np.broadcast_to(values[~miss], got[..., ~miss].shape)
        )
        assert np.isnan(got[..., miss]).all()
        # The data and the description of the model identify the entries.
        pbc.impute_missing(idata, data, info, random_seed=1, force=True)
        got = idata["posterior"]["vals"].transpose("chain", "draw", "point", "feature").to_numpy()
        assert np.isfinite(got).all()
        np.testing.assert_array_equal(got[..., 3, 0], values[3, 0])

    @pytest.mark.parametrize("error", [KeyError, IndexError, TypeError, AttributeError])
    def test_programming_errors_in_the_imputation_are_not_swallowed(self, monkeypatch, error):
        # Only numerical failures are turned into a warning: a bug must fail loudly, or
        # every fit would quietly come back without its imputed values.
        values = _missing_xy()
        bc = BayesianCorrelation(values, names=self.NAMES)
        self._patch_run(monkeypatch, values)

        def broken(*args, **kwargs):
            raise error("a bug")

        monkeypatch.setattr(pbc.inference, "_impute", broken)
        with pytest.raises(error, match="a bug"):
            bc.fit(random_seed=1)
        assert not bc.fitted

    @pytest.mark.parametrize("error", [ValueError, np.linalg.LinAlgError, MemoryError])
    def test_numerical_errors_in_the_imputation_keep_the_fit(self, monkeypatch, error):
        values = _missing_xy()
        bc = BayesianCorrelation(values, names=self.NAMES)
        self._patch_run(monkeypatch, values)

        def failing(*args, **kwargs):
            raise error("no luck")

        monkeypatch.setattr(pbc.inference, "_impute", failing)
        with pytest.warns(UserWarning, match=f"could not be drawn afterwards.*{error.__name__}"):
            bc.fit(random_seed=1)
        assert bc.fitted

    def test_copies_of_the_model_are_imputed_too(self, monkeypatch):
        # The model itself says that it integrates entries out, so a copy, a pickle
        # round trip and the models made by pymc.do and pymc.observe get their draws,
        # which a registry keyed on the model object could not give them.
        import copy

        import cloudpickle
        import pymc as pm

        values = _missing_xy()
        miss = np.isnan(values)
        data = CorrelationData(values, names=self.NAMES)
        model, _ = pbc.build_model(data)
        self._patch_run(monkeypatch, values)
        reference, _ = pbc.fit_model(model, random_seed=4)
        expected = reference["posterior"]["vals"].to_numpy()
        assert np.isfinite(expected).all()
        others = {
            "copy": model.copy(),
            "deepcopy": copy.deepcopy(model),
            "pickle": cloudpickle.loads(cloudpickle.dumps(model)),
            "do": pm.do(model, {"mu_z": np.zeros(2)}),
            "observe": pm.observe(model, {"mu_z": np.zeros(2)}),
        }
        for name, other in others.items():
            assert other is not model, name
            idata, _ = pbc.fit_model(other, random_seed=4)
            vals = idata["posterior"]["vals"]
            assert vals.attrs["integrated_out_values"] == "conditional_draw", name
            np.testing.assert_array_equal(vals.to_numpy(), expected, err_msg=name)
            np.testing.assert_array_equal(
                idata["constant_data"]["integrated_out"].to_numpy(), miss, err_msg=name
            )

    def test_trace_of_pybaycor_03_is_read_as_it_is(self):
        # A trace in which the missing values were sampled (pybaycor 0.3) given to an
        # object whose model integrates them out: the values are draws already, and
        # nothing replaces them or warns.
        import matplotlib.pyplot as plt

        values = _missing_xy()
        miss = np.isnan(values)
        bc = BayesianCorrelation(values, names=self.NAMES)
        assert bc.info.n_marginalised == 4
        idata = _fake_trace(values, self.NAMES)
        rng = np.random.default_rng(5)
        post = idata["posterior"].to_dataset()
        sampled = post["vals"].to_numpy().copy()
        sampled[..., miss] = rng.normal(size=(*sampled.shape[:2], int(miss.sum())))
        post["vals"] = post["vals"].copy(data=sampled)
        bc.trace = xr.DataTree.from_dict({"posterior": post})
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            mean, sd = bc.inferred_values()
            summary = bc.data_summary(printout=False)
            plt.close(bc.plot_data())
            assert pbc.impute_missing(bc.trace, random_seed=1) is bc.trace
        np.testing.assert_allclose(mean, sampled.mean(axis=(0, 1)))
        np.testing.assert_allclose(sd, sampled.std(axis=(0, 1)))
        assert len(summary) == values.size
        np.testing.assert_array_equal(bc.trace["posterior"]["vals"].to_numpy(), sampled)

    def test_plot_data_draws_values_and_ellipses_from_separate_streams(self, monkeypatch):
        # The values drawn for the plot must not consume the random numbers that choose
        # the extra ellipses: the ellipses are those of the seed alone, and the values
        # are the ones that inferred_values() reports, whatever the seed.
        import matplotlib.pyplot as plt

        import pybaycor.plotting as plotting
        from pybaycor.model import _conditional_values, _integrated_out

        values = _missing_xy()
        data = CorrelationData(values, names=self.NAMES)
        _, info = pbc.build_model(data)
        idata = _fake_trace(values, self.NAMES)  # as sampled: the missing values are NaN
        post = idata["posterior"]
        drawn, summaries = [], []
        original_reported, original_panel = plotting._reported_vals, plotting._draw_panel

        def recording_reported(*args, **kwargs):
            drawn.append(original_reported(*args, **kwargs))
            return drawn[-1]

        def recording_panel(ax, panel_data, summ, *args, **kwargs):
            summaries.append(summ)
            return original_panel(ax, panel_data, summ, *args, **kwargs)

        monkeypatch.setattr(plotting, "_reported_vals", recording_reported)
        monkeypatch.setattr(plotting, "_draw_panel", recording_panel)
        with pytest.warns(UserWarning, match="has no posterior draws"):
            fig = plotting.plot_data(data, idata, info, n_ellipses=5, random_seed=0)
        plt.close(fig)
        mu = post["mu"].stack(sample=("chain", "draw")).transpose("sample", ...).to_numpy()
        picks = np.sort(np.random.default_rng(0).choice(len(mu), size=5, replace=False))
        np.testing.assert_array_equal(summaries[0].mu_draws, mu[picks])
        with pytest.warns(UserWarning, match="has no posterior draws"):
            expected = original_reported(post, data, info)
        np.testing.assert_array_equal(drawn[0].to_numpy(), expected.to_numpy())
        mask = _integrated_out(data, info)
        same_stream = _conditional_values(
            post, mask, robust=False, rng=np.random.default_rng(0), draw=True
        )
        assert not np.array_equal(drawn[0].to_numpy(), same_stream.to_numpy())
        # A generator passed in is not advanced by the draws of the values, and two
        # calls with one generator show the same values.
        generator = np.random.default_rng(123)
        state = generator.bit_generator.state
        for _ in range(2):
            with pytest.warns(UserWarning, match="has no posterior draws"):
                fig = plotting.plot_data(data, idata, info, random_seed=generator)
            plt.close(fig)
            np.testing.assert_array_equal(drawn[-1].to_numpy(), expected.to_numpy())
        assert generator.bit_generator.state == state


class TestSummaryDefaults:
    def test_correlation_summary_follows_arviz_rcparams(self, map_latent):
        import arviz as az

        df = map_latent.correlation_summary()
        prob = float(az.rcParams["stats.ci_prob"])
        kind = str(az.rcParams["stats.ci_kind"])
        assert f"{kind}_{100 * (1 - prob) / 2:g}%" in df.columns
        with az.rc_context({"stats.ci_prob": 0.5, "stats.ci_kind": "hdi"}):
            df = map_latent.correlation_summary()
        assert {"hdi_25%", "hdi_75%"} <= set(df.columns)


class TestPlots:
    """Smoke tests of the plotting entry points on the cheap MAP fits."""

    @pytest.fixture(autouse=True)
    def _agg(self):
        import matplotlib

        matplotlib.use("Agg")

    def test_plot_data_colour_kwargs(self, map_latent):
        import matplotlib.pyplot as plt

        fig = map_latent.plot_data(color="red", s=10)
        assert fig is not None
        plt.close(fig)
        fig = map_latent.plot_data(facecolors="none", edgecolors="k", n_ellipses=0)
        plt.close(fig)

    def test_plot_corner_and_trace(self, map_latent):
        import matplotlib.pyplot as plt

        plt.close(map_latent.plot_corner())
        plt.close(map_latent.plot_trace(var_names=["mu"]))


class TestFitArguments:
    def test_invalid_method(self, xy):
        with pytest.raises(ValueError, match="method must be one of"):
            BayesianCorrelation(xy).fit(method="bogus")

    def test_invalid_nuts_sampler(self, xy):
        with pytest.raises(ValueError, match="nuts_sampler must be one of"):
            BayesianCorrelation(xy).fit(nuts_sampler="stan")

    @pytest.mark.parametrize(
        ("sampler", "extra"), [("nutpie", "nutpie"), ("numpyro", "jax"), ("blackjax", "blackjax")]
    )
    def test_missing_sampler_raises_import_error(self, xy, monkeypatch, sampler, extra):
        monkeypatch.setattr(pbc.inference, "_importable", lambda name: False)
        with pytest.raises(
            ImportError, match=rf"nuts_sampler='{sampler}' requires.*pybaycor\[{extra}\]"
        ):
            BayesianCorrelation(xy).fit(nuts_sampler=sampler)

    def test_missing_pathfinder_raises_import_error(self, xy, monkeypatch):
        monkeypatch.setattr(pbc.inference, "_importable", lambda name: False)
        with pytest.raises(ImportError, match="pymc-extras"):
            BayesianCorrelation(xy).fit(method="pathfinder")

    def test_pathfinder_post_processing_follows_the_model(self, xy, monkeypatch):
        # pymc-extras cannot put a deterministic that depends on no free variable into
        # a trace with its vectorised post-processing, so fit_model asks for the
        # draw-by-draw one for a model that has such a variable, and only then.
        from pybaycor.inference import _has_constant_deterministic

        missing = xy.copy()
        missing[3, 1] = np.nan
        sigma = np.full(xy.shape, 0.2)
        models = {
            # The missing value is integrated out: "vals" is a constant with a NaN.
            "marginal": (pbc.build_model(CorrelationData(missing))[0], True),
            # Sampled, it makes "vals" depend on a free variable.
            "sampled": (
                pbc.build_model(CorrelationData(missing), marginalise_missing=False)[0],
                False,
            ),
            "latent": (pbc.build_model(CorrelationData(xy, sigma=sigma))[0], False),
            # The correlation matrix of the null model is an identity matrix.
            "independent": (
                pbc.build_model(CorrelationData(xy, sigma=sigma), independent=True)[0],
                True,
            ),
        }
        for name, (model, expected) in models.items():
            assert _has_constant_deterministic(model) is expected, name

        calls = []

        class FakeExtras:
            @staticmethod
            def fit(**kwargs):
                calls.append(kwargs)
                return "trace"

        monkeypatch.setattr(pbc.inference, "_importable", lambda name: True)
        monkeypatch.setitem(sys.modules, "pymc_extras", FakeExtras)
        monkeypatch.setattr(pbc.inference, "_impute_after_fit", lambda *args, **kwargs: None)
        for name, (model, expected) in models.items():
            calls.clear()
            pbc.fit_model(model, method="pathfinder", progressbar=False)
            assert calls[0].get("vectorize_postprocessing", "unset") == (
                False if expected else "unset"
            ), name
            # What the caller passes is kept.
            calls.clear()
            pbc.fit_model(
                model, method="pathfinder", progressbar=False, vectorize_postprocessing=True
            )
            assert calls[0]["vectorize_postprocessing"] is True, name

    def test_fit_model_rejects_bad_method(self, xy):
        bc = BayesianCorrelation(xy)
        with pytest.raises(ValueError):
            pbc.fit_model(bc.model, method="bogus")


# ------------------------------------------------------------- legacy classes
class TestLegacyClasses:
    def test_robust(self, xy):
        bc = RobustBayesianCorrelation(xy)
        assert isinstance(bc, BayesianCorrelation)
        assert bc.robust
        assert "nu" in bc.model.named_vars
        assert RobustBayesianCorrelation(x=xy[:, 0], y=xy[:, 1]).names == ["x", "y"]

    def test_hierarchical_requires_sigma(self, xy):
        with pytest.raises(TypeError):
            HierarchicalBayesianCorrelation(xy)
        with pytest.raises(ValueError, match="sigma is required"):
            HierarchicalBayesianCorrelation(xy, None)

    def test_hierarchical_rejects_nonpositive_sigma(self, xy):
        with pytest.raises(ValueError, match="Uncertainties must be positive real numbers!"):
            HierarchicalBayesianCorrelation(xy, 0.0)
        sig = np.full(xy.shape, 0.2)
        sig[0, 0] = -1.0
        with pytest.raises(ValueError, match="positive real numbers"):
            HierarchicalBayesianCorrelation(xy, sig)

    def test_hierarchical(self, xy):
        bc = HierarchicalBayesianCorrelation(xy, 0.2, names=["a", "b"])
        assert not bc.robust
        assert bc.info.case == "latent"
        assert bc.data.has_uncertainties
        np.testing.assert_array_equal(bc.data.sigma, 0.2)

    def test_hierarchical_tuple_sigma_is_per_variable(self, xy):
        bc = HierarchicalBayesianCorrelation(xy, (0.1, 0.3))
        assert not bc.data.is_asymmetric.any()
        np.testing.assert_array_equal(bc.data.sigma[:, 1], 0.3)

    def test_hierarchical_asymmetric_keywords(self, xy):
        bc = HierarchicalBayesianCorrelation(xy, None, sigma_lower=0.1, sigma_upper=0.3)
        assert bc.data.is_asymmetric.all()

    def test_hierarchical_robust(self, xy):
        bc = HierarchicalRobustBayesianCorrelation(xy, 0.2)
        assert bc.robust
        assert bc.info.case == "latent"
        assert "nu" in bc.model.named_vars
        with pytest.raises(ValueError, match="positive real numbers"):
            HierarchicalRobustBayesianCorrelation(xy, -0.2)


# ------------------------------------------------------------------- package
class TestBlackjaxWorkaround:
    def test_context_restores_window_adaptation(self):
        blackjax = pytest.importorskip("blackjax")
        from pybaycor.inference import _blackjax_progress_bar_workaround

        original = blackjax.window_adaptation
        with _blackjax_progress_bar_workaround():
            assert blackjax.window_adaptation is not original
        assert blackjax.window_adaptation is original

    def test_unrelated_errors_are_not_wrapped(self):
        from pybaycor.inference import _raised_inside_blackjax_wrapper

        try:
            raise ValueError("plain")
        except ValueError as err:
            assert not _raised_inside_blackjax_wrapper(err)


class TestPackage:
    def test_legacy_submodule_attribute(self):
        import pybaycor

        with pytest.warns(DeprecationWarning, match="pybaycor.pybaycor is deprecated"):
            sys.modules.pop("pybaycor.pybaycor", None)
            legacy = pybaycor.pybaycor
        assert legacy.BayesianCorrelation is BayesianCorrelation
        with pytest.raises(AttributeError):
            pybaycor.no_such_attribute  # noqa: B018

    def test_version(self):
        assert isinstance(pbc.__version__, str)
        assert pbc.__version__[0].isdigit()

    def test_all_exports(self):
        for name in pbc.__all__:
            assert hasattr(pbc, name), name

    def test_available_nuts_samplers(self):
        avail = pbc.available_nuts_samplers()
        assert avail[0] == "pymc"
        assert set(avail) <= set(pbc.inference.NUTS_SAMPLERS)

    def test_available_nuts_samplers_minimal(self, monkeypatch):
        monkeypatch.setattr(pbc.inference, "_importable", lambda name: False)
        assert pbc.available_nuts_samplers() == ["pymc"]

    def test_deprecated_module(self):
        sys.modules.pop("pybaycor.pybaycor", None)
        with pytest.warns(DeprecationWarning, match="pybaycor.pybaycor is deprecated"):
            legacy = importlib.import_module("pybaycor.pybaycor")
        assert legacy.BayesianCorrelation is BayesianCorrelation
        assert legacy.RobustBayesianCorrelation is RobustBayesianCorrelation
        assert legacy.HierarchicalBayesianCorrelation is HierarchicalBayesianCorrelation
        assert legacy.HierarchicalRobustBayesianCorrelation is HierarchicalRobustBayesianCorrelation
        assert set(legacy.__all__) == {
            "BayesianCorrelation",
            "RobustBayesianCorrelation",
            "HierarchicalBayesianCorrelation",
            "HierarchicalRobustBayesianCorrelation",
        }


def test_null_pvalue_simulates_asymmetric_noise_on_the_quoted_sides(monkeypatch):
    """The data simulated by ``null_pvalue`` follow the measurement model of the fit.

    The fits are replaced, and the null posterior has a known mean and a negligible
    population scatter, so a simulated value minus the mean is the measurement noise.
    For a quoted ``x (+1.0, -0.1)`` the measurement falls below the true value with
    probability ``1.0 / 1.1`` and scale 1.0, and above it with scale 0.1.
    """
    n, k, n_sim = 500, 2, 4
    s_minus, s_plus = 0.1, 1.0
    values = np.random.default_rng(0).normal(size=(n, k))
    bc = BayesianCorrelation(values, sigma_lower=s_minus, sigma_upper=s_plus)
    mu = np.array([3.0, -2.0])
    dims = ("chain", "draw", "feature")
    null_posterior = xr.DataTree.from_dict(
        {
            "posterior": xr.Dataset(
                {"mu": (dims, mu[None, None]), "chol_stds": (dims, np.full((1, 1, k), 1e-6))}
            )
        }
    )
    bc.trace = null_posterior  # only has to exist: the statistics are replaced below
    simulated: list[np.ndarray] = []

    def fake_build_model(data, **kwargs):
        if kwargs.get("mutable_values"):
            simulated.append(data.values.copy())
        return object(), bc.info

    monkeypatch.setattr(correlation_module, "fit_model", lambda model, **kw: (null_posterior, None))
    monkeypatch.setattr(correlation_module, "build_model", fake_build_model)
    monkeypatch.setattr(
        correlation_module,
        "set_model_values",
        lambda model, info, data: simulated.append(data.values.copy()),
    )
    monkeypatch.setattr(correlation_module, "correlation_samples", lambda *a: np.array([0.3]))

    bc.null_pvalue(n_sim=n_sim, random_seed=3)

    assert len(simulated) == n_sim
    noise = (np.stack(simulated) - mu).ravel()
    assert noise.shape == (n_sim * n * k,)
    # Fraction below the true value: p = s_plus / (s_minus + s_plus) = 0.909, with a
    # standard error sqrt(p (1 - p) / 4000) = 0.0045. The mirrored model gives 0.091.
    p_below = s_plus / (s_minus + s_plus)
    assert np.mean(noise < 0) == pytest.approx(p_below, abs=0.02)
    # Mean of the noise: sqrt(2 / pi) (s_minus - s_plus) = -0.718. Its variance is
    # p s_plus^2 + (1 - p) s_minus^2 - mean^2 = 0.394, so the standard error of the mean
    # of 4000 values is 0.0099. The mirrored model gives +0.718.
    expected_mean = np.sqrt(2.0 / np.pi) * (s_minus - s_plus)
    assert np.mean(noise) == pytest.approx(expected_mean, abs=0.05)


@pytest.mark.parametrize("error_scale", [True, False])
def test_null_pvalue_simulates_with_the_error_scale_of_the_null_model(monkeypatch, error_scale):
    """The synthetic data have the noise of the null draw they come from (issue #37).

    The fits are replaced. The null posterior has two draws, told apart by their means,
    with a negligible population scatter and different error-scale factors, so a
    simulated value minus the mean of its draw is the measurement noise: its standard
    deviation is the quoted uncertainty (0.5) times the factor of that draw and
    variable. Before the fix the factors were ignored and it was 0.5 throughout.
    """
    n, k, n_sim, quoted = 2000, 2, 8, 0.5
    values = np.random.default_rng(0).normal(size=(n, k))
    bc = BayesianCorrelation(values, sigma=quoted, error_scale=error_scale)
    dims = ("chain", "draw", "feature")
    mu = np.array([[0.0, 0.0], [1000.0, 1000.0]])
    factors = np.array([[3.0, 1.0], [0.5, 2.0]])
    variables = {
        "mu": (dims, mu[None]),
        "chol_stds": (dims, np.full((1, 2, k), 1e-6)),
    }
    if error_scale:
        variables["error_scale"] = (dims, factors[None])
    null_posterior = xr.DataTree.from_dict({"posterior": xr.Dataset(variables)})
    bc.trace = null_posterior  # only has to exist: the statistics are replaced below
    simulated: list[CorrelationData] = []

    def fake_build_model(data, **kwargs):
        if kwargs.get("mutable_values"):
            simulated.append(data)
        return object(), bc.info

    monkeypatch.setattr(correlation_module, "fit_model", lambda model, **kw: (null_posterior, None))
    monkeypatch.setattr(correlation_module, "build_model", fake_build_model)
    monkeypatch.setattr(
        correlation_module, "set_model_values", lambda model, info, data: simulated.append(data)
    )
    monkeypatch.setattr(correlation_module, "correlation_samples", lambda *a: np.array([0.3]))

    bc.null_pvalue(n_sim=n_sim, random_seed=3)

    assert len(simulated) == n_sim
    used = set()
    for data in simulated:
        draw = round(float(np.mean(data.values)) / 1000.0)
        used.add(draw)
        noise_sd = (data.values - mu[draw]).std(axis=0)
        expected = quoted * (factors[draw] if error_scale else 1.0)
        # The standard error of a standard deviation of 2000 values is 1.6% of it; the
        # factors differ from each other and from 1 by a factor of two or more.
        np.testing.assert_allclose(noise_sd, expected, rtol=0.08)
        # The synthetic data quote the uncertainties of the input, unscaled, so that
        # their fits infer the factors as the fit of the input did.
        np.testing.assert_array_equal(data.sigma_lower, quoted)
        np.testing.assert_array_equal(data.sigma_upper, quoted)
    assert used == {0, 1}  # each draw is simulated with its own factors


def test_null_pvalue_with_unit_error_scale_simulates_the_data_of_a_fit_without(monkeypatch):
    """Error-scale factors of one give the data sets of a fit without factors.

    This compares two paths of the present code with each other, so it shows that
    the factors enter the simulation only as a multiplier of the uncertainties. It
    does not show that fits without factors are unchanged from earlier versions:
    that is pinned, deviate for deviate against a copy of the original code, by
    ``tests/test_simulate.py::test_null_path_reproduces_the_original_random_stream``.
    """
    n, k = 60, 2
    values = np.random.default_rng(1).normal(size=(n, k))
    dims = ("chain", "draw", "feature")
    base = {"mu": (dims, np.zeros((1, 1, k))), "chol_stds": (dims, np.ones((1, 1, k)))}
    results = {}
    for label, extra in (("plain", {}), ("unit", {"error_scale": (dims, np.ones((1, 1, k)))})):
        bc = BayesianCorrelation(values, sigma=0.3, error_scale=label == "unit")
        null_posterior = xr.DataTree.from_dict({"posterior": xr.Dataset({**base, **extra})})
        bc.trace = null_posterior
        simulated: list[np.ndarray] = []

        def fake_build_model(data, _bc=bc, _simulated=simulated, **kwargs):
            if kwargs.get("mutable_values"):
                _simulated.append(data.values.copy())
            return object(), _bc.info

        monkeypatch.setattr(
            correlation_module, "fit_model", lambda model, _p=null_posterior, **kw: (_p, None)
        )
        monkeypatch.setattr(correlation_module, "build_model", fake_build_model)
        monkeypatch.setattr(
            correlation_module,
            "set_model_values",
            lambda model, info, data, _simulated=simulated: _simulated.append(data.values.copy()),
        )
        monkeypatch.setattr(correlation_module, "correlation_samples", lambda *a: np.array([0.3]))
        bc.null_pvalue(n_sim=3, random_seed=7)
        results[label] = np.stack(simulated)
    # Factors of one give the data of a fit without factors, deviate for deviate.
    np.testing.assert_array_equal(results["plain"], results["unit"])


# ------------------------------------------------------------- detection limits
def test_thresholds_reach_the_data_and_leave_the_model_alone():
    data = make_gaussian_data(N, RHO, seed=2)
    limit = float(np.quantile(data[:, 1], 0.3))
    below = data[:, 1] < limit
    data[below, 1] = limit
    censoring = np.zeros(data.shape, dtype=int)
    censoring[below, 1] = -1
    kwargs = {"sigma": [0.1, 0.2], "censoring": censoring, "names": ["a", "b"]}
    plain = BayesianCorrelation(data, **kwargs)
    bc = BayesianCorrelation(data, detection_limit=[np.nan, limit], saturation_limit=1e3, **kwargs)
    np.testing.assert_array_equal(bc.data.detection_limit[:, 1], limit)
    assert np.isnan(bc.data.detection_limit[:, 0]).all()
    assert (bc.data.saturation_limit == 1e3).all()
    assert bc.data.thresholds_known.all() and not plain.data.thresholds_known.all()
    measured = int((~below).sum())
    text = bc.describe()
    assert f"b: {N} uncertain, {int(below.sum())} upper limits, detection limit known for " in text
    assert f"saturation limit known for {measured} of {measured} measured" in text
    assert "limit known" not in plain.describe()
    # The thresholds are not part of the model: same variables, same log-probability.
    assert bc.info.case == plain.info.case
    assert [rv.name for rv in bc.model.free_RVs] == [rv.name for rv in plain.model.free_RVs]
    point = plain.model.initial_point()
    with pytensor.config.change_flags(mode="FAST_COMPILE"):
        assert bc.model.compile_logp()(point) == plain.model.compile_logp()(point)


def test_a_value_at_its_threshold_leaves_the_fit_as_it_is():
    # A measured value that equals its threshold up to rounding (0.3 against 3 * 0.1)
    # is accepted. It is not replaced by the threshold: the data the model is built
    # from, its standardisation and its log-probability are those without thresholds.
    data = make_gaussian_data(N, RHO, seed=2)
    data[:, 1] = 0.3 + np.abs(data[:, 1])
    data[0, 1] = 0.3
    threshold = 3 * 0.1
    assert threshold > 0.3
    kwargs = {"sigma": [0.1, 0.2], "names": ["a", "b"]}
    plain = BayesianCorrelation(data, **kwargs)
    bc = BayesianCorrelation(data, detection_limit=[np.nan, threshold], **kwargs)
    assert bc.data._at_threshold[0, 1] == -1
    for name in ("values", "sigma_lower", "sigma_upper", "lower", "upper", "censoring"):
        np.testing.assert_array_equal(getattr(bc.data, name), getattr(plain.data, name))
    np.testing.assert_array_equal(bc.transform.loc, plain.transform.loc)
    np.testing.assert_array_equal(bc.transform.scale, plain.transform.scale)
    point = plain.model.initial_point()
    with pytensor.config.change_flags(mode="FAST_COMPILE"):
        assert bc.model.compile_logp()(point) == plain.model.compile_logp()(point)
    # The check, not the fit, uses the threshold: the entry is recorded there.
    bc.trace = posterior_tree([0.0, 1.0], np.eye(2))
    ppc = bc.sample_posterior_predictive(draws=5, random_seed=1)
    assert ppc["observed_data"]["obs"].values[0, 1] == threshold


def test_limits_on_the_true_value_reach_the_data():
    data = make_gaussian_data(N, RHO, seed=2)
    censoring = np.zeros(data.shape, dtype=int)
    censoring[:5, 1] = -1
    sigma = np.full(data.shape, 0.2)
    sigma[:5, 1] = 0.0
    kwargs = {"sigma": sigma, "censoring": censoring, "names": ["a", "b"]}
    with pytest.warns(UserWarning, match="Limits without a measurement uncertainty"):
        plain = BayesianCorrelation(data, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bc = BayesianCorrelation(data, limits_apply_to_true_value=True, **kwargs)
    np.testing.assert_array_equal(bc.data.limits_apply_to_true_value, [True, True])
    assert not bc.data.limits_without_uncertainty.any()
    assert "5 limits on the true value" in bc.describe()
    # A statement about the data, not a change of the model.
    assert [rv.name for rv in bc.model.free_RVs] == [rv.name for rv in plain.model.free_RVs]
    point = plain.model.initial_point()
    with pytensor.config.change_flags(mode="FAST_COMPILE"):
        assert bc.model.compile_logp()(point) == plain.model.compile_logp()(point)
    # Data that are passed on already say it. Saying the same again is accepted,
    # the default written out included; saying something else would be ignored.
    for same in (True, [True, True]):
        again = BayesianCorrelation(bc.data, limits_apply_to_true_value=same)
        np.testing.assert_array_equal(again.data.limits_apply_to_true_value, [True, True])
    assert not BayesianCorrelation(
        plain.data, limits_apply_to_true_value=False
    ).data.limits_apply_to_true_value.any()
    for other, cd in ((False, bc.data), ([True, False], bc.data), (True, plain.data)):
        with pytest.raises(ValueError, match=r"would be ignored.*limits_apply_to_true_value"):
            BayesianCorrelation(cd, limits_apply_to_true_value=other)
    with pytest.raises(ValueError, match=r"would be ignored.*limits_apply_to_true_value"):
        BayesianCorrelation(bc.data, limits_apply_to_true_value=[True, True, True])


def test_thresholds_cannot_be_added_to_existing_data():
    cd = CorrelationData(make_gaussian_data(N, RHO, seed=2))
    with pytest.raises(ValueError, match=r"would be ignored.*detection_limit"):
        BayesianCorrelation(cd, detection_limit=-10.0)
    with pytest.raises(ValueError, match=r"would be ignored.*saturation_limit"):
        BayesianCorrelation(cd, saturation_limit=10.0)
