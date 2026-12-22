"""Unit tests for :class:`pybaycor.data.CorrelationData` and :class:`Standardisation`."""

from __future__ import annotations

import copy
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from pybaycor._simulate import recorded_values
from pybaycor.data import (
    INTERVAL,
    LOWER_LIMIT,
    OBSERVED,
    UPPER_LIMIT,
    CorrelationData,
    Standardisation,
)


@pytest.fixture
def x(rng):
    return rng.normal(size=(12, 3))


@pytest.fixture
def x2(rng):
    return rng.normal(size=(10, 2))


# ------------------------------------------------------------------------- sigma
class TestSigma:
    def test_no_sigma_is_exact(self, x):
        cd = CorrelationData(x)
        assert cd.shape == (12, 3)
        assert cd.n_points == 12
        assert cd.n_dim == 3
        assert cd.is_exact.all()
        assert not cd.is_uncertain.any()
        assert not cd.has_uncertainties
        assert cd.n_exact == 36
        assert cd.n_latent == 0
        np.testing.assert_array_equal(cd.sigma, 0.0)
        np.testing.assert_array_equal(cd.values, x)

    def test_values_are_copied(self, x):
        cd = CorrelationData(x)
        x[0, 0] = 99.0
        assert cd.values[0, 0] != 99.0

    def test_scalar_sigma(self, x):
        cd = CorrelationData(x, sigma=0.5)
        assert cd.sigma_lower.shape == (12, 3)
        np.testing.assert_array_equal(cd.sigma_lower, 0.5)
        np.testing.assert_array_equal(cd.sigma_upper, 0.5)
        assert cd.is_uncertain.all()
        assert not cd.is_asymmetric.any()
        assert cd.has_uncertainties

    def test_per_variable_sigma(self, x):
        cd = CorrelationData(x, sigma=[0.1, 0.0, 0.3])
        np.testing.assert_array_equal(cd.sigma[:, 0], 0.1)
        np.testing.assert_array_equal(cd.sigma[:, 1], 0.0)
        np.testing.assert_array_equal(cd.sigma[:, 2], 0.3)
        assert cd.is_exact[:, 1].all()
        assert cd.is_uncertain[:, [0, 2]].all()
        assert cd.n_exact == 12
        assert cd.n_latent == 24

    def test_full_sigma(self, x, rng):
        sig = rng.uniform(0.1, 1.0, size=x.shape)
        cd = CorrelationData(x, sigma=sig)
        np.testing.assert_array_equal(cd.sigma_lower, sig)
        assert cd.sigma_lower is not sig

    def test_wrong_sigma_length_raises(self, x):
        with pytest.raises(ValueError, match="sigma has length 4"):
            CorrelationData(x, sigma=np.ones(4))

    def test_wrong_sigma_shape_raises(self, x):
        with pytest.raises(ValueError, match="sigma has shape"):
            CorrelationData(x, sigma=np.ones((5, 3)))

    def test_nan_and_zero_sigma_are_exact(self, x):
        sig = np.full(x.shape, 0.2)
        sig[0, 0] = np.nan
        sig[1, 1] = 0.0
        cd = CorrelationData(x, sigma=sig)
        assert cd.is_exact[0, 0]
        assert cd.is_exact[1, 1]
        assert cd.sigma_lower[0, 0] == 0.0
        assert cd.n_exact == 2
        assert cd.is_uncertain.sum() == 34
        assert cd.is_latent.sum() == 34

    def test_negative_sigma_raises(self, x):
        with pytest.raises(ValueError, match="non-negative"):
            CorrelationData(x, sigma=-0.1)

    def test_infinite_sigma_raises(self, x):
        sig = np.full(x.shape, 0.2)
        sig[0, 0] = np.inf
        with pytest.raises(ValueError, match="finite"):
            CorrelationData(x, sigma=sig)

    def test_tuple_sigma_is_asymmetric(self, x):
        lo = np.full(x.shape, 0.1)
        hi = np.full(x.shape, 0.3)
        hi[0, 0] = 0.1  # one symmetric entry
        cd = CorrelationData(x, sigma_lower=lo, sigma_upper=hi)
        np.testing.assert_array_equal(cd.sigma_lower, lo)
        np.testing.assert_array_equal(cd.sigma_upper, hi)
        assert cd.is_asymmetric.sum() == 35
        assert not cd.is_asymmetric[0, 0]
        np.testing.assert_allclose(cd.sigma, 0.5 * (lo + hi))
        assert cd.is_uncertain.all()

    def test_asymmetric_sigma_broadcasts(self, x):
        cd = CorrelationData(x, sigma_lower=0.1, sigma_upper=[0.2, 0.3, 0.4])
        np.testing.assert_array_equal(cd.sigma_lower, 0.1)
        np.testing.assert_array_equal(cd.sigma_upper[:, 2], 0.4)

    def test_tuple_sigma_is_symmetric_per_variable(self, x):
        # A tuple is just a sequence: one symmetric value per variable, never (lo, hi).
        cd = CorrelationData(x, sigma=(0.1, 0.2, 0.3))
        assert not cd.is_asymmetric.any()
        np.testing.assert_array_equal(cd.sigma[:, 2], 0.3)

    def test_asymmetric_requires_both_bounds(self, x):
        with pytest.raises(ValueError, match="given together"):
            CorrelationData(x, sigma_lower=0.1)
        with pytest.raises(ValueError, match="given together"):
            CorrelationData(x, sigma_upper=0.1)

    def test_asymmetric_excludes_symmetric(self, x):
        with pytest.raises(ValueError, match="not both"):
            CorrelationData(x, sigma=0.1, sigma_lower=0.1, sigma_upper=0.2)

    def test_1d_sigma_ambiguous_when_square(self, rng):
        square = rng.normal(size=(3, 3))
        with pytest.raises(ValueError, match="2-D"):
            CorrelationData(square, sigma=[0.1, 1.0, 10.0])
        cd = CorrelationData(square, sigma=np.full((3, 3), 0.1))
        assert cd.is_uncertain.all()

    def test_mixed_zero_positive_asymmetric_raises(self, x):
        lo = np.zeros(x.shape)
        hi = np.full(x.shape, 0.3)
        with pytest.raises(ValueError, match=r"both zero .* or both positive"):
            CorrelationData(x, sigma_lower=lo, sigma_upper=hi)

    def test_tuple_sigma_both_zero_is_exact(self, x):
        lo = np.full(x.shape, 0.2)
        hi = np.full(x.shape, 0.4)
        lo[2, 1] = hi[2, 1] = 0.0
        cd = CorrelationData(x, sigma_lower=lo, sigma_upper=hi)
        assert cd.is_exact[2, 1]
        assert cd.n_exact == 1


# --------------------------------------------------------------------- censoring
class TestCensoring:
    def test_default_observed(self, x):
        cd = CorrelationData(x)
        assert cd.censoring.dtype.kind == "i"
        np.testing.assert_array_equal(cd.censoring, OBSERVED)
        assert cd.is_observed.all()
        assert not cd.has_censoring
        assert cd.n_censored == 0
        np.testing.assert_array_equal(cd.lower, -np.inf)
        np.testing.assert_array_equal(cd.upper, np.inf)

    def test_integer_flags(self, x):
        cens = np.zeros(x.shape, dtype=int)
        cens[0, 0] = -1
        cens[1, 1] = 1
        cd = CorrelationData(x, censoring=cens)
        assert cd.censoring[0, 0] == UPPER_LIMIT
        assert cd.censoring[1, 1] == LOWER_LIMIT
        assert cd.is_upper_limit[0, 0]
        assert cd.is_lower_limit[1, 1]
        assert cd.n_censored == 2
        assert cd.has_censoring
        # Upper limit: the quoted value becomes the upper bound.
        assert cd.upper[0, 0] == x[0, 0]
        assert cd.lower[0, 0] == -np.inf
        # Lower limit: the quoted value becomes the lower bound.
        assert cd.lower[1, 1] == x[1, 1]
        assert cd.upper[1, 1] == np.inf
        # The quoted value is kept for plotting.
        np.testing.assert_array_equal(cd.values, x)

    def test_float_integer_flags(self, x):
        cens = np.zeros(x.shape)
        cens[0, 0] = -1.0
        cens[1, 1] = np.nan  # NaN -> observed
        cd = CorrelationData(x, censoring=cens)
        assert cd.censoring[0, 0] == UPPER_LIMIT
        assert cd.censoring[1, 1] == OBSERVED

    @pytest.mark.parametrize(
        ("flag", "code"),
        [
            ("upper", UPPER_LIMIT),
            ("<", UPPER_LIMIT),
            ("UPPER_LIMIT", UPPER_LIMIT),
            ("left", UPPER_LIMIT),
            ("lower", LOWER_LIMIT),
            (">", LOWER_LIMIT),
            (" Lower ", LOWER_LIMIT),
            ("right", LOWER_LIMIT),
            ("observed", OBSERVED),
            ("none", OBSERVED),
            ("detected", OBSERVED),
            ("0", OBSERVED),
            ("-1", UPPER_LIMIT),
            ("1", LOWER_LIMIT),
        ],
    )
    def test_string_flags(self, x, flag, code):
        cens = np.full(x.shape, "observed", dtype=object)
        cens[3, 2] = flag
        cd = CorrelationData(x, censoring=cens)
        assert cd.censoring[3, 2] == code
        assert cd.censoring.sum() == code

    def test_interval_string_flag(self, x):
        cens = np.full(x.shape, "observed", dtype=object)
        cens[3, 2] = "interval"
        lo = np.full(x.shape, np.nan)
        hi = np.full(x.shape, np.nan)
        lo[3, 2], hi[3, 2] = -1.0, 1.0
        cd = CorrelationData(x, censoring=cens, lower=lo, upper=hi)
        assert cd.censoring[3, 2] == INTERVAL
        assert cd.is_interval[3, 2]

    def test_bool_mask_marks_upper_limits(self, x):
        mask = np.zeros(x.shape, dtype=bool)
        mask[0, 1] = True
        cd = CorrelationData(x, censoring=mask)
        assert cd.censoring[0, 1] == UPPER_LIMIT
        assert cd.n_censored == 1
        assert cd.upper[0, 1] == x[0, 1]

    def test_scalar_flag_applies_everywhere(self, x):
        cd = CorrelationData(x, censoring="upper")
        assert (cd.censoring == UPPER_LIMIT).all()
        assert cd.n_censored == x.size
        np.testing.assert_array_equal(cd.upper, x)

    def test_unknown_flag_raises(self, x):
        cens = np.zeros(x.shape, dtype=object)
        cens[0, 0] = "bogus"
        with pytest.raises(ValueError, match="Unrecognised censoring flag 'bogus'"):
            CorrelationData(x, censoring=cens)

    def test_wrong_censoring_shape_raises(self, x):
        with pytest.raises(ValueError, match="censoring has shape"):
            CorrelationData(x, censoring=np.zeros((3, 3), dtype=int))

    def test_limit_flag_needs_finite_value(self, x):
        xx = x.copy()
        xx[0, 0] = np.nan
        cens = np.zeros(x.shape, dtype=int)
        cens[0, 0] = -1
        with pytest.raises(ValueError, match="finite value"):
            CorrelationData(xx, censoring=cens)

    def test_lower_upper_arrays_imply_censoring(self, x):
        lo = np.full(x.shape, np.nan)
        hi = np.full(x.shape, np.nan)
        hi[0, 0] = 0.5  # upper limit
        lo[1, 1] = -0.5  # lower limit
        lo[2, 2], hi[2, 2] = -1.0, 1.0  # interval
        cd = CorrelationData(x, lower=lo, upper=hi)
        assert cd.censoring[0, 0] == UPPER_LIMIT
        assert cd.censoring[1, 1] == LOWER_LIMIT
        assert cd.censoring[2, 2] == INTERVAL
        assert cd.n_censored == 3
        assert cd.upper[0, 0] == 0.5
        assert cd.lower[1, 1] == -0.5
        assert (cd.lower[2, 2], cd.upper[2, 2]) == (-1.0, 1.0)
        # Everything else stays unbounded and observed.
        assert np.isinf(cd.lower[0, 0]) and np.isinf(cd.upper[1, 1])
        assert cd.is_observed.sum() == x.size - 3

    def test_infinite_bounds_mean_unbounded(self, x):
        lo = np.full(x.shape, -np.inf)
        hi = np.full(x.shape, np.inf)
        cd = CorrelationData(x, lower=lo, upper=hi)
        assert not cd.has_censoring

    def test_flag_and_explicit_bound_combine(self, x):
        # An upper-limit flag plus an explicit bound takes the tighter of the two.
        cens = np.zeros(x.shape, dtype=int)
        cens[0, 0] = -1
        hi = np.full(x.shape, np.nan)
        hi[0, 0] = x[0, 0] - 1.0
        cd = CorrelationData(x, censoring=cens, upper=hi)
        assert cd.upper[0, 0] == x[0, 0] - 1.0
        assert cd.censoring[0, 0] == UPPER_LIMIT

    def test_interval_flag_needs_both_bounds(self, x):
        cens = np.zeros(x.shape, dtype=int)
        cens[0, 0] = 2
        with pytest.raises(ValueError, match="Interval-censored entries need finite"):
            CorrelationData(x, censoring=cens)
        hi = np.full(x.shape, np.nan)
        hi[0, 0] = 1.0
        with pytest.raises(ValueError, match="Interval-censored entries need finite"):
            CorrelationData(x, censoring=cens, upper=hi)

    def test_lower_ge_upper_raises(self, x):
        lo = np.full(x.shape, np.nan)
        hi = np.full(x.shape, np.nan)
        lo[0, 0], hi[0, 0] = 1.0, 1.0
        with pytest.raises(ValueError, match="lower < upper"):
            CorrelationData(x, lower=lo, upper=hi)
        lo[0, 0], hi[0, 0] = 2.0, 1.0
        with pytest.raises(ValueError, match="lower < upper"):
            CorrelationData(x, lower=lo, upper=hi)

    def test_value_outside_its_interval_warns(self, x):
        # The model uses only the bounds, so the value is accepted; it is most likely
        # a mistake, and it is not where plots and predictive checks show the entry.
        lo = np.full(x.shape, np.nan)
        hi = np.full(x.shape, np.nan)
        lo[0, 0], hi[0, 0] = 1.0, 3.0
        lo[2, 1], hi[2, 1] = 1.0, 3.0
        values = x.copy()
        values[0, 0], values[2, 1] = 5.0, 0.0
        with pytest.warns(
            UserWarning, match=r"entry \(0, 0\) and 1 more has a value \(5\.0\)"
        ) as rec:
            cd = CorrelationData(values, lower=lo, upper=hi)
        assert "outside its bounds (1.0, 3.0)" in str(rec[0].message)
        assert "Store NaN, or a value inside the bounds" in str(rec[0].message)
        assert rec[0].filename == __file__  # attributed to the caller
        assert cd.values[0, 0] == 5.0 and cd.is_interval[0, 0]
        # Inside or on the bounds, or without a value, there is nothing to report.
        # A value on a bound up to rounding counts as inside: 0.1 + 0.2 > 0.3.
        for inside in (1.0, 2.0, 3.0, np.nan, 3.0 + 1e-12, 1.0 - 1e-12):
            values[0, 0] = values[2, 1] = inside
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                CorrelationData(values, lower=lo, upper=hi)
        # One-sided limits may store any value (the quoted limit is what counts).
        values[0, 0] = values[2, 1] = 5.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            CorrelationData(values, upper=hi)

    def test_nan_in_observed_entry_is_missing(self, x):
        xx = x.copy()
        xx[4, 1] = np.nan
        cd = CorrelationData(xx)
        assert cd.is_missing[4, 1]
        assert cd.n_missing == 1
        assert cd.n_latent == 1
        assert cd.n_exact == x.size - 1
        assert not cd.is_observed[4, 1]
        assert not cd.is_uncertain[4, 1]
        assert not cd.is_censored[4, 1]
        assert np.isnan(cd.values[4, 1])

    def test_missing_entries_ignore_uncertainties(self, x):
        xx = x.copy()
        xx[0, 0] = np.nan
        low = np.zeros(x.shape)
        high = np.zeros(x.shape)
        low[0, 0], high[0, 0] = np.nan, np.nan
        cd = CorrelationData(xx, sigma_lower=low, sigma_upper=high)
        assert cd.n_missing == 1
        assert cd.sigma_lower[0, 0] == cd.sigma_upper[0, 0] == 0.0
        assert not cd.is_asymmetric[0, 0]

    def test_missing_with_bounds_remains_censored(self, x):
        xx = x.copy()
        xx[0, 0] = np.nan
        bounds = np.full(x.shape, np.nan)
        bounds[0, 0] = 2.0
        cd = CorrelationData(xx, upper=bounds, sigma=0.3)
        assert cd.n_missing == 0
        assert cd.is_upper_limit[0, 0]
        assert cd.is_uncertain[0, 0]

    # The x1/x2 pair is weakly identified too; only the x0/x1 warning is checked.
    @pytest.mark.filterwarnings("ignore:.*weakly identified:UserWarning")
    def test_few_non_missing_entries_warn(self, x):
        xx = x.copy()
        xx[:-2, 1] = np.nan
        with pytest.warns(UserWarning, match="Variables x0 and x1.*weakly identified"):
            cd = CorrelationData(xx)
        assert cd.n_missing == x.shape[0] - 2
        assert f"{x.shape[0] - 2} missing" in cd.describe()
        assert np.isfinite(Standardisation.from_data(cd).loc).all()

    def test_fully_missing_variable_raises(self):
        data = np.array([[1.0, np.nan], [2.0, np.nan], [3.0, np.nan]])
        with pytest.raises(ValueError, match="x1 has no non-missing entries"):
            CorrelationData(data)

    def test_disjoint_observations_warn_pairwise(self):
        data = np.array([[1.0, np.nan], [2.0, np.nan], [np.nan, 3.0], [np.nan, 4.0]])
        with pytest.warns(UserWarning, match="both present in only 0 points"):
            CorrelationData(data)

    def test_complete_data_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            CorrelationData(np.arange(12.0).reshape(6, 2))

    def test_rows_with_nothing_observed_warn(self, x):
        xx = x.copy()
        xx[[2, 5], :] = np.nan
        with pytest.warns(UserWarning, match="2 data point.s. have every variable missing"):
            cd = CorrelationData(xx)
        assert cd.n_missing == 2 * x.shape[1]

    def test_few_missing_entries_do_not_warn(self, x):
        xx = x.copy()
        xx[0, 0] = xx[3, 1] = xx[7, 2] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cd = CorrelationData(xx)
        assert cd.n_missing == 3

    def test_negative_sigma_on_missing_entry_raises(self, x):
        xx = x.copy()
        xx[2, 1] = np.nan
        sigma = np.zeros(x.shape)
        sigma[2, 1] = -0.1
        with pytest.raises(ValueError, match="must be non-negative"):
            CorrelationData(xx, sigma=sigma)

    def test_inf_in_observed_entry_raises(self, x):
        xx = x.copy()
        xx[4, 1] = np.inf
        with pytest.raises(ValueError, match="not censored"):
            CorrelationData(xx)

    def test_nan_in_censored_entry_replaced_by_limit(self, x):
        xx = x.copy()
        xx[0, 0] = np.nan  # upper limit
        xx[1, 1] = np.nan  # lower limit
        xx[2, 2] = np.nan  # interval
        lo = np.full(x.shape, np.nan)
        hi = np.full(x.shape, np.nan)
        hi[0, 0] = 0.5
        lo[1, 1] = -0.5
        lo[2, 2], hi[2, 2] = -1.0, 1.0
        cd = CorrelationData(xx, lower=lo, upper=hi)
        assert np.isfinite(cd.values).all()
        assert cd.values[0, 0] == 0.5
        assert cd.values[1, 1] == -0.5
        assert cd.values[2, 2] in (-1.0, 1.0)

    def test_fixed_and_latent_masks(self, x):
        sig = np.zeros(x.shape)
        sig[:, 0] = 0.1
        cens = np.zeros(x.shape, dtype=int)
        cens[0, 1] = -1
        cd = CorrelationData(x, sigma=sig, censoring=cens)
        # Fixed = exact & observed; latent = everything else.
        assert cd.is_fixed[1, 1] and cd.is_fixed[0, 2]
        assert not cd.is_fixed[0, 1]  # exact but censored
        assert not cd.is_fixed[0, 0]  # uncertain
        np.testing.assert_array_equal(cd.is_latent, ~cd.is_fixed)
        assert cd.n_latent == 12 + 1
        assert cd.n_exact == 24
        assert cd.n_censored == 1


# ------------------------------------------------------------------- validation
class TestValidation:
    def test_1d_data_raises_with_hint(self, rng):
        with pytest.raises(ValueError, match=r"column_stack|x=/y="):
            CorrelationData(rng.normal(size=10))

    def test_3d_data_raises(self, rng):
        with pytest.raises(ValueError, match="2-D"):
            CorrelationData(rng.normal(size=(3, 3, 3)))

    def test_too_few_points_raises(self, rng):
        with pytest.raises(ValueError, match="three data points"):
            CorrelationData(rng.normal(size=(2, 2)))

    def test_one_variable_raises(self, rng):
        with pytest.raises(ValueError, match="two variables"):
            CorrelationData(rng.normal(size=(10, 1)))

    def test_names_default_and_custom(self, x):
        assert CorrelationData(x).names == ["x0", "x1", "x2"]
        cd = CorrelationData(x, names=("a", "b", 3))
        assert cd.names == ["a", "b", "3"]

    def test_names_length_mismatch_raises(self, x):
        with pytest.raises(ValueError, match="names has 2 entries but data has 3"):
            CorrelationData(x, names=["a", "b"])

    def test_list_input(self):
        cd = CorrelationData([[1, 2], [3, 4], [5, 6.5]])
        assert cd.values.dtype == float
        assert cd.shape == (3, 2)

    def test_repr_mentions_values_only(self, x):
        r = repr(CorrelationData(x))
        assert "CorrelationData" in r
        assert "sigma_lower" not in r


# --------------------------------------------------------------------- describe
class TestDescribe:
    def test_describe_counts(self, x):
        lo = np.full(x.shape, 0.1)
        hi = np.full(x.shape, 0.1)
        hi[:2, 0] = 0.3  # two asymmetric entries in x0
        cens = np.zeros(x.shape, dtype=object)
        cens[5, 0] = "upper"
        cens[6, 1] = "lower"
        cens[7, 1] = "lower"
        cens[8, 2] = "interval"
        lob = np.full(x.shape, np.nan)
        hib = np.full(x.shape, np.nan)
        lob[8, 2], hib[8, 2] = -1.0, 1.0
        cd = CorrelationData(
            x,
            sigma_lower=lo,
            sigma_upper=hi,
            censoring=cens,
            lower=lob,
            upper=hib,
            names=["a", "b", "c"],
        )
        text = cd.describe()
        assert "12 points x 3 variables" in text
        assert "a: 12 uncertain, 2 asymmetric, 1 upper limits" in text
        assert "b: 12 uncertain, 2 lower limits" in text
        assert "c: 12 uncertain, 1 interval-censored" in text

    def test_describe_exact(self, x):
        text = CorrelationData(x).describe()
        assert "x0: 0 uncertain" in text
        assert "limits" not in text


class TestCensoringParser:
    """The vectorised flag parser accepts the same spellings as the old per-entry loop."""

    def test_object_array_with_mixed_spellings(self, x):
        flags = np.zeros(x.shape, dtype=object)
        flags[0, 0] = "Upper "
        flags[1, 0] = -1.0
        flags[2, 1] = "1"
        flags[3, 1] = True
        flags[4, 2] = None
        flags[5, 2] = np.nan
        flags[6, 2] = "<"
        cd = CorrelationData(x, censoring=flags)
        assert cd.censoring[0, 0] == UPPER_LIMIT
        assert cd.censoring[1, 0] == UPPER_LIMIT
        assert cd.censoring[2, 1] == LOWER_LIMIT
        assert cd.censoring[3, 1] == UPPER_LIMIT
        assert cd.censoring[4, 2] == OBSERVED
        assert cd.censoring[5, 2] == OBSERVED
        assert cd.censoring[6, 2] == UPPER_LIMIT
        assert cd.n_censored == 5

    def test_integer_array_fast_path_validates(self, x):
        flags = np.zeros(x.shape, dtype=int)
        flags[2, 1] = 7
        with pytest.raises(ValueError, match=r"Unrecognised censoring flag 7 at \(2, 1\)"):
            CorrelationData(x, censoring=flags)

    def test_unknown_string_reports_position(self, x):
        flags = np.full(x.shape, "observed", dtype=object)
        flags[4, 0] = "maybe"
        with pytest.raises(ValueError, match=r"'maybe' at \(4, 0\)"):
            CorrelationData(x, censoring=flags)

    def test_large_all_zero_is_fast(self):
        big = np.random.default_rng(0).normal(size=(50_000, 4))
        cd = CorrelationData(big, censoring=np.zeros(big.shape, dtype=int))
        assert cd.n_censored == 0
        cd = CorrelationData(big, censoring=np.full(big.shape, "observed"))
        assert cd.n_censored == 0


# ---------------------------------------------------------------------- from_xy
class TestFromXY:
    def test_basic(self, rng):
        xv, yv = rng.normal(size=10), rng.normal(size=10)
        cd = CorrelationData.from_xy(xv, yv)
        assert cd.names == ["x", "y"]
        np.testing.assert_array_equal(cd.values, np.column_stack((xv, yv)))
        assert cd.is_exact.all()

    def test_errors_scalar_and_vector(self, rng):
        xv, yv = rng.normal(size=10), rng.normal(size=10)
        yerr = rng.uniform(0.1, 0.5, size=10)
        cd = CorrelationData.from_xy(xv, yv, x_err=0.2, y_err=yerr, names=["u", "v"])
        assert cd.names == ["u", "v"]
        np.testing.assert_array_equal(cd.sigma[:, 0], 0.2)
        np.testing.assert_array_equal(cd.sigma[:, 1], yerr)
        assert not cd.is_asymmetric.any()

    def test_asymmetric_errors(self, rng):
        xv, yv = rng.normal(size=10), rng.normal(size=10)
        cd = CorrelationData.from_xy(xv, yv, x_err_lower=0.1, x_err_upper=0.3, y_err=None)
        np.testing.assert_array_equal(cd.sigma_lower[:, 0], 0.1)
        np.testing.assert_array_equal(cd.sigma_upper[:, 0], 0.3)
        assert cd.is_asymmetric[:, 0].all()
        assert cd.is_exact[:, 1].all()

    def test_asymmetric_errors_validation(self, rng):
        xv, yv = rng.normal(size=10), rng.normal(size=10)
        with pytest.raises(ValueError, match="given together"):
            CorrelationData.from_xy(xv, yv, y_err_lower=0.1)
        with pytest.raises(ValueError, match="not both"):
            CorrelationData.from_xy(xv, yv, x_err=0.2, x_err_lower=0.1, x_err_upper=0.3)

    def test_censoring(self, rng):
        xv, yv = rng.normal(size=10), rng.normal(size=10)
        ycens = ["upper", 0, 0, 0, "lower", 0, 0, 0, 0, 0]
        cd = CorrelationData.from_xy(xv, yv, y_censoring=ycens)
        assert cd.censoring[0, 1] == UPPER_LIMIT
        assert cd.censoring[4, 1] == LOWER_LIMIT
        assert cd.is_observed[:, 0].all()
        assert cd.n_censored == 2
        mask = np.zeros(10, dtype=bool)
        mask[1] = True
        cd = CorrelationData.from_xy(xv, yv, x_censoring=mask)
        assert cd.censoring[1, 0] == UPPER_LIMIT
        assert cd.n_censored == 1

    def test_length_mismatch_raises(self, rng):
        with pytest.raises(ValueError, match="same length"):
            CorrelationData.from_xy(rng.normal(size=10), rng.normal(size=9))


# -------------------------------------------------------------- standardisation
class TestStandardisation:
    def test_identity(self, x):
        st = Standardisation.identity(3)
        np.testing.assert_array_equal(st.loc, 0.0)
        np.testing.assert_array_equal(st.scale, 1.0)
        np.testing.assert_array_equal(st.forward(x), x)
        np.testing.assert_array_equal(st.inverse(x), x)

    def test_from_data_median_mad(self, x):
        cd = CorrelationData(x)
        st = Standardisation.from_data(cd)
        for j in range(3):
            med = np.median(x[:, j])
            mad = np.median(np.abs(x[:, j] - med))
            assert st.loc[j] == pytest.approx(med)
            assert st.scale[j] == pytest.approx(1.4826 * mad)
        assert (st.scale > 0).all()

    def test_from_data_uses_only_observed_entries(self, x):
        cens = np.zeros(x.shape, dtype=int)
        cens[:4, 0] = -1
        cd = CorrelationData(x, censoring=cens)
        st = Standardisation.from_data(cd)
        good = x[4:, 0]
        med = np.median(good)
        assert st.loc[0] == pytest.approx(med)
        assert st.scale[0] == pytest.approx(1.4826 * np.median(np.abs(good - med)))
        # Other columns are unaffected.
        assert st.loc[1] == pytest.approx(np.median(x[:, 1]))

    def test_from_data_ignores_uncertainties_for_location(self, x):
        cd = CorrelationData(x, sigma=100.0)
        st = Standardisation.from_data(cd)
        assert st.loc[0] == pytest.approx(np.median(x[:, 0]))

    def test_all_censored_column_gets_finite_scale(self, x):
        cens = np.zeros(x.shape, dtype=int)
        cens[:, 1] = -1
        cd = CorrelationData(x, censoring=cens)
        st = Standardisation.from_data(cd)
        assert np.isfinite(st.loc).all()
        assert np.isfinite(st.scale).all()
        assert (st.scale > 0).all()
        # The limits are used as a stand-in for the values.
        assert st.loc[1] == pytest.approx(np.median(x[:, 1]))

    def test_zero_mad_falls_back_to_std(self, x):
        xx = x.copy()
        xx[:, 2] = 1.0
        xx[0, 2] = 3.0  # MAD is 0, std is not
        st = Standardisation.from_data(CorrelationData(xx))
        assert st.scale[2] == pytest.approx(np.std(xx[:, 2]))
        assert st.scale[2] > 0

    def test_constant_column_falls_back_to_uncertainty_then_one(self, x):
        xx = x.copy()
        xx[:, 2] = 1.0
        st = Standardisation.from_data(CorrelationData(xx))
        assert st.scale[2] == 1.0
        sig = np.zeros(x.shape)
        sig[:, 2] = 0.25
        st = Standardisation.from_data(CorrelationData(xx, sigma=sig))
        assert st.scale[2] == pytest.approx(0.25)

    def test_round_trip(self, x):
        st = Standardisation.from_data(CorrelationData(x))
        np.testing.assert_allclose(st.inverse(st.forward(x)), x)
        np.testing.assert_allclose(st.forward(st.inverse(x)), x)
        # Broadcasting over leading dimensions.
        stacked = np.stack([x, x])
        np.testing.assert_allclose(st.inverse(st.forward(stacked)), stacked)

    def test_forward_is_affine(self):
        st = Standardisation(np.array([1.0, -2.0]), np.array([2.0, 4.0]))
        np.testing.assert_allclose(st.forward([[3.0, 2.0]]), [[1.0, 1.0]])
        np.testing.assert_allclose(st.inverse([[1.0, 1.0]]), [[3.0, 2.0]])

    def test_standardised_scales_everything_consistently(self, x):
        sig_lo = np.full(x.shape, 0.2)
        sig_hi = np.full(x.shape, 0.4)
        lo = np.full(x.shape, np.nan)
        hi = np.full(x.shape, np.nan)
        hi[0, 0] = 0.5
        lo[1, 1] = -0.5
        lo[2, 2], hi[2, 2] = -1.0, 1.0
        cd = CorrelationData(
            x, sigma_lower=sig_lo, sigma_upper=sig_hi, lower=lo, upper=hi, names=["a", "b", "c"]
        )
        st = Standardisation(np.array([1.0, -2.0, 0.5]), np.array([2.0, 4.0, 0.5]))
        z = cd.standardised(st)
        assert isinstance(z, CorrelationData)
        np.testing.assert_allclose(z.values, (x - st.loc) / st.scale)
        np.testing.assert_allclose(z.sigma_lower, sig_lo / st.scale)
        np.testing.assert_allclose(z.sigma_upper, sig_hi / st.scale)
        assert z.upper[0, 0] == pytest.approx((0.5 - 1.0) / 2.0)
        assert z.lower[1, 1] == pytest.approx((-0.5 + 2.0) / 4.0)
        assert z.lower[2, 2] == pytest.approx((-1.0 - 0.5) / 0.5)
        assert z.upper[2, 2] == pytest.approx((1.0 - 0.5) / 0.5)
        # Unbounded entries stay unbounded.
        assert np.isneginf(z.lower[0, 0]) and np.isposinf(z.upper[1, 1])
        assert np.isneginf(z.lower[z.is_observed]).all()
        assert np.isposinf(z.upper[z.is_observed]).all()
        # Classification, names and asymmetry are preserved.
        np.testing.assert_array_equal(z.censoring, cd.censoring)
        np.testing.assert_array_equal(z.is_asymmetric, cd.is_asymmetric)
        np.testing.assert_array_equal(z.is_exact, cd.is_exact)
        assert z.names == ["a", "b", "c"]
        assert z.shape == cd.shape
        # The original is untouched.
        assert cd.upper[0, 0] == 0.5

    def test_standardised_is_a_copy(self, x):
        cd = CorrelationData(x)
        z = cd.standardised(Standardisation.identity(3))
        z.values[0, 0] = 123.0
        z.censoring[0, 0] = -1
        assert cd.values[0, 0] != 123.0
        assert cd.censoring[0, 0] == OBSERVED


# ------------------------------------------------------------------- thresholds
class TestThresholds:
    """``detection_limit`` and ``saturation_limit``."""

    @pytest.fixture
    def values(self):
        return np.arange(1.0, 37.0).reshape(12, 3)  # 12 points, all values >= 1

    def test_default_is_unknown(self, values):
        cd = CorrelationData(values)
        assert cd.detection_limit.shape == (12, 3) and cd.saturation_limit.shape == (12, 3)
        assert np.isnan(cd.detection_limit).all() and np.isnan(cd.saturation_limit).all()
        assert cd.thresholds_known.all()  # nothing is censored

    def test_shapes(self, values):
        cd = CorrelationData(values, detection_limit=0.5, saturation_limit=100.0)
        assert (cd.detection_limit == 0.5).all() and (cd.saturation_limit == 100.0).all()
        cd = CorrelationData(values, detection_limit=[0.5, np.nan, -1.0])
        np.testing.assert_array_equal(cd.detection_limit[:, 0], 0.5)
        assert np.isnan(cd.detection_limit[:, 1]).all()
        np.testing.assert_array_equal(cd.detection_limit[:, 2], -1.0)
        full = np.full((12, 3), np.nan)
        full[4, 1] = 2.0
        cd = CorrelationData(values, saturation_limit=full + 100.0, detection_limit=full)
        assert cd.detection_limit[4, 1] == 2.0 and np.isnan(cd.detection_limit[0, 0])
        assert cd.saturation_limit[4, 1] == 102.0
        # The arrays are copies.
        full[4, 1] = -5.0
        assert cd.detection_limit[4, 1] == 2.0

    @pytest.mark.parametrize("name", ["detection_limit", "saturation_limit"])
    def test_shape_errors(self, values, name):
        with pytest.raises(ValueError, match=f"{name} has length 2"):
            CorrelationData(values, **{name: [0.0, 0.0]})
        with pytest.raises(ValueError, match=f"{name} has shape"):
            CorrelationData(values, **{name: np.zeros((3, 12))})
        with pytest.raises(ValueError, match=f"{name} is 1-D but data has as many points"):
            CorrelationData(values[:3], **{name: [0.0, 0.0, 0.0]})
        with pytest.raises(ValueError, match=f"{name} must be finite"):
            CorrelationData(values, **{name: [0.0, np.inf, 0.0]})

    def test_censored_entries_default_to_their_own_limit(self, values):
        censoring = np.zeros((12, 3), dtype=int)
        censoring[:2, 0] = -1  # upper limits at 1 and 4
        censoring[2:4, 1] = 1  # lower limits at 8 and 11
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cd = CorrelationData(values, censoring=censoring)
        np.testing.assert_array_equal(cd.detection_limit[:2, 0], [1.0, 4.0])
        np.testing.assert_array_equal(cd.saturation_limit[2:4, 1], [8.0, 11.0])
        own = np.zeros((12, 3), dtype=bool)
        own[:2, 0] = True
        assert np.isnan(cd.detection_limit[~own]).all()
        # The limit of an explicit bound, not the stored value.
        upper = np.full((12, 3), np.nan)
        upper[5, 2] = 3.0
        cd = CorrelationData(values, upper=upper)
        assert cd.values[5, 2] == 18.0 and cd.detection_limit[5, 2] == 3.0

    def test_agreeing_threshold_is_silent(self, values):
        censoring = np.zeros((12, 3), dtype=int)
        censoring[:2, 0] = -1
        data = values.copy()
        data[:2, 0] = 2.0  # a common detection limit of 2; the measured values are >= 7
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cd = CorrelationData(data, censoring=censoring, detection_limit=[2.0, np.nan, np.nan])
        np.testing.assert_array_equal(cd.detection_limit[:, 0], 2.0)
        assert cd.thresholds_known.all()

    def test_disagreeing_threshold_warns_and_the_limit_wins(self, values):
        censoring = np.zeros((12, 3), dtype=int)
        censoring[:2, 0] = -1  # upper limits at 1 and 4
        censoring[2, 1] = 1  # lower limit at 8
        with pytest.warns(UserWarning) as record:
            cd = CorrelationData(
                values, censoring=censoring, detection_limit=0.5, saturation_limit=50.0
            )
        messages = [str(w.message) for w in record]
        assert any(
            "detection_limit differs from the limit of 2 upper limit(s)" in m for m in messages
        )
        assert any(
            "saturation_limit differs from the limit of 1 lower limit(s)" in m for m in messages
        )
        assert all(w.filename == __file__ for w in record)  # attributed to the caller
        np.testing.assert_array_equal(cd.detection_limit[:2, 0], [1.0, 4.0])
        np.testing.assert_array_equal(cd.detection_limit[2:, 0], 0.5)
        assert cd.saturation_limit[2, 1] == 8.0 and cd.saturation_limit[3, 1] == 50.0
        # NaN for the censored entries says nothing about them, without a warning.
        limit = np.where(censoring == -1, np.nan, 0.5)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            quiet = CorrelationData(values, censoring=censoring, detection_limit=limit)
        np.testing.assert_array_equal(quiet.detection_limit, cd.detection_limit)

    def test_measured_value_beyond_its_threshold_is_an_error(self, values):
        with pytest.raises(ValueError, match=r"1 measured value\(s\) lie below their detection"):
            CorrelationData(values, detection_limit=[1.5, np.nan, np.nan])
        with pytest.raises(ValueError, match=r"2 measured value\(s\) lie above their saturation"):
            CorrelationData(values, saturation_limit=[np.nan, np.nan, 31.0])
        # On the threshold is allowed, and missing or censored entries are not checked.
        data = values.copy()
        data[0, 0] = np.nan
        censoring = np.zeros((12, 3), dtype=int)
        censoring[1, 0] = -1  # value 4: an upper limit below the detection limit of others
        limit = np.full((12, 3), np.nan)
        limit[:, 0] = 7.0
        limit[1, 0] = np.nan
        cd = CorrelationData(data, censoring=censoring, detection_limit=limit)
        assert cd.detection_limit[1, 0] == 4.0 and cd.detection_limit[2, 0] == 7.0

    def test_detection_must_be_below_saturation(self, values):
        with pytest.raises(
            ValueError,
            match=r"detection_limit must be below saturation_limit; at entry \(0, 0\) "
            r"and 35 more they are 50 and 50",
        ):
            CorrelationData(values + 100.0, detection_limit=50.0, saturation_limit=50.0)
        # Also against the own limit of a censored entry: the message names the entry
        # and its limit, not a saturation limit that was never given.
        censoring = np.zeros((12, 3), dtype=int)
        censoring[0, 0] = -1  # upper limit at 101
        limit = np.full((12, 3), np.nan)
        limit[0, 0] = 90.0
        with pytest.raises(
            ValueError,
            match=r"saturation_limit \(90\) is not above the upper limit of entry \(0, 0\) "
            r"\(101\): an upper limit is its own detection limit",
        ):
            CorrelationData(values + 100.0, censoring=censoring, saturation_limit=limit)

    def test_scalar_threshold_against_a_limit_of_the_other_kind(self):
        # A common detection limit of 0.5 next to a lower limit quoted at 0.2.
        data = np.array([[1.0, 5.0], [0.2, 6.0], [2.0, 7.0], [3.0, 8.0], [0.3, 9.0]])
        censoring = np.zeros(data.shape, dtype=int)
        censoring[1, 0] = 1
        censoring[4, 0] = 1
        with pytest.raises(ValueError) as err:
            CorrelationData(data, censoring=censoring, detection_limit=[0.5, np.nan])
        message = str(err.value)
        assert "detection_limit (0.5) is not below the lower limit of entry (1, 0)" in message
        assert "and 1 more (0.2)" in message
        assert "a lower limit is its own saturation limit" in message
        assert "Pass NaN in detection_limit" in message
        # NaN for those entries says nothing about them and is accepted.
        limit = np.full(data.shape, np.nan)
        limit[[0, 2, 3], 0] = 0.5
        cd = CorrelationData(data, censoring=censoring, detection_limit=limit)
        assert cd.saturation_limit[1, 0] == 0.2 and np.isnan(cd.detection_limit[1, 0])

    def test_value_at_its_threshold_within_rounding_is_a_measurement(self):
        # 3 * 0.1 is 0.30000000000000004, so an exact comparison rejects 0.3.
        assert 3 * 0.1 > 0.3
        data = np.array([[0.3, 1.0], [0.7, 2.0], [0.9, 3.0]])
        cd = CorrelationData(data, sigma=[0.1, 0.0], detection_limit=[3 * 0.1, np.nan])
        assert cd.detection_limit[0, 0] == 3 * 0.1 and cd.is_observed[0, 0]
        # The value stays as it was given, which is what the model is fitted to: the
        # thresholds change nothing in the data that the model sees.
        plain = CorrelationData(data, sigma=[0.1, 0.0])
        for name in ("values", "sigma_lower", "sigma_upper", "lower", "upper", "censoring"):
            np.testing.assert_array_equal(getattr(cd, name), getattr(plain, name))
        assert cd.values[0, 0] == 0.3 != cd.detection_limit[0, 0]
        z, z_plain = (d.standardised(Standardisation.from_data(d)) for d in (cd, plain))
        np.testing.assert_array_equal(z.values, z_plain.values)
        # A predictive check records the entry at its threshold, so that it is not a
        # rounding error below the replicates that are censored there.
        np.testing.assert_array_equal(cd._at_threshold, [[-1, 0], [0, 0], [0, 0]])
        assert recorded_values(cd)[0, 0] == cd.detection_limit[0, 0]
        np.testing.assert_array_equal(recorded_values(cd)[1:], data[1:])
        np.testing.assert_array_equal(z._at_threshold, cd._at_threshold)
        assert not plain._at_threshold.any()
        # The same on the other side: 0.1 + 0.2 is 0.30000000000000004 as well.
        top = np.array([[0.1 + 0.2, 1.0], [0.2, 2.0], [0.1, 3.0]])
        cd = CorrelationData(top, saturation_limit=[0.3, np.nan])
        assert cd.is_observed[0, 0]
        assert cd.values[0, 0] == top[0, 0] > 0.3 and recorded_values(cd)[0, 0] == 0.3
        np.testing.assert_array_equal(cd._at_threshold, [[1, 0], [0, 0], [0, 0]])
        # A near miss is reported with the digits in which the two differ.
        near_miss = data.copy()
        near_miss[0, 0] = 0.3 * (1 - 1e-8)
        with pytest.raises(ValueError, match="lie below their detection_limit") as err:
            CorrelationData(near_miss, detection_limit=[0.3, np.nan])
        assert f"{float(near_miss[0, 0])!r} against 0.3)" in str(err.value)
        assert repr(float(near_miss[0, 0])) != "0.3"
        # ...and says how close is close enough, also next to 0.
        assert "no more than a relative 1e-09, or if neither is further from 0" in str(err.value)
        assert "than 1.24e-15 (rounding at the typical magnitude" in str(err.value)
        assert "threshold at or next to 0" in str(err.value)
        assert "the same number" in str(err.value)
        # The tolerance is relative, 1e-9: a value below its threshold by any amount
        # one could have typed is still an error, also for large and small values.
        for scale in (1e-6, 1.0, 1e6):
            near = data.copy() * scale
            near[0, 0] = 0.3 * scale * (1 - 1e-10)
            CorrelationData(near, detection_limit=[0.3 * scale, np.nan])
            near[0, 0] = 0.3 * scale * (1 - 1e-8)
            with pytest.raises(ValueError, match=r"1 measured value\(s\) lie below"):
                CorrelationData(near, detection_limit=[0.3 * scale, np.nan])
            far = top.copy() * scale
            far[0, 0] = 0.3 * scale * (1 + 1e-8)
            with pytest.raises(ValueError, match=r"1 measured value\(s\) lie above"):
                CorrelationData(far, saturation_limit=[0.3 * scale, np.nan])

    def test_values_and_limits_at_zero_are_compared_up_to_rounding(self):
        # A relative tolerance is void at 0, where logarithms often lie. There two
        # numbers are equal if neither is further from 0 than rounding at the typical
        # magnitude of the variable: 8 units of the machine epsilon times the median
        # of the absolute measured values, 1.8e-15 for values of order one.
        computed = float(np.log10(3 * 0.1 / 0.3))  # 9.6e-17 where 0 is meant
        almost = float(np.log10(0.9999999999999999))  # -4.8e-17
        assert computed > 0 > almost
        base = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [0.5, 1.0]])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # A value of 0 with a threshold that was computed as 9.6e-17...
            cd = CorrelationData(base, detection_limit=[computed, np.nan])
            assert cd.values[0, 0] == 0.0 and recorded_values(cd)[0, 0] == computed
            # ...a value computed as -4.8e-17 with a threshold of 0...
            low = base.copy()
            low[0, 0] = almost
            cd = CorrelationData(low, detection_limit=[0.0, np.nan])
            assert cd.values[0, 0] == almost and recorded_values(cd)[0, 0] == 0.0
            # ...and an upper limit at 0 with that detection limit: no warning that
            # the two differ.
            censoring = [[-1, 0], [0, 0], [0, 0], [0, 0]]
            cd = CorrelationData(base, censoring=censoring, detection_limit=[computed, np.nan])
            assert cd.detection_limit[0, 0] == 0.0
            flipped = -base
            cd = CorrelationData(
                flipped, censoring=np.abs(censoring), saturation_limit=[-computed, np.nan]
            )
            assert cd.saturation_limit[0, 0] == 0.0
        # A difference that is not rounding is still reported, on both sides of 0.
        low[0, 0] = -1e-12
        with pytest.raises(ValueError, match=r"1 measured value\(s\) lie below") as err:
            CorrelationData(low, detection_limit=[0.0, np.nan])
        assert "further from 0 than 1.33e-15 (rounding" in str(err.value)
        with pytest.warns(UserWarning, match="detection_limit differs from the limit of 1 upper"):
            CorrelationData(base, censoring=censoring, detection_limit=[1e-12, np.nan])
        # The allowance follows the magnitude of the variable: in one whose values are
        # all tiny, 9.6e-17 is not rounding.
        tiny = base * 1e-12
        with pytest.raises(ValueError, match=r"1 measured value\(s\) lie below"):
            CorrelationData(tiny, detection_limit=[computed, np.nan])
        # A variable that holds nothing but zeros has no allowance at all.
        zeros = base.copy()
        zeros[:, 0] = [0.0, 0.0, 0.0, -1e-300]
        with pytest.raises(ValueError, match=r"1 measured value\(s\) lie below"):
            CorrelationData(zeros, detection_limit=[0.0, np.nan])

    def test_single_precision_data_equal_their_double_precision_thresholds(self):
        # 0.7 in single precision is 0.699999988..., below the Python float 0.7 by a
        # relative 1.7e-8: rounding of the data, not a value below its threshold.
        data = np.array([[1.0, 0.7], [2.0, 1.5], [3.0, 2.5], [4.0, 0.9]], dtype=np.float32)
        assert float(data[0, 1]) < 0.7
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cd = CorrelationData(data, detection_limit=[np.nan, 0.7])
            assert cd.values[0, 1] == float(data[0, 1]) and recorded_values(cd)[0, 1] == 0.7
            # Limits and thresholds in single precision, values in double.
            censoring = [[0, -1], [0, 0], [0, 0], [0, 0]]
            cd = CorrelationData(
                data.astype(float),
                censoring=censoring,
                detection_limit=np.array([np.nan, 0.7], dtype=np.float32),
            )
            cd = CorrelationData(
                np.where(np.array(censoring) == -1, np.nan, data.astype(float)),
                upper=np.where(np.array(censoring) == -1, data, np.nan).astype(np.float32),
                detection_limit=[np.nan, 0.7],
            )
            assert cd.detection_limit[0, 1] == float(data[0, 1])
        # The allowance is that of single precision, 9.5e-7, and no more.
        with pytest.raises(ValueError, match=r"no more than a relative 9.53674e-07"):
            CorrelationData(data, detection_limit=[np.nan, 0.7 * (1 + 1e-5)])

    def test_single_precision_data_are_recognised_after_a_conversion(self):
        # Single-precision data are often double-precision arrays by the time they
        # arrive: their values are still single-precision numbers, and are compared
        # with a threshold as such.
        rng = np.random.default_rng(3)
        x32 = np.array([0.7, 1.5, 2.5, 0.9, 1.1], dtype=np.float32)
        y64 = rng.normal(size=5)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for data in (
                x32.astype(float)[:, None] * np.ones((1, 2)),  # converted outright
                np.column_stack([x32, y64]),  # stacked with a double-precision array
                pd.DataFrame({"x": x32, "y": y64}),  # one column of each
            ):
                cd = CorrelationData(data, detection_limit=[0.7, np.nan])
                assert cd.values[0, 0] == float(x32[0]) < 0.7
                assert recorded_values(cd)[0, 0] == 0.7
            # The x= and y= of BayesianCorrelation convert as well.
            from pybaycor import BayesianCorrelation

            bc = BayesianCorrelation(x=x32, y=y64.astype(np.float32), detection_limit=[0.7, np.nan])
            assert bc.data._at_threshold[0, 0] == -1
        # Converted data equal a threshold that is the same single-precision number,
        # and no other: the next single-precision number above 0.7 is not 0.7.
        above = float(np.nextafter(np.float32(0.7), np.float32(1.0)))
        with pytest.raises(ValueError, match=r"no more than a relative 1e-09") as err:
            CorrelationData(np.column_stack([x32, y64]), detection_limit=[above, np.nan])
        assert "the same number in single precision (the values of x0 are all" in str(err.value)
        # Integers are single-precision numbers too, and differ from the next one.
        counts = np.column_stack([[2000000.0, 2000005.0, 2000009.0, 2000003.0, 2000007.0], y64])
        with pytest.raises(ValueError, match=r"1 measured value\(s\) lie below"):
            CorrelationData(counts, detection_limit=[2000001.0, np.nan])
        # Double-precision numbers keep the tolerance of 1e-9: the same data with one
        # value that is not a single-precision number.
        double = np.column_stack([x32, y64])
        double[1, 0] = 1.5 + 1e-12
        with pytest.raises(ValueError, match=r"no more than a relative 1e-09") as err:
            CorrelationData(double, detection_limit=[0.7, np.nan])
        assert "single precision" not in str(err.value)

    def test_precision_is_that_of_the_variable(self):
        # Single-precision numbers in one variable do not loosen the comparison in
        # another: 1e-6 is below a detection limit of 1.5e-6 in the first variable,
        # whatever the type of the saturation limit given for the second.
        rng = np.random.default_rng(4)
        data = np.column_stack([np.abs(rng.normal(size=6)) + 0.5, rng.normal(size=6)])
        data[0, 0] = 1e-6
        saturation = np.array([np.nan, 50.0], dtype=np.float32)
        with pytest.raises(ValueError, match=r"1 measured value\(s\) lie below") as err:
            CorrelationData(data, detection_limit=[1.5e-6, np.nan], saturation_limit=saturation)
        assert "no more than a relative 1e-09" in str(err.value)
        # ...nor does a single-precision column of a DataFrame, which has the
        # allowance of single precision itself.
        frame = pd.DataFrame({"a": data[:, 0], "b": data[:, 1].astype(np.float32)})
        with pytest.raises(ValueError, match=r"no more than a relative 1e-09"):
            CorrelationData(frame, detection_limit=[1.5e-6, np.nan])
        with pytest.raises(ValueError, match=r"no more than a relative 9.53674e-07"):
            CorrelationData(frame, detection_limit=[np.nan, float(frame["b"].min()) + 1e-3])
        # A single-precision array counts for the variables it has numbers for.
        both = np.array([10.0, 50.0], dtype=np.float32)
        near = data.copy()
        near[0, 0] = 1.5e-6 * (1 - 1e-7)
        with pytest.raises(ValueError, match=r"no more than a relative 1e-09"):
            CorrelationData(near, detection_limit=[1.5e-6, np.nan], saturation_limit=saturation)
        cd = CorrelationData(near, detection_limit=[1.5e-6, np.nan], saturation_limit=both)
        assert cd._at_threshold[0, 0] == -1

    def test_half_precision_counts_as_single(self):
        # float16 rounds to a relative 1e-3, too coarse to tell a value from a
        # threshold: it gets the allowance of single precision.
        data = np.array([[1.0, 0.2], [2.0, 0.4], [3.0, 0.6], [4.0, 0.8]], dtype=np.float16)
        with pytest.raises(ValueError, match=r"1 measured value\(s\) lie below"):
            CorrelationData(data, detection_limit=[1.0078, np.nan])
        cd = CorrelationData(data, detection_limit=[1.0, np.nan])
        assert cd._at_threshold[0, 0] == -1

    def test_single_precision_numbers_equal_a_threshold_within_one_unit(self):
        # Integers are float32 numbers, so the variable counts as single precision:
        # a threshold within about one unit of float32 rounding equals the value,
        # one further away does not.
        data = np.array([[100.0, 1.0], [200.0, 2.0], [300.0, 3.0], [400.0, 4.0]])
        cd = CorrelationData(data, detection_limit=[100.000003, np.nan])
        assert cd._at_threshold[0, 0] == -1
        with pytest.raises(ValueError, match=r"1 measured value\(s\) lie below"):
            CorrelationData(data, detection_limit=[100.0001, np.nan])

    def test_a_large_number_does_not_widen_the_tolerance(self):
        # The allowance next to 0 follows the typical magnitude of the measured
        # values, not the largest number in the variable, and never the thresholds.
        base = np.array([[0.5, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 1.0], [5.0, 2.0]])
        # A placeholder for "no saturation limit": 0.5 is below its detection limit.
        with pytest.raises(ValueError, match=r"1 measured value\(s\) lie below"):
            CorrelationData(base, detection_limit=[1.0, np.nan], saturation_limit=[1e30, np.nan])
        # One large value among the data, in double precision...
        wide = base.copy()
        wide[:, 0] = [0.99, 2.0, 3.0, 4.0, 1e13]
        with pytest.raises(ValueError, match=r"1 measured value\(s\) lie below"):
            CorrelationData(wide, detection_limit=[1.0, np.nan])
        # ...and single-precision data that span six decades, with the threshold
        # above the value and below it.
        decades = base.astype(np.float32)
        decades[:, 0] = [1e-3, 1e-2, 0.1, 10.0, 1e3]
        with pytest.raises(ValueError, match=r"1 measured value\(s\) lie below"):
            CorrelationData(decades, detection_limit=[1.9e-3, np.nan])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cd = CorrelationData(decades, detection_limit=[5e-4, np.nan])
        # A value above its detection limit is a measurement, recorded as it is.
        assert not cd._at_threshold.any()
        np.testing.assert_array_equal(recorded_values(cd), cd.values)
        # Nothing but the values at their thresholds is recorded at a threshold.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cd = CorrelationData(
                base, detection_limit=[0.5, np.nan], saturation_limit=[1e30, np.nan]
            )
        np.testing.assert_array_equal(cd._at_threshold[:, 0], [-1, 0, 0, 0, 0])
        np.testing.assert_array_equal(recorded_values(cd), base)
        # A limit that differs from the threshold given for it is still reported when
        # the variable holds a large number.
        censoring = np.zeros(base.shape, dtype=int)
        censoring[0, 0] = -1
        large = base.copy()
        large[0, 0], large[4, 0] = 1.0, 1e14
        with pytest.warns(UserWarning, match="detection_limit differs from the limit of 1 upper"):
            CorrelationData(large, censoring=censoring, detection_limit=[1.05, np.nan])

    def test_limits_without_uncertainty(self, values):
        censoring = np.zeros((12, 3), dtype=int)
        censoring[0, 0] = -1  # an upper limit in the first variable
        censoring[11, 1] = 1  # a lower limit in the second
        lower = np.full((12, 3), np.nan)
        upper = np.full((12, 3), np.nan)
        lower[5, 2], upper[5, 2] = 10.0, 20.0  # an interval in the third
        sigma = np.full((12, 3), 0.5)
        kwargs = {"censoring": censoring, "lower": lower, "upper": upper, "names": ["a", "b", "c"]}
        # Every entry has its uncertainty, or none has one: nothing to report.
        for quiet in (sigma, None, [0.5, 0.0, 0.0]):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                cd = CorrelationData(values, sigma=quiet, **kwargs)
            assert not cd.limits_without_uncertainty.any()
        # The limits of a and the interval of c come as bare numbers.
        bare = sigma.copy()
        bare[0, 0] = bare[5, 2] = 0.0
        with pytest.warns(UserWarning, match="Limits without a measurement uncertainty") as rec:
            cd = CorrelationData(values, sigma=bare, **kwargs)
        (warning,) = rec
        message = str(warning.message)
        assert "variable(s) a (1), c (1), whose" in message
        assert "issues/42" in message
        # What the model does with such a limit, and the two ways to settle it; the
        # warning does not claim that the result is biased.
        assert "applied to its true value rather than to its measurement" in message
        assert "give those entries the uncertainty that applied to them" in message
        assert "limits_apply_to_true_value: one flag per variable" in message
        assert "bias" not in message
        # Right for every way of making the data: from_xy() does not take the argument.
        assert "CorrelationData.from_xy(), take it as the attribute" in message
        assert warning.filename == __file__
        np.testing.assert_array_equal(cd.limits_without_uncertainty, [True, False, True])
        assert not cd.limits_apply_to_true_value.any()
        # An exact measured entry does not count, only an exact censored one.
        exact_measured = sigma.copy()
        exact_measured[3, 1] = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cd = CorrelationData(values, sigma=exact_measured, **kwargs)
        assert not cd.limits_without_uncertainty.any()
        # A variable without a measured entry counts too, if only some of its limits
        # come with an uncertainty; with none, or all, there is nothing to report.
        every = np.zeros((12, 3), dtype=int)
        every[:, 0] = -1
        some = np.zeros((12, 3))
        some[:9, 0] = 0.5
        with pytest.warns(UserWarning, match=r"variable\(s\) x0 \(3\), whose other entries"):
            cd = CorrelationData(values, sigma=some, censoring=every)
        np.testing.assert_array_equal(cd.limits_without_uncertainty, [True, False, False])
        for quiet in (None, [0.5, 0.0, 0.0]):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                cd = CorrelationData(values, sigma=quiet, censoring=every)
            assert not cd.limits_without_uncertainty.any()
        # Such a variable does not count as one whose censoring can be reproduced,
        # whatever thresholds are given.
        with pytest.warns(UserWarning, match="Limits without a measurement uncertainty"):
            cd = CorrelationData(
                values,
                sigma=bare,
                censoring=censoring,
                detection_limit=[1.0, np.nan, np.nan],
                saturation_limit=[np.nan, 35.0, np.nan],
            )
        np.testing.assert_array_equal(cd.thresholds_known, [False, True, True])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            full = CorrelationData(
                values,
                sigma=sigma,
                censoring=censoring,
                detection_limit=[1.0, np.nan, np.nan],
                saturation_limit=[np.nan, 35.0, np.nan],
            )
        assert full.thresholds_known.all()
        # The standardised copy says the same, without repeating the warning.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            z = cd.standardised(Standardisation.from_data(cd))
        np.testing.assert_array_equal(z.limits_without_uncertainty, [True, False, False])

    def test_limits_can_be_declared_to_apply_to_the_true_value(self, values):
        censoring = np.zeros((12, 3), dtype=int)
        censoring[0, 0] = -1
        lower = np.full((12, 3), np.nan)
        upper = np.full((12, 3), np.nan)
        lower[5, 2], upper[5, 2] = 10.0, 20.0
        bare = np.full((12, 3), 0.5)
        bare[0, 0] = bare[5, 2] = 0.0
        kwargs = {
            "sigma": bare,
            "censoring": censoring,
            "lower": lower,
            "upper": upper,
            "names": ["a", "b", "c"],
            "detection_limit": [1.0, np.nan, np.nan],
        }
        # Declared for every variable: no warning, nothing reported, and the censoring
        # of a counts as reproducible (c has an interval, which never does).
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cd = CorrelationData(values, limits_apply_to_true_value=True, **kwargs)
        np.testing.assert_array_equal(cd.limits_apply_to_true_value, [True, True, True])
        assert not cd.limits_without_uncertainty.any()
        np.testing.assert_array_equal(cd.thresholds_known, [True, True, False])
        lines = dict(line.strip().split(": ", 1) for line in cd.describe().splitlines()[1:])
        assert "1 limits on the true value" in lines["a"]
        assert "limits without uncertainty" not in cd.describe()
        assert lines["a"].endswith("censoring reproducible in replicated data")
        assert "1 limits on the true value" in lines["c"] and "true value" not in lines["b"]
        # The model sees the same data as without the declaration.
        with pytest.warns(UserWarning, match="Limits without a measurement uncertainty"):
            plain = CorrelationData(values, **kwargs)
        for name in ("values", "sigma_lower", "sigma_upper", "lower", "upper", "censoring"):
            np.testing.assert_array_equal(getattr(cd, name), getattr(plain, name))
        np.testing.assert_array_equal(plain.thresholds_known, [False, True, False])
        assert "1 limits without uncertainty" in plain.describe()
        # Declared per variable: the others are reported as before.
        with pytest.warns(UserWarning, match=r"variable\(s\) c \(1\), whose") as record:
            cd = CorrelationData(values, limits_apply_to_true_value=[True, False, False], **kwargs)
        assert len(record) == 1
        np.testing.assert_array_equal(cd.limits_without_uncertainty, [False, False, True])
        np.testing.assert_array_equal(cd.thresholds_known, [True, True, False])
        # The declaration survives the copies that are made of the data.
        z = cd.standardised(Standardisation.from_data(cd))
        np.testing.assert_array_equal(z.limits_apply_to_true_value, [True, False, False])
        np.testing.assert_array_equal(z.limits_without_uncertainty, [False, False, True])
        # Where every limit has its uncertainty the declaration changes nothing.
        full = {**kwargs, "sigma": np.full((12, 3), 0.5)}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cd = CorrelationData(values, limits_apply_to_true_value=True, **full)
        assert "true value" not in cd.describe()
        for bad in ("yes", 1, [True, False], [[True, False, True]], None, [1, 0, 1]):
            with pytest.raises(ValueError, match="limits_apply_to_true_value must be True or"):
                CorrelationData(values, limits_apply_to_true_value=bad, **kwargs)
        # An object from before the option existed has not declared anything.
        del plain.__dict__["limits_apply_to_true_value"]
        del plain.__dict__["_at_threshold"]
        np.testing.assert_array_equal(plain.limits_apply_to_true_value, [False, False, False])
        np.testing.assert_array_equal(plain.limits_without_uncertainty, [True, False, True])
        assert plain._at_threshold.shape == (12, 3) and not plain._at_threshold.any()

    def test_intervals_have_no_thresholds(self, values):
        lower = np.full((12, 3), np.nan)
        upper = np.full((12, 3), np.nan)
        lower[0, 0], upper[0, 0] = 0.0, 2.0
        cd = CorrelationData(
            values, lower=lower, upper=upper, detection_limit=0.5, saturation_limit=99.0
        )
        assert np.isnan(cd.detection_limit[0, 0]) and np.isnan(cd.saturation_limit[0, 0])
        assert cd.detection_limit[1, 0] == 0.5
        np.testing.assert_array_equal(cd.thresholds_known, [False, True, True])

    def test_thresholds_known(self, values):
        censoring = np.zeros((12, 3), dtype=int)
        censoring[0, 0] = -1  # upper limit at 1 in the first variable
        censoring[11, 1] = 1  # lower limit at 35 in the second
        np.testing.assert_array_equal(
            CorrelationData(values, censoring=censoring).thresholds_known, [False, False, True]
        )
        cd = CorrelationData(values, censoring=censoring, detection_limit=[1.0, np.nan, np.nan])
        np.testing.assert_array_equal(cd.thresholds_known, [True, False, True])
        # The side matters: a detection limit does not cover lower limits.
        limit = np.full((12, 3), np.nan)
        limit[:11, 1] = 0.0
        cd = CorrelationData(values, censoring=censoring, detection_limit=limit)
        np.testing.assert_array_equal(cd.thresholds_known, [False, False, True])
        cd = CorrelationData(
            values,
            censoring=censoring,
            detection_limit=[1.0, np.nan, np.nan],
            saturation_limit=[np.nan, 35.0, np.nan],
        )
        assert cd.thresholds_known.all()
        # One measured entry without the threshold is enough to lose it; missing
        # entries do not count.
        limit = np.full((12, 3), 1.0)
        limit[5, 0] = np.nan
        partial = CorrelationData(values, censoring=censoring, detection_limit=limit)
        assert not partial.thresholds_known[0]
        data = values.copy()
        data[5, 0] = np.nan
        assert CorrelationData(data, censoring=censoring, detection_limit=limit).thresholds_known[0]

    def test_describe(self, values):
        censoring = np.zeros((12, 3), dtype=int)
        censoring[0, 0] = -1
        cd = CorrelationData(
            values,
            censoring=censoring,
            detection_limit=[1.0, np.nan, np.nan],
            saturation_limit=[np.nan, np.nan, 99.0],
            names=["a", "b", "c"],
        )
        text = cd.describe()
        assert "a: 0 uncertain, 1 upper limits, detection limit known for 11 of 11 measured" in text
        assert "b: 0 uncertain\n" in text
        assert text.endswith("c: 0 uncertain, saturation limit known for 12 of 12 measured")
        # A censored variable also says what thresholds_known says; others say nothing.
        lines = dict(line.strip().split(": ", 1) for line in text.splitlines()[1:])
        assert lines["a"].endswith("11 measured, censoring reproducible in replicated data")
        assert "reproducible" not in lines["b"] and "reproducible" not in lines["c"]
        assert list(cd.thresholds_known) == [True, True, True]
        # Limits without the uncertainty of the other entries are counted, and the
        # known thresholds are then not presented as enough.
        sigma = np.full((12, 3), 0.5)
        sigma[0, 0] = 0.0
        with pytest.warns(UserWarning, match="Limits without a measurement uncertainty"):
            bare = CorrelationData(
                values,
                sigma=sigma,
                censoring=censoring,
                detection_limit=[1.0, np.nan, np.nan],
                names=["a", "b", "c"],
            )
        (line,) = [text for text in bare.describe().splitlines() if text.startswith("  a:")]
        assert "detection limit known for 11 of 11 measured" in line
        assert line.endswith(
            "1 limits without uncertainty, censoring not reproducible in replicated data"
        )
        assert not bare.thresholds_known[0]
        # Without the thresholds of the measured entries.
        plain = CorrelationData(values, censoring=censoring, names=["a", "b", "c"])
        assert "a: 0 uncertain, 1 upper limits, censoring not reproducible" in plain.describe()

    def test_objects_from_before_the_thresholds(self, values):
        # A CorrelationData pickled by pybaycor 0.3 has neither attribute.
        censoring = np.zeros((12, 3), dtype=int)
        censoring[0, 0] = -1
        censoring[1, 2] = 1
        new = CorrelationData(values, sigma=0.1, censoring=censoring)
        old = pickle.loads(pickle.dumps(new))
        del old.detection_limit, old.saturation_limit
        assert "detection_limit" not in vars(old) and "saturation_limit" not in vars(old)
        old = pickle.loads(pickle.dumps(old))  # as it comes out of an old pickle
        assert "detection_limit" not in vars(old)
        st = Standardisation(np.array([1.0, -2.0, 0.5]), np.array([2.0, 4.0, 0.5]))
        z = old.standardised(st)
        expected = new.standardised(st)
        np.testing.assert_array_equal(z.detection_limit, expected.detection_limit)
        np.testing.assert_array_equal(z.saturation_limit, expected.saturation_limit)
        np.testing.assert_array_equal(z.values, expected.values)
        # Unknown, except that a censored entry is its own threshold.
        np.testing.assert_array_equal(old.detection_limit, new.detection_limit)
        np.testing.assert_array_equal(old.saturation_limit, new.saturation_limit)
        assert old.detection_limit[0, 0] == old.upper[0, 0]
        assert np.isnan(old.detection_limit[1:, 0]).all()
        np.testing.assert_array_equal(old.thresholds_known, [False, True, False])
        assert old.describe() == new.describe()
        # Other missing attributes are still reported as missing.
        with pytest.raises(AttributeError, match="no attribute 'nonsense'"):
            _ = old.nonsense
        assert not hasattr(old, "__wrapped__")
        assert copy.deepcopy(old).detection_limit.shape == (12, 3)

    def test_standardised(self, values):
        censoring = np.zeros((12, 3), dtype=int)
        censoring[0, 0] = -1
        cd = CorrelationData(
            values,
            censoring=censoring,
            detection_limit=[1.0, np.nan, 0.5],
            saturation_limit=[np.nan, 99.0, np.nan],
        )
        st = Standardisation(np.array([1.0, -2.0, 0.5]), np.array([2.0, 4.0, 0.5]))
        z = cd.standardised(st)
        np.testing.assert_allclose(z.detection_limit[:, 0], 0.0)
        np.testing.assert_allclose(z.detection_limit[:, 2], 0.0)
        assert np.isnan(z.detection_limit[:, 1]).all()
        np.testing.assert_allclose(z.saturation_limit[:, 1], (99.0 + 2.0) / 4.0)
        assert np.isnan(z.saturation_limit[:, 0]).all()
        np.testing.assert_array_equal(z.thresholds_known, cd.thresholds_known)
        # An upper limit is still its own detection limit, and the original is untouched.
        assert z.detection_limit[0, 0] == z.upper[0, 0]
        z.detection_limit[0, 0] = 123.0
        assert cd.detection_limit[0, 0] == 1.0
