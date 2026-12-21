"""Level and power of the PIT check of ``plot_ppc``, measured by simulation.

These tests are statistical: each simulates many data sets, runs the PIT check on
them and counts how often it rejects. They are part of the slow suite. No model is
sampled: one variable with a Normal model stands in for the fit, with the posterior
of its mean and standard deviation under a prior that is flat in the mean and in the
logarithm of the standard deviation. Without censoring that posterior is drawn
exactly; with censored entries it is drawn from a grid.

The rates the tests measure are printed at the end of the test run ("PIT
calibration"), and are the source of the figures quoted in the documentation of
:func:`pybaycor.plotting.plot_ppc`. ``PYBAYCOR_PIT_SCALE`` multiplies the number of
trials (6 for the figures in the documentation, which takes about a quarter of an
hour on one core); the bounds of the assertions follow the number of trials.
"""

from __future__ import annotations

import functools
import os

import numpy as np
import pytest
import xarray as xr
from scipy import stats

import conftest
from pybaycor.plotting import (
    PPC_PIT_SINGLE_DRAWS,
    _combined_p_value,
    _ppc_pit_test,
)

pytestmark = pytest.mark.slow

SCALE = float(os.environ.get("PYBAYCOR_PIT_SCALE", "1"))
#: Level at which the rejections are counted.
ALPHA = 0.05
#: Sizes of the level cases: points, replicated data sets, reference data sets of a
#: posterior draw. Small and large data sets, few and many replicated data sets.
LEVEL_SIZES = ((40, 60, 39), (40, 200, 39), (200, 60, 39), (200, 200, 39))
FRACTIONS = (0.0, 0.10, 0.40, 0.80)


def trials(n: int) -> int:
    return max(4, round(n * SCALE))


def report(line: str) -> None:
    conftest.PIT_REPORT.append(line)


def at_most(n: int, rate: float, tail: float = 0.001) -> int:
    """A count that Binomial(n, rate) exceeds with probability ``tail``."""
    return int(stats.binom.ppf(1 - tail, n, rate))


def at_least(n: int, rate: float) -> int:
    """A count that Binomial(n, rate) falls below with probability 0.001."""
    return int(stats.binom.ppf(0.001, n, rate))


# ----------------------------------------------------------------------- the stand-in
def simulated_data(rng, kind, n):
    """A data set of ``n`` points: from the model (``"normal"``, ``"scale"``) or not."""
    if kind in ("normal", "scale"):
        return rng.normal(size=n)
    if kind == "t3":
        return rng.standard_t(3, size=n)
    if kind == "t5":
        return rng.standard_t(5, size=n)
    if kind == "lognormal":
        return rng.lognormal(0.0, 0.5, size=n)
    if kind == "outliers":  # 5% of the points with five times the scatter
        return rng.normal(size=n) * np.where(rng.uniform(size=n) < 0.05, 5.0, 1.0)
    raise ValueError(kind)


def posterior_draws(rng, obs, censored, limit, size):
    """Draws of the mean and the standard deviation of a Normal model fitted to ``obs``.

    The prior is flat in the mean and in the logarithm of the standard deviation.
    ``censored`` marks the entries that are upper limits at ``limit``, which
    contribute the probability of a value below the limit.
    """
    measured = obs[~censored]
    n, m = measured.size, int(censored.sum())
    mean = measured.mean() if n else limit
    ss = float(np.sum((measured - mean) ** 2))
    if m == 0:
        var = ss / rng.chisquare(n - 1, size=size)
        return mean + np.sqrt(var / n) * rng.normal(size=size), np.sqrt(var)

    def log_posterior(mu, log_sd):
        sd = np.exp(log_sd)
        return (
            -n * log_sd
            - (ss + n * (mean - mu) ** 2) / (2 * sd**2)
            + m * stats.norm.logcdf((limit - mu) / sd)
        )

    # A coarse grid that holds any posterior of standard Normal data, then twice a
    # finer one of six standard deviations around the mean found on the grid before
    # (no narrower than six of its steps, should one cell hold all the weight).
    grid = [np.linspace(-8.0, 5.0, 131), np.linspace(-2.5, 2.5, 101)]
    for refinement in range(3):
        weight = log_posterior(grid[0][:, None], grid[1][None, :])
        weight = np.exp(weight - weight.max())
        weight /= weight.sum()
        if refinement == 2:
            break
        for axis in (0, 1):
            marginal = weight.sum(axis=1 - axis)
            centre = np.sum(marginal * grid[axis])
            width = np.sqrt(np.sum(marginal * (grid[axis] - centre) ** 2))
            width = max(width, grid[axis][1] - grid[axis][0])
            grid[axis] = np.linspace(centre - 6 * width, centre + 6 * width, 121)
    cell = rng.choice(weight.size, size=size, p=weight.ravel())
    i, j = np.unravel_index(cell, weight.shape)
    step = [grid[0][1] - grid[0][0], grid[1][1] - grid[1][0]]
    jitter = rng.uniform(-0.5, 0.5, size=(2, size))
    return grid[0][i] + jitter[0] * step[0], np.exp(grid[1][j] + jitter[1] * step[1])


def replicated(rng, mean, sd, censored, limit):
    """One replicated data set per entry of ``mean`` and ``sd``.

    The rule of ``sample_posterior_predictive``: an entry that is censored in the
    input is censored again, and recorded at its limit, where its replicate falls
    below the limit; the measured entries are replicated freely.
    """
    rep = mean[:, None] + sd[:, None] * rng.normal(size=(mean.size, censored.size))
    if censored.any():
        rep = np.where(censored & (rep < limit), limit, rep)
    return rep


def pit_result(obs, rep, rng, **kwargs):
    """The result of the PIT check of one variable against its replicated data sets."""
    n_rep, n = rep.shape
    coords = {"p": np.arange(n)}
    tree = xr.DataTree.from_dict(
        {
            "posterior_predictive": xr.Dataset(
                {"v": (("chain", "draw", "p"), rep[None])},
                coords={"chain": [0], "draw": np.arange(n_rep), **coords},
            ),
            "observed_data": xr.Dataset({"v": (("p",), obs)}, coords=coords),
        }
    )
    return _ppc_pit_test(tree, {"v": rng}, **kwargs)[1]["v"]


def censored_data(rng, kind, n, fraction):
    """A data set with an upper limit at the ``fraction`` quantile of the model.

    The limit is a fixed number, the quantile of the standard Normal distribution,
    not a quantile of the sample: the number of censored entries varies from data
    set to data set, as it does for a detection limit.
    """
    obs = simulated_data(rng, kind, n)
    limit = float(stats.norm.ppf(fraction)) if fraction > 0 else -np.inf
    censored = obs < limit
    return np.where(censored, limit, obs), censored, limit


def uncalibrated(rng, obs, censored, limit, n_rep, inflate=1.0):
    """The p-value of ``calibration="none"``: one posterior draw per replicated data set."""
    mean, sd = posterior_draws(rng, obs, censored, limit, n_rep)
    rep = replicated(rng, mean, inflate * sd, censored, limit)
    return pit_result(obs, rep, rng).statistic


def single_draw(rng, obs, censored, limit, n_rep, n_ref, inflate=1.0, n_draws=PPC_PIT_SINGLE_DRAWS):
    """The p-values of ``calibration="single_draw"``, one per posterior draw."""
    mean, sd = posterior_draws(rng, obs, censored, limit, n_draws)
    p_values = np.empty(n_draws)
    for k in range(n_draws):
        rep = replicated(
            rng, np.full(n_rep, mean[k]), np.full(n_rep, inflate * sd[k]), censored, limit
        )
        p_values[k] = pit_result(obs, rep, rng, n_reference=n_ref).p_value
    return p_values


@functools.cache
def simulated_case(kind, n, n_rep, n_ref, fraction, n_trials):
    """The p-values of ``n_trials`` data sets: uncalibrated, and of each single draw."""
    seed = [20261221, n, n_rep, n_ref, round(1000 * fraction), sum(map(ord, kind))]
    rng = np.random.default_rng(seed)
    inflate = 1.25 if kind == "scale" else 1.0
    none = np.empty(n_trials)
    draws = np.empty((n_trials, PPC_PIT_SINGLE_DRAWS))
    for trial in range(n_trials):
        obs, censored, limit = censored_data(rng, kind, n, fraction)
        none[trial] = uncalibrated(rng, obs, censored, limit, n_rep, inflate)
        draws[trial] = single_draw(rng, obs, censored, limit, n_rep, n_ref, inflate)
    return none, draws


def rejections(none, draws):
    """Numbers of trials rejected at ``ALPHA`` by each way of obtaining a p-value."""
    combined = np.array([_combined_p_value(row) for row in draws])
    return {
        "none": int(np.sum(none <= ALPHA)),
        "one draw": int(np.sum(draws[:, 0] <= ALPHA)),
        "single_draw": int(np.sum(combined <= ALPHA)),
        "twice the mean": int(np.sum(np.minimum(1.0, 2 * draws.mean(axis=1)) <= ALPHA)),
    }


def describe(label, counts, n_trials):
    rates = ", ".join(f"{name} {count}/{n_trials}" for name, count in counts.items())
    report(f"{label}: rejected at {ALPHA}: {rates}")


# ------------------------------------------------------------------------------ level
@pytest.mark.parametrize("fraction", FRACTIONS)
def test_level_for_a_correct_fitted_model(fraction):
    """A correct model is rejected at 0.05 in at most 5% of the data sets.

    Four sizes of problem for each fraction of censored entries. The counts of the
    four are added, and the bound is the nominal number, 5% of the trials: a check
    with a true level of 10% exceeds it with probability 0.96 for 120 trials. That
    it is not exceeded by chance rests on the checks being conservative: twice the
    median of nine p-values rejects far less often than any one of them, and the
    uncalibrated p-value of a fitted model is too large.
    """
    n_trials = trials(30)
    total = {"none": 0, "one draw": 0, "single_draw": 0, "twice the mean": 0}
    for n, n_rep, n_ref in LEVEL_SIZES:
        counts = rejections(*simulated_case("normal", n, n_rep, n_ref, fraction, n_trials))
        describe(
            f"level, {fraction:.0%} censored, {n} points, {n_rep} replicates", counts, n_trials
        )
        for name, count in counts.items():
            total[name] += count
    pooled = len(LEVEL_SIZES) * n_trials
    describe(f"level, {fraction:.0%} censored, all sizes", total, pooled)
    assert total["single_draw"] <= ALPHA * pooled
    assert total["none"] <= ALPHA * pooled
    # A single draw is not conservative without censoring, so its bound allows for
    # the scatter of a count with the nominal rate (see the pooled test).
    assert total["one draw"] <= at_most(pooled, ALPHA)


def test_level_of_one_posterior_draw_is_the_nominal_one():
    """The p-value of one posterior draw is a valid p-value, and not a trivial one.

    All the level cases together (480 trials at the default scale). The bound, the
    count that a rate of 5% exceeds with probability 0.01, is exceeded by a rate of
    10% with probability 0.96. Without censoring the p-value is uniform: its median
    is near one half, and the check rejects at about the nominal rate, not never.
    """
    n_trials = trials(30)
    first = {
        fraction: np.concatenate(
            [
                simulated_case("normal", n, n_rep, n_ref, fraction, n_trials)[1][:, 0]
                for n, n_rep, n_ref in LEVEL_SIZES
            ]
        )
        for fraction in FRACTIONS
    }
    everything = np.concatenate(list(first.values()))
    report(
        f"level of one posterior draw, all cases: {np.sum(everything <= ALPHA)}/"
        f"{everything.size} at {ALPHA}, {np.sum(everything <= 0.1)}/{everything.size} at 0.1; "
        "median p by fraction censored: "
        + ", ".join(f"{fraction:.0%} {np.median(p):.2f}" for fraction, p in first.items())
    )
    assert np.sum(everything <= ALPHA) <= at_most(everything.size, ALPHA, tail=0.01)
    assert np.sum(everything <= 0.1) <= at_most(everything.size, 0.1, tail=0.01)
    exact = first[0.0]
    assert abs(np.median(exact) - 0.5) < 4 * 0.5 / np.sqrt(exact.size)
    assert np.sum(exact <= 0.1) >= at_least(exact.size, 0.1)


@pytest.mark.skipif(SCALE < 5, reason="the default settings are slow: PYBAYCOR_PIT_SCALE=6")
@pytest.mark.parametrize("fraction", [0.0, 0.40])
def test_level_with_the_default_settings(fraction):
    """500 replicated data sets and 99 reference data sets per draw, as by default."""
    n_trials = trials(20)
    counts = rejections(*simulated_case("normal", 100, 500, 99, fraction, n_trials))
    describe(f"level, {fraction:.0%} censored, 100 points, 500 replicates", counts, n_trials)
    assert counts["single_draw"] <= ALPHA * n_trials
    assert counts["one draw"] <= at_most(n_trials, ALPHA)


# ------------------------------------------------------------------------------ power
#: Rates of rejection at 0.05 measured in 180 trials (a run with
#: PYBAYCOR_PIT_SCALE=6), from which the bounds of the power test are derived. A
#: rate measured as 100% is entered as 98%.
POWER = {
    "t3": {"none": 0.92, "one draw": 0.91, "single_draw": 0.88},
    "t5": {"none": 0.20, "one draw": 0.37, "single_draw": 0.14},
    "lognormal": {"none": 0.98, "one draw": 0.98, "single_draw": 0.98},
    "outliers": {"none": 0.89, "one draw": 0.89, "single_draw": 0.85},
    "scale": {"none": 0.98, "one draw": 0.86, "single_draw": 0.94},
}


@pytest.mark.parametrize("kind", list(POWER))
def test_power_against_a_wrong_model(kind):
    """How often a wrong model is rejected at 0.05, with 300 points.

    A Normal model fitted to data from a Student-t distribution with 3 or 5 degrees of
    freedom, from a lognormal distribution, or with 5% of outliers of five times the
    scatter; and replicated data sets with 1.25 times the scatter of the posterior
    draw. The alternatives are mild on purpose, so that a loss of power shows. Each
    bound is the count that the rate measured in 180 trials falls below with
    probability 0.001: with 30 trials, 22 of 30 for a rate of 92% and 4 of 30 for one
    of 37%. For the two lowest rates, those of ``"none"`` and ``"single_draw"``
    against 5 degrees of freedom (20% and 14%), that count is 0; there the bound is
    one rejection, which a check that had lost its power would miss and which rates
    of 20% and 14% miss with probability 0.001 and 0.01.
    """
    n_trials = trials(30)
    counts = rejections(*simulated_case(kind, 300, 200, 39, 0.0, n_trials))
    describe(f"power, {kind}, 300 points, 200 replicates", counts, n_trials)
    for name, rate in POWER[kind].items():
        assert counts[name] >= max(1, at_least(n_trials, rate)), name


# ------------------------------------------------------------------------------ refit
def refit_p_value(rng, kind, n, n_rep, n_reference):
    """The scheme of ``calibration="refit"`` with the exact posterior in place of a fit.

    The statistic of the input against replicates from its posterior is ranked among
    those of ``n_reference`` data sets replicated from that posterior, each against
    replicates from the posterior fitted to it.
    """
    nothing = np.zeros(n, dtype=bool)
    obs = simulated_data(rng, kind, n)
    mean, sd = posterior_draws(rng, obs, nothing, -np.inf, n_reference)
    reference = np.empty(n_reference)
    for k, data in enumerate(replicated(rng, mean, sd, nothing, -np.inf)):
        reference[k] = uncalibrated(rng, data, nothing, -np.inf, n_rep)
    again, sd_again = posterior_draws(rng, obs, nothing, -np.inf, n_rep)
    rep = replicated(rng, again, sd_again, nothing, -np.inf)
    result = pit_result(obs, rep, rng, reference={"v": reference})
    return result.p_value, result.statistic


#: Rates measured in 90 trials (a run with PYBAYCOR_PIT_SCALE=6), as for POWER.
REFIT_POWER = {"t3": 0.98, "t5": 0.81}


def test_refit_calibration_restores_the_level_and_the_power():
    """Ranking among refits corrects the uncalibrated p-value: level and power.

    With 39 refits the p-value is a multiple of 0.025. For data from the model it is
    uniform: at most 0.05 in about 5% of the data sets and at most 0.5 in about half
    of them, where the uncalibrated one is never that small. The bounds are the
    counts that the nominal rates exceed, or fall below, with probability 0.001. For
    data from a Student-t distribution the bounds follow from the rates measured in
    90 trials, as in the test above.
    """
    rng = np.random.default_rng(20261223)
    n_level = trials(40)
    level = np.array([refit_p_value(rng, "normal", 50, 100, 39) for _ in range(n_level)])
    report(
        f"refit, level, 50 points, 100 replicates, 39 refits: {np.sum(level[:, 0] <= ALPHA)}/"
        f"{n_level} at {ALPHA}, {np.sum(level[:, 0] <= 0.5)}/{n_level} at 0.5 "
        f"(uncalibrated: {np.sum(level[:, 1] <= ALPHA)}/{n_level} at {ALPHA})"
    )
    assert np.sum(level[:, 0] <= ALPHA) <= at_most(n_level, ALPHA)
    assert at_least(n_level, 0.5) <= np.sum(level[:, 0] <= 0.5) <= at_most(n_level, 0.5)
    n_power = trials(15)
    for kind, rate in REFIT_POWER.items():
        power = np.array([refit_p_value(rng, kind, 300, 200, 39) for _ in range(n_power)])
        report(
            f"refit, power, {kind}, 300 points, 200 replicates, 39 refits: "
            f"{np.sum(power[:, 0] <= ALPHA)}/{n_power} at {ALPHA} "
            f"(uncalibrated: {np.sum(power[:, 1] <= ALPHA)}/{n_power})"
        )
        assert np.sum(power[:, 0] <= ALPHA) >= at_least(n_power, rate)
        # ...and more often than the uncalibrated p-value does.
        assert np.sum(power[:, 0] <= ALPHA) >= np.sum(power[:, 1] <= ALPHA)


# ------------------------------------------------------------------------------ seeds
@pytest.mark.parametrize(
    ("kind", "fraction"), [("normal", 0.0), ("normal", 0.40), ("t5", 0.0), ("t3", 0.0)]
)
def test_spread_of_the_p_value_over_seeds(kind, fraction):
    """How much the p-value of one data set depends on the seed.

    One data set of 300 points and 12 seeds. With a given set of replicated data sets
    (``ppc=``) only the numbers that break the ties of censored entries differ; when
    the replicated data sets are simulated anew, they differ as well.
    """
    rng = np.random.default_rng([20261224, round(1000 * fraction), sum(map(ord, kind))])
    obs, censored, limit = censored_data(rng, kind, 300, fraction)
    mean, sd = posterior_draws(rng, obs, censored, limit, 500)
    rep = replicated(rng, mean, sd, censored, limit)
    n_seeds = min(trials(12), 30)
    fixed = np.array([pit_result(obs, rep, rng).statistic for _ in range(n_seeds)])
    anew = np.array([uncalibrated(rng, obs, censored, limit, 500) for _ in range(n_seeds)])
    draws = np.array([single_draw(rng, obs, censored, limit, 200, 59) for _ in range(n_seeds)])
    combined = np.array([_combined_p_value(row) for row in draws])

    def spread(p):
        return f"{p.min():.3f} to {p.max():.3f} (median {np.median(p):.3f})"

    report(
        f"seeds, {kind}, {fraction:.0%} censored, 300 points: uncalibrated with a given "
        f"ppc {spread(fixed)}; uncalibrated, simulated anew {spread(anew)}; single_draw "
        f"{spread(combined)}; one draw {spread(draws[:, 0])}"
    )
    # With given replicated data sets only the position of each entry within the
    # step of its rank is random, which matters less than the replicated data sets.
    assert np.ptp(fixed) <= max(np.ptp(anew), 0.05)
