# ruff: noqa
"""Temporary diagnostic (to be removed): is the LKJ prior PyMC implements the one the
Bayes factor assumes, and why did NUTS miss its second moment for four variables?"""

import warnings

import arviz as az
import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
from pymc.distributions.multivariate import _LKJCholeskyCov
from scipy import stats as sps

warnings.filterwarnings("ignore")
print("pymc", pm.__version__, "pytensor", pytensor.__version__, "arviz", az.__version__)


def pairs(n):
    return list(zip(*np.triu_indices(n, 1), strict=True))


# ---- (b) the log-density, without NUTS ------------------------------------------------
def density_check(n, eta, size, rng, random_sd):
    sd_dist = pm.HalfCauchy.dist(beta=2.5, shape=(n,))
    rv = _LKJCholeskyCov.dist(n=n, eta=eta, sd_dist=sd_dist)
    v = pt.vector("v")
    logp = pytensor.function([v], pm.logp(rv, v))
    tril = np.tril_indices(n)
    logw, analytic, corr = np.empty(size), np.empty(size), np.empty((size, n, n))
    for s in range(size):
        L = np.zeros((n, n))
        L[0, 0] = 1.0
        ana = 0.0
        for i in range(1, n):
            u = rng.normal(size=i + 1)
            u /= np.linalg.norm(u)
            u[-1] = abs(u[-1])
            L[i, : i + 1] = u
            ana += (2 * eta - 2 + n - i) * np.log(u[-1])
        sd = sps.halfcauchy(scale=2.5).rvs(n, random_state=rng) if random_sd else np.ones(n)
        lq = sps.halfcauchy(scale=2.5).logpdf(sd).sum()
        lw = float(logp((sd[:, None] * L)[tril])) + np.sum(np.arange(n) * np.log(sd)) - lq
        logw[s], analytic[s], corr[s] = lw, ana, L @ L.T
    diff = logw - analytic
    w = np.exp(logw - logw.max())
    w /= w.sum()
    a = eta - 1 + n / 2
    m2 = [float(np.sum(w * corr[:, i, j] ** 2)) for i, j in pairs(n)]
    print(
        f"density n={n} eta={eta} random_sd={random_sd}: log w(PyMC) - log w(LKJ) has "
        f"range {np.ptp(diff):.2e} (constant {diff.mean():.4f}); weighted E[r^2] "
        f"{np.round(m2, 4)} against {1 / (2 * a + 1):.4f}; ESS {1 / np.sum(w**2):.0f}",
        flush=True,
    )


rng = np.random.default_rng(5)
for n, eta in [(2, 1.0), (3, 2.0), (4, 1.0), (4, 2.0), (5, 1.0), (5, 2.0), (8, 1.0), (8, 2.0)]:
    for random_sd in (False, True):
        density_check(n, eta, 20000, rng, random_sd)

# ---- PyMC's forward sampler ------------------------------------------------------------
for n, eta in [(3, 2.0), (4, 1.0), (5, 1.0)]:
    a = eta - 1 + n / 2
    draws = pm.draw(pm.LKJCorr.dist(n=n, eta=eta), draws=40000, random_seed=3)
    print(f"pm.draw LKJCorr n={n} eta={eta}: shape {draws.shape}; target {1 / (2 * a + 1):.4f}")
    if draws.ndim == 3:
        print("   E[r^2]", [round(float(np.mean(draws[:, i, j] ** 2)), 4) for i, j in pairs(n)])
    packed = pm.draw(
        _LKJCholeskyCov.dist(n=n, eta=eta, sd_dist=pm.HalfNormal.dist(1.0, shape=(n,))),
        draws=40000,
        random_seed=4,
    )
    L = np.zeros((packed.shape[0], n, n))
    L[:, *np.tril_indices(n)] = packed
    cov = L @ L.transpose(0, 2, 1)
    sd = np.sqrt(np.einsum("sii->si", cov))
    r = cov / sd[:, :, None] / sd[:, None, :]
    print(
        "   pm.draw LKJCholeskyCov E[r^2]",
        [round(float(np.mean(r[:, i, j] ** 2)), 4) for i, j in pairs(n)],
    )


# ---- (a) NUTS ---------------------------------------------------------------------------
def batch_se(x, size=100):
    # x: chains x draws. Standard error of the mean from batch means.
    nb = x.shape[1] // size
    means = x[:, : nb * size].reshape(x.shape[0], nb, size).mean(axis=2).ravel()
    return float(means.std(ddof=1) / np.sqrt(means.size))


def nuts(n, eta, sd_name, seed, target_accept, draws=3000, sampler="pymc"):
    sd_dist = {
        "halfcauchy": lambda: pm.HalfCauchy.dist(beta=2.5, shape=(n,)),
        "halfnormal": lambda: pm.HalfNormal.dist(sigma=1.0, shape=(n,)),
        "exponential": lambda: pm.Exponential.dist(lam=1.0, shape=(n,)),
    }[sd_name]()
    with pm.Model():
        pm.LKJCholeskyCov("chol", n=n, eta=eta, sd_dist=sd_dist, compute_corr=True)
        idata = pm.sample(
            draws=draws,
            tune=1000,
            chains=4,
            cores=1,
            random_seed=seed,
            nuts_sampler=sampler,
            progressbar=False,
            compute_convergence_checks=False,
            target_accept=target_accept,
        )
    corr = idata["posterior"]["chol_corr"].to_numpy()
    try:
        div = int(idata["sample_stats"]["diverging"].to_numpy().sum())
    except Exception as err:  # diagnostic only
        div = repr(err)
    a = eta - 1 + n / 2
    target = 1 / (2 * a + 1)
    print(
        f"NUTS n={n} eta={eta} sd={sd_name} seed={seed} ta={target_accept} draws={draws} "
        f"sampler={sampler}: divergences {div}; target E[r^2] {target:.4f}"
    )
    for i, j in pairs(n):
        r = corr[:, :, i, j]
        se = batch_se(r**2)
        per_chain = np.round((r**2).mean(axis=1), 3)
        try:
            ess = float(az.ess(r))
            rhat = float(az.rhat(r))
            ess2 = float(az.ess(r**2))
        except Exception:  # diagnostic only
            ess = rhat = ess2 = float("nan")
        print(
            f"   ({i},{j}) mean {r.mean():+.4f} E[r^2] {np.mean(r**2):.4f} +- {se:.4f} "
            f"({(np.mean(r**2) - target) / se:+.1f} se) per chain {per_chain} "
            f"ess {ess:.0f} ess(r^2) {ess2:.0f} rhat {rhat:.3f}",
            flush=True,
        )
    stds = idata["posterior"]["chol_stds"].to_numpy()
    print(f"   scales: median {np.median(stds):.2f}, max {stds.max():.3g}, min {stds.min():.3g}")


for seed in (17, 1, 2, 3):
    nuts(4, 1.0, "halfcauchy", seed, 0.95)
nuts(4, 1.0, "halfcauchy", 17, 0.99)
nuts(4, 1.0, "halfcauchy", 17, 0.8)
for seed in (17, 1, 2):
    nuts(4, 1.0, "halfnormal", seed, 0.95)
nuts(4, 1.0, "exponential", 17, 0.95)
nuts(4, 1.0, "halfnormal", 5, 0.95, draws=12000)
nuts(3, 2.0, "halfcauchy", 17, 0.95)
nuts(2, 1.0, "halfnormal", 17, 0.95)
nuts(5, 2.0, "halfnormal", 17, 0.95)
try:
    nuts(4, 1.0, "halfcauchy", 17, 0.95, sampler="nutpie")
    nuts(4, 1.0, "halfnormal", 17, 0.95, sampler="nutpie")
except Exception as err:  # diagnostic only
    print("nutpie failed:", repr(err))
