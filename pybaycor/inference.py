"""Inference back-ends.

:func:`fit_model` runs one of several algorithms on a model produced by
:func:`~pybaycor.model.build_model` and always returns an :class:`xarray.DataTree`
with a ``posterior`` group, so downstream code does not care which algorithm ran.

Available methods
-----------------
``"nuts"``
    Hamiltonian Monte Carlo (NUTS). The ``nuts_sampler`` argument picks the
    implementation: ``"pymc"`` (pure Python/numba), ``"nutpie"`` (Rust; the fastest CPU
    option and PyMC's default when installed), ``"numpyro"`` or ``"blackjax"`` (JAX;
    run on CPU, GPU or TPU depending on the installed ``jax`` build). The blackjax
    back-end is experimental: PyMC 6.3's wrapper is currently broken against released
    blackjax versions and pybaycor raises a descriptive error when it fails.
``"advi"`` / ``"fullrank_advi"``
    Automatic differentiation variational inference. Fast approximations; mean-field
    ADVI systematically under-estimates posterior correlations and widths and should
    be used for exploration only.
``"smc"``
    Sequential Monte Carlo with independent Metropolis-Hastings kernels. Robust to
    multimodality and provides the log marginal likelihood (``log_marginal_likelihood``
    in ``sample_stats``).
``"pathfinder"``
    Pathfinder variational inference from ``pymc-extras`` (optional dependency).
``"map"``
    Maximum a posteriori point estimate (returned as a one-draw posterior).

Missing values that were integrated out
---------------------------------------
For a model from :func:`~pybaycor.model.build_model` in which missing entries are
integrated out, :func:`fit_model` finishes by drawing those entries from their
conditional distribution, so that ``vals`` in the returned posterior holds posterior
draws of every true value whichever method ran (see
:func:`~pybaycor.model.impute_missing`). It recognises such a model by its constant
data ``integrated_out``, so a copy of the model, or one transformed with
``pymc.observe`` or ``pymc.do``, is treated in the same way.

``"pathfinder"`` needs one accommodation. The vectorised post-processing of
``pymc-extras`` (0.15) returns a deterministic that depends on no free variable
without its sample dimensions and then fails to build the trace. ``vals`` is such a
variable when no value is latent, and so is the correlation matrix of a model built
with ``independent=True`` (the null model of ``null_pvalue``), or any deterministic
whose inputs were fixed with ``pymc.observe`` or ``pymc.do``. For a model with a
variable of that kind the draws are transformed one at a time instead
(``vectorize_postprocessing=False``, unless the caller sets it), which gives the same
numbers.
"""

from __future__ import annotations

import contextlib
import traceback
import warnings
from collections.abc import Iterator
from typing import Any, Literal

import numpy as np
import pymc as pm
import xarray as xr
from pytensor.graph.traversal import ancestors

from .model import (
    _FAILED,
    _IMPUTATION_ERRORS,
    _NOT_IMPUTED,
    _PACKAGE_DIR,
    INTEGRATED_OUT_MASK,
    _check_fresh_mask,
    _empty_entries,
    _impute,
    _mark_vals,
    _model_mask,
    _store_mask,
)

__all__ = ["METHODS", "NUTS_SAMPLERS", "available_nuts_samplers", "fit_model"]

METHODS = ("nuts", "advi", "fullrank_advi", "smc", "pathfinder", "map")
NUTS_SAMPLERS = ("pymc", "nutpie", "numpyro", "blackjax")

Method = Literal["nuts", "advi", "fullrank_advi", "smc", "pathfinder", "map"]
NutsSampler = Literal["pymc", "nutpie", "numpyro", "blackjax"]


def _importable(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def available_nuts_samplers() -> list[str]:
    """Return the NUTS back-ends that can be used in this environment.

    Examples
    --------
    PyMC's own sampler is always available; the others depend on what is installed:

    >>> from pybaycor import available_nuts_samplers
    >>> "pymc" in available_nuts_samplers()
    True
    """
    out = ["pymc"]
    for name in ("nutpie", "numpyro", "blackjax"):
        if _importable(name):
            out.append(name)
    return out


@contextlib.contextmanager
def _blackjax_progress_bar_workaround() -> Iterator[None]:
    """Work around a PyMC 6.3 bug in its blackjax wrapper, for the duration of a call.

    ``pymc.sampling.jax._blackjax_inference_loop`` forwards ``progress_bar`` to
    :func:`blackjax.window_adaptation` before removing it from the keyword arguments,
    and blackjax passes unknown keywords on to the NUTS kernel, which rejects them.
    The keyword is dropped inside this context only; ``blackjax.window_adaptation`` is
    restored on exit so other users of blackjax in the process are unaffected.
    """
    import blackjax

    original = blackjax.window_adaptation

    def window_adaptation(*args: Any, **kwargs: Any) -> Any:
        kwargs.pop("progress_bar", None)
        return original(*args, **kwargs)

    blackjax.window_adaptation = window_adaptation
    try:
        yield
    finally:
        blackjax.window_adaptation = original


def _raised_inside_blackjax_wrapper(err: BaseException) -> bool:
    """Whether ``err`` was raised inside PyMC's JAX sampling code or blackjax itself."""
    for frame in traceback.extract_tb(err.__traceback__):
        path = frame.filename.replace("\\", "/")
        if "/blackjax/" in path or path.endswith("pymc/sampling/jax.py"):
            return True
    return False


def _map_to_datatree(point: dict[str, np.ndarray], model: pm.Model) -> xr.DataTree:
    """Wrap a MAP point as a one-chain, one-draw posterior with the model's dims."""
    import arviz as az

    data = {}
    dims = {}
    coords = {k: np.asarray(v) for k, v in model.coords.items()}
    for name, value in point.items():
        if name not in model.named_vars:
            continue
        value = np.asarray(value)
        data[name] = value[None, None, ...]
        var_dims = model.named_vars_to_dims.get(name)
        if var_dims is not None:
            dims[name] = [str(dd) for dd in var_dims]
    return az.from_dict({"posterior": data}, coords=coords, dims=dims)


#: Mixed into an integer seed to give the conditional draws of the integrated-out
#: values a random stream of their own (the digits spell nothing; any constant works).
_IMPUTATION_STREAM = 0x696D70757465


def _imputation_rng(random_seed: Any) -> np.random.Generator:
    """Random generator for the conditional draws that follow a fit seeded ``random_seed``.

    The sampler has consumed ``random_seed`` itself, so an integer (or a sequence of
    integers) must not seed the draws directly: they get the independent stream of the
    same seed with :data:`_IMPUTATION_STREAM` appended, which is reproducible. A
    :class:`numpy.random.Generator` was advanced by the sampler and is used as it is.
    """
    if random_seed is None or isinstance(random_seed, np.random.Generator):
        return np.random.default_rng(random_seed)
    if isinstance(random_seed, np.random.RandomState):
        return np.random.default_rng(random_seed.randint(2**31, size=4))
    if isinstance(random_seed, np.random.SeedSequence):
        return np.random.default_rng(random_seed.spawn(1)[0])
    if isinstance(random_seed, np.random.BitGenerator):
        return np.random.default_rng(random_seed)
    seeds = [int(v) for v in np.atleast_1d(np.asarray(random_seed)).ravel()]
    return np.random.default_rng([*seeds, _IMPUTATION_STREAM])


def _has_constant_deterministic(model: pm.Model) -> bool:
    """Whether a deterministic of ``model`` depends on none of its free variables.

    Such is ``vals`` when no value is latent (every missing entry is integrated out),
    and so are the correlation matrix of a model built with ``independent=True`` (an
    identity matrix) and any deterministic whose inputs ``pymc.observe`` or
    ``pymc.do`` fixed. The vectorised post-processing of Pathfinder in ``pymc-extras`` 0.15 gives a
    variable of this kind no sample dimensions and then cannot build the trace
    (``ValueError: ... more dims (4) given than existing ones (2)``).
    """
    free = set(model.free_RVs)
    return any(free.isdisjoint(ancestors([var])) for var in model.deterministics)


def _impute_after_fit(
    model: pm.Model, idata: xr.DataTree, *, impute: bool, draw: bool, random_seed: Any
) -> None:
    """Draw the integrated-out missing values of a model built by ``build_model``.

    The model says by itself whether it has any (its constant data ``integrated_out``),
    and the trace is given their mask if the algorithm did not store it. A failure that
    the trace or its numbers can cause must not cost the user the fit: a posterior
    without ``mu`` or ``cov`` (``var_names``), a ``vals`` or a stored mask without the
    expected dimensions, labels that do not match, a singular matrix. It is reported as
    a warning, and the entries stay as they are in the trace (``NaN``). Any other
    exception is a programming error and propagates.
    """
    if INTEGRATED_OUT_MASK not in model.named_vars:
        return
    try:
        has_vals = "vals" in idata["posterior"]
    except (KeyError, TypeError):
        has_vals = False
    if not has_vals:
        return
    if not impute:
        # Nothing is drawn, so nothing here can be reported as a failed draw: if the
        # mask cannot be stored the trace is still marked, and says why separately.
        try:
            _store_mask(idata, model)
        except (*_IMPUTATION_ERRORS, KeyError, TypeError) as err:
            warnings.warn(
                "The mask of the integrated-out missing values could not be stored in the "
                f"trace ({type(err).__name__}: {err}). Pass data and info to "
                "pybaycor.impute_missing to fill them in (without them it takes the "
                "entries of 'vals' that are NaN in every sample, with a warning).",
                UserWarning,
                skip_file_prefixes=(_PACKAGE_DIR,),
            )
        # The mask of the model may have been replaced (pymc.set_data), so the trace
        # is looked at as well: entries the model left empty are NaN in every sample.
        empty = _empty_entries(idata)
        if (_model_mask(model) != 0).any() or (empty is not None and empty.any()):
            with contextlib.suppress(*_IMPUTATION_ERRORS, KeyError, TypeError):
                _mark_vals(idata, _NOT_IMPUTED)
        return
    try:
        _store_mask(idata, model)
        _check_fresh_mask(idata)
        _impute(
            idata,
            rng=_imputation_rng(random_seed),
            draw=draw,
            robust="nu" in model.named_vars,
        )
    except _IMPUTATION_ERRORS as err:
        # Counted in the trace, not in the mask of the model, which may be the cause.
        empty = _empty_entries(idata)
        n_out = int((_model_mask(model) != 0).sum()) if empty is None else int(empty.sum())
        warnings.warn(
            f"The fit succeeded, but the {n_out} missing values that were integrated out "
            f"could not be drawn afterwards ({type(err).__name__}: {err}). They are NaN in "
            "'vals'; the other variables are unaffected. Once the cause is removed, "
            "pybaycor.impute_missing(idata) stores the draws.",
            UserWarning,
            skip_file_prefixes=(_PACKAGE_DIR,),
        )
        # Marking is what tells this trace from one that was never meant to be filled;
        # it must not turn the reported failure into an exception.
        with contextlib.suppress(*_IMPUTATION_ERRORS, KeyError, TypeError):
            _mark_vals(idata, _FAILED)


def fit_model(
    model: pm.Model,
    *,
    method: Method = "nuts",
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    nuts_sampler: NutsSampler | None = None,
    target_accept: float = 0.9,
    random_seed: int | np.random.Generator | None = None,
    progressbar: bool = True,
    vi_iterations: int = 30_000,
    impute: bool = True,
    **kwargs: Any,
) -> tuple[xr.DataTree, Any]:
    """Run inference on ``model``.

    If ``model`` integrates missing entries out (see
    :func:`~pybaycor.model.build_model`), their values are drawn from the conditional
    distribution after the fit and stored in ``vals``, so that ``vals`` holds posterior
    draws of every true value, as it does when the missing entries are sampled.
    Everything needed for this is in the model and the trace (see
    :func:`~pybaycor.model.impute_missing`); nothing has to be passed here, and the
    trace always gets the mask of those entries, ``constant_data["integrated_out"]``.
    A point estimate (``method="map"``) gets the conditional mean. If the draws cannot
    be made, because the trace lacks what they need (``var_names`` left ``mu`` or
    ``cov`` out, or ``vals`` does not have the dimensions ``point`` and ``feature``) or
    because of a numerical failure, the fit is still returned, with a warning, and
    those entries of ``vals`` are ``NaN``. The attribute ``integrated_out_values`` of
    ``vals`` says which of these happened: ``"conditional_draw"``,
    ``"conditional_mean"``, ``"failed"``, or ``"not_imputed"`` after ``impute=False``.

    Parameters
    ----------
    model : pymc.Model
        Model from :func:`~pybaycor.model.build_model`.
    method : {"nuts", "advi", "fullrank_advi", "smc", "pathfinder", "map"}
        Inference algorithm (see the module docstring).
    draws : int
        Posterior draws per chain (NUTS, SMC) or in total (variational methods).
    tune : int
        Warm-up iterations per chain (NUTS only).
    chains : int
        Number of chains (NUTS, SMC).
    nuts_sampler : {"pymc", "nutpie", "numpyro", "blackjax"}, optional
        NUTS implementation. ``None`` uses ``nutpie`` if installed, else ``pymc``.
    target_accept : float
        Target acceptance statistic for NUTS step-size adaptation.
    random_seed : int or numpy.random.Generator, optional
        Seed for reproducibility.
    progressbar : bool
        Show progress bars.
    vi_iterations : int
        Optimisation steps for the variational methods.
    impute : bool, default True
        Draw the integrated-out missing values after the fit. With ``False`` they
        stay ``NaN`` in ``vals``, which is enough when only the population parameters
        are of interest; :func:`~pybaycor.model.impute_missing` fills them in later.
    **kwargs
        Passed through to the underlying PyMC function (:func:`pymc.sample`,
        :func:`pymc.fit`, :func:`pymc.sample_smc`, ...).

    Returns
    -------
    idata : xarray.DataTree
        The posterior (and sample statistics where available). For models with
        integrated-out missing entries, ``idata["posterior"]["vals"]`` carries the
        attribute ``integrated_out_values`` once they are filled in:
        ``"conditional_draw"`` or, for ``method="map"``, ``"conditional_mean"``.
    extra : object or None
        Algorithm-specific object: the :class:`pymc.Approximation` for variational
        methods, the raw point for ``"map"``, ``None`` otherwise.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}; got {method!r}")
    idata, extra = _run(
        model,
        method=method,
        draws=draws,
        tune=tune,
        chains=chains,
        nuts_sampler=nuts_sampler,
        target_accept=target_accept,
        random_seed=random_seed,
        progressbar=progressbar,
        vi_iterations=vi_iterations,
        **kwargs,
    )
    _impute_after_fit(model, idata, impute=impute, draw=method != "map", random_seed=random_seed)
    return idata, extra


def _run(
    model: pm.Model,
    *,
    method: str,
    draws: int,
    tune: int,
    chains: int,
    nuts_sampler: str | None,
    target_accept: float,
    random_seed: Any,
    progressbar: bool,
    vi_iterations: int,
    **kwargs: Any,
) -> tuple[xr.DataTree, Any]:
    """Run the chosen algorithm; see :func:`fit_model`."""
    if method == "nuts":
        if nuts_sampler is None:
            nuts_sampler = "nutpie" if _importable("nutpie") else "pymc"
        if nuts_sampler not in NUTS_SAMPLERS:
            raise ValueError(f"nuts_sampler must be one of {NUTS_SAMPLERS}; got {nuts_sampler!r}")
        if nuts_sampler != "pymc" and not _importable(nuts_sampler):
            extra = "jax" if nuts_sampler == "numpyro" else nuts_sampler
            raise ImportError(
                f"nuts_sampler={nuts_sampler!r} requires the '{nuts_sampler}' package; "
                f"install pybaycor[{extra}]"
            )
        workaround = (
            _blackjax_progress_bar_workaround()
            if nuts_sampler == "blackjax"
            else contextlib.nullcontext()
        )
        try:
            with workaround, model:
                idata = pm.sample(
                    draws=draws,
                    tune=tune,
                    chains=chains,
                    nuts_sampler=nuts_sampler,
                    target_accept=target_accept,
                    random_seed=random_seed,
                    progressbar=progressbar,
                    **kwargs,
                )
        except (TypeError, ValueError, AttributeError) as err:
            if nuts_sampler != "blackjax" or not _raised_inside_blackjax_wrapper(err):
                raise
            raise RuntimeError(
                "The blackjax back-end failed inside PyMC's blackjax wrapper. PyMC 6.3 and "
                "current blackjax/JAX releases are not compatible with each other; use "
                "nuts_sampler='numpyro' for a JAX sampler or 'nutpie' for the fastest CPU "
                f"sampler. Original error: {err}"
            ) from err
        return idata, None

    if method in ("advi", "fullrank_advi"):
        if method == "advi":
            warnings.warn(
                "Mean-field ADVI under-estimates posterior correlations; prefer "
                "method='fullrank_advi' or NUTS for final results.",
                UserWarning,
                stacklevel=3,
            )
        with model:
            approx = pm.fit(
                n=vi_iterations,
                method=method,
                random_seed=random_seed,
                progressbar=progressbar,
                **kwargs,
            )
            idata = approx.sample(draws, random_seed=random_seed)
        return idata, approx

    if method == "smc":
        with model:
            idata = pm.sample_smc(
                draws=draws,
                chains=chains,
                random_seed=random_seed,
                progressbar=progressbar,
                **kwargs,
            )
        return idata, None

    if method == "pathfinder":
        if not _importable("pymc_extras"):
            raise ImportError("method='pathfinder' requires pymc-extras; install pybaycor[extras]")
        import pymc_extras as pmx

        if _has_constant_deterministic(model):
            kwargs.setdefault("vectorize_postprocessing", False)
        with model:
            idata = pmx.fit(
                method="pathfinder",
                num_draws=draws,
                random_seed=random_seed,
                progressbar=progressbar,
                **kwargs,
            )
        return idata, None

    # method == "map"
    with model:
        point = pm.find_MAP(progressbar=progressbar, **kwargs)
    return _map_to_datatree(point, model), point
