"""Draw the plate diagram of the pybaycor model shown in ``docs/model.md``.

The diagram is described by data (:data:`NODES`, :data:`EDGES`), not drawn freehand.
That description is used twice:

* ``docs/conf.py`` calls :func:`draw` on every documentation build, so the figure in
  the documentation always corresponds to the description in this file;
* ``tests/test_model_diagram.py`` compares the description with the PyMC models that
  :func:`pybaycor.build_model` actually builds: every variable of those models must
  belong to a node, every dependency between them must be an edge, and the priors
  quoted in the figure must be the package defaults. Changing the model without
  updating this file therefore fails the test suite.

Only matplotlib is needed to draw the figure. Run ``python scripts/model_diagram.py
out.svg`` to write it by hand.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

__all__ = ["EDGES", "NODES", "NOT_SHOWN", "Node", "draw"]


@dataclass(frozen=True)
class Node:
    """One node of the diagram and the model variables it stands for.

    Parameters
    ----------
    key : str
        Identifier used in :data:`EDGES`.
    label : str
        Symbol drawn inside the node (matplotlib mathtext).
    kind : {"latent", "observed", "fixed"}
        Inferred quantity, data, or known input.
    xy : tuple of float
        Position of the centre of the node.
    note : str
        Text drawn next to the node: its meaning and, for parameters, the default prior.
    note_side : {"above", "below", "left", "right"}
        Where the note goes (known inputs always have it under their symbol).
    option : str
        The argument that switches the node on; empty if it is always present. Optional
        nodes are drawn dashed.
    sources : tuple of str
        Names of the free random variables of the PyMC model that realise this node.
    terms : tuple of str
        Names of the model variables (random variables or potentials) whose density is
        the conditional distribution of this node given its parents.
    term_prefixes : tuple of str
        Prefixes of further such variables, for those whose number and full names depend
        on the data (one variable per missingness pattern).
    reported : tuple of str
        Names of the deterministic trace variables that report this node.
    """

    key: str
    label: str
    kind: str
    xy: tuple[float, float]
    note: str = ""
    note_side: str = "above"
    option: str = ""
    sources: tuple[str, ...] = ()
    terms: tuple[str, ...] = ()
    term_prefixes: tuple[str, ...] = ()
    reported: tuple[str, ...] = ()


NODES: tuple[Node, ...] = (
    Node(
        "mu",
        r"$\mu$",
        "latent",
        (1.7, 4.3),
        note="means\nNormal(0, 5)",
        sources=("mu_z",),
        reported=("mu",),
    ),
    Node(
        "s",
        r"$s$",
        "latent",
        (3.2, 4.3),
        note="scales\nHalfCauchy(2.5)",
        # With the LKJ prior the scales and the correlations are one packed variable;
        # the null model of null_pvalue() has the scales alone.
        sources=("chol_z", "stds_z"),
        reported=("chol_stds", "cov"),
    ),
    Node(
        "R",
        r"$\mathbf{R}$",
        "latent",
        (4.7, 4.3),
        note="correlations\nLKJ(2)",
        sources=("chol_z",),
        reported=("chol_corr", "cov"),
    ),
    Node(
        "nu",
        r"$\nu$",
        "latent",
        (6.2, 4.3),
        note="degrees of freedom\n1 + Exponential(1/29)",
        option="robust=True",
        sources=("nu_minus_one",),
        reported=("nu",),
    ),
    Node(
        "theta",
        r"$\theta_i$",
        "latent",
        (3.95, 2.55),
        note="true values",
        note_side="left",
        sources=(
            "theta_z",
            "theta_free",
            "theta_upper_raw",
            "theta_lower_raw",
            "theta_interval_raw",
        ),
        # "theta_z" when every entry is latent, the potential "latent_logp" when fixed
        # and latent entries are mixed, and the observed "obs_z" when all entries are
        # exact, in which case the true values are the data. Rows whose missing entries
        # are integrated out are observed variables "obs_marginal_<pattern>", one per
        # missingness pattern: the density of the true values of their observed entries.
        terms=("theta_z", "latent_logp"),
        term_prefixes=("obs_marginal_",),
        reported=("vals",),
    ),
    Node(
        "x",
        r"$x_i$",
        "observed",
        (3.95, 1.0),
        note="data: values, limits\nor missing",
        note_side="below",
        terms=(
            "obs_z",
            "obs_asym_logp",
            "obs_upper_logp",
            "obs_lower_logp",
            "obs_interval_logp",
        ),
    ),
    Node(
        "f",
        r"$f$",
        "latent",
        (0.55, 1.0),
        note="error scale\nLogNormal(0, 0.5)",
        note_side="below",
        option="error_scale=True",
        sources=("error_scale",),
    ),
    Node(
        "sigma",
        r"$\sigma_i$",
        "fixed",
        (5.6, 1.75),
        note="quoted uncertainties",
    ),
    Node(
        "limits",
        r"$L_i, U_i$",
        "fixed",
        (5.6, 0.75),
        note="censoring limits",
    ),
)

#: Dependencies, as (parent, child) pairs of node keys.
EDGES: tuple[tuple[str, str], ...] = (
    ("mu", "theta"),
    ("s", "theta"),
    ("R", "theta"),
    ("nu", "theta"),
    ("theta", "x"),
    ("f", "x"),
    ("sigma", "x"),
    ("limits", "x"),
)

#: Model variables that deliberately have no node: the data containers that
#: ``build_model(mutable_values=True)`` creates so that null_pvalue() can swap data
#: sets, and the mask of the missing entries that are integrated out, which is stored
#: with the trace and enters no density.
MASK = "integrated_out"
NOT_SHOWN: tuple[str, ...] = (
    MASK,
    "values_z",
    "fixed_values_z",
    "free_init_z",
    "obs_values_z",
    "asym_values_z",
)

#: The plate over data points: lower-left corner, width, height.
PLATE = (1.35, 0.05, 6.2, 3.15)
PLATE_LABEL = r"data points $i = 1, \ldots, N$"

_RADIUS = 0.36
_FIXED_HALF = 0.07
_NOTE_SIZE = 7.5


def _boundary(xy: tuple[float, float], towards: tuple[float, float], node: Node):
    """Return the point where the line from ``xy`` to ``towards`` leaves the node."""
    dx, dy = towards[0] - xy[0], towards[1] - xy[1]
    norm = (dx * dx + dy * dy) ** 0.5
    reach = _RADIUS if node.kind != "fixed" else 3 * _FIXED_HALF
    return xy[0] + reach * dx / norm, xy[1] + reach * dy / norm


def draw(path: str | Path) -> Path:
    """Write the diagram to ``path``; the file suffix selects the format.

    Parameters
    ----------
    path : str or pathlib.Path
        Output file, e.g. ``model_dag.svg``.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

    path = Path(path)
    fig = Figure(figsize=(7.6, 5.6))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(-0.45, 7.85)
    ax.set_ylim(-0.7, 5.4)
    ax.set_aspect("equal")
    ax.axis("off")

    x0, y0, width, height = PLATE
    ax.add_patch(Rectangle((x0, y0), width, height, fill=False, ec="0.35", lw=1.0, zorder=1))
    ax.text(
        x0 + width - 0.1, y0 + 0.1, PLATE_LABEL, ha="right", va="bottom", fontsize=8, color="0.25"
    )

    nodes = {node.key: node for node in NODES}
    for parent_key, child_key in EDGES:
        parent, child = nodes[parent_key], nodes[child_key]
        ax.add_patch(
            FancyArrowPatch(
                _boundary(parent.xy, child.xy, parent),
                _boundary(child.xy, parent.xy, child),
                arrowstyle="-|>",
                mutation_scale=11,
                lw=1.0,
                color="0.15",
                linestyle="--" if parent.option else "-",
                shrinkA=0,
                shrinkB=0,
                zorder=2,
            )
        )

    for node in NODES:
        x, y = node.xy
        if node.kind == "fixed":
            ax.add_patch(
                Rectangle(
                    (x - _FIXED_HALF, y - _FIXED_HALF),
                    2 * _FIXED_HALF,
                    2 * _FIXED_HALF,
                    fc="0.1",
                    ec="0.1",
                    zorder=3,
                )
            )
            ax.text(x + 0.2, y + 0.02, node.label, ha="left", va="center", fontsize=11)
            if node.note:
                ax.text(x + 0.2, y - 0.2, node.note, ha="left", va="top", fontsize=_NOTE_SIZE)
            continue
        else:
            ax.add_patch(
                Circle(
                    (x, y),
                    _RADIUS,
                    fc="0.8" if node.kind == "observed" else "white",
                    ec="0.1",
                    lw=1.1,
                    linestyle="--" if node.option else "-",
                    zorder=3,
                )
            )
            ax.text(x, y, node.label, ha="center", va="center", fontsize=12, zorder=4)
            reach = _RADIUS
        note = node.note + (f"\n({node.option})" if node.option else "")
        if not note:
            continue
        gap = 0.12
        if node.note_side == "above":
            ax.text(x, y + _RADIUS + gap, note, ha="center", va="bottom", fontsize=_NOTE_SIZE)
        elif node.note_side == "below":
            ax.text(x, y - _RADIUS - gap, note, ha="center", va="top", fontsize=_NOTE_SIZE)
        elif node.note_side == "left":
            ax.text(x - reach - gap, y, note, ha="right", va="center", fontsize=_NOTE_SIZE)
        else:
            ax.text(x + reach + gap, y, note, ha="left", va="center", fontsize=_NOTE_SIZE)

    marker = {"marker": "o", "linestyle": "none", "markersize": 11, "markeredgecolor": "0.1"}
    handles = [
        Line2D([], [], markerfacecolor="white", label="inferred", **marker),
        Line2D([], [], markerfacecolor="0.8", label="observed", **marker),
        Line2D(
            [],
            [],
            marker="s",
            linestyle="none",
            markersize=5,
            color="0.1",
            label="known input",
        ),
        Line2D([], [], color="0.1", linestyle="--", lw=1.0, label="optional"),
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=4,
        frameon=False,
        fontsize=8,
        handletextpad=0.5,
        columnspacing=1.6,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    # No creation date, so that rebuilding the documentation gives an identical file.
    metadata = {"Date": None} if path.suffix == ".svg" else None
    fig.savefig(path, metadata=metadata, dpi=150)
    return path


if __name__ == "__main__":
    print(draw(sys.argv[1] if len(sys.argv) > 1 else "model_dag.svg"))
