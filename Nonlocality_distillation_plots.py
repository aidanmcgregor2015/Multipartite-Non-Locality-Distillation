#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plotting and region-scanning utilities for binary nonlocality distillation.

This file is designed to reuse the functions defined in
``Nonlocality_distillation.py`` (or a renamed copy such as
``Nonlocality_distillation(7).py``) rather than reimplementing the underlying
multi-copy distribution and distillation contractions.

The scanned family is

    P(eta, alpha)
        = eta * distributions[0]
        + alpha * distributions[1]
        + (1 - eta - alpha) * distributions[2],

on the triangular region

    eta >= 0, alpha >= 0, eta + alpha <= 1.

Three main plots are provided:

1. ``plot_distillable_outer_bound``
   Plots the union of the one-round distillable regions and, optionally, the
   individual boundary associated with each candidate wiring set.

2. ``plot_best_wiring_regions``
   At every point, compares only wiring sets that strictly increase CHSH above
   the original CHSH value. A point is assigned to the improving set that gives
   the greatest distilled CHSH value. Points where no set improves are left in
   a separate region.

3. ``plot_communication_complexity_region``
   Repeatedly distils each initial distribution by greedily choosing the best
   improving wiring set at every round. It plots the initial distributions that
   can eventually violate the communication-complexity threshold

       CC = 4 * sqrt(2/3),

   which is the threshold used in the original three-box code.

Wiring-set convention
---------------------
Each candidate set contains four wirings ordered as

    [Alice x=0, Alice x=1, Bob y=0, Bob y=1].

The candidate sets can be supplied either as rows of indices into a grouped
wiring library or directly as grouped wiring tensors, exactly as accepted by
``iterate_best_binary_distillation`` in ``Nonlocality_distillation.py``.

Important comparison convention
--------------------------------
The default ``improvement_tol`` is zero. Thus a wiring is counted as
one-round distilling only when

    distilled_CHSH > original_CHSH.

For the best-wiring plot, a set that does not satisfy this strict increase is
never selected, even when its CHSH is larger than the values produced by the
other non-improving sets.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch


COMMUNICATION_COMPLEXITY_BOUND = 4.0 * np.sqrt(2.0 / 3.0)


# =============================================================================
# Loading and validation
# =============================================================================


def load_distillation_module(module_path: str | Path | None = None):
    """
    Load the nonlocality-distillation module.

    Parameters
    ----------
    module_path : str or Path, optional
        Path to a Python file such as ``Nonlocality_distillation(7).py``.
        When omitted, the function imports a module named
        ``Nonlocality_distillation`` from the normal Python path.

    Returns
    -------
    module
        Loaded Python module.

    Notes
    -----
    Supplying ``module_path`` is useful when the file name contains spaces or
    parentheses and therefore cannot be imported with a standard ``import``
    statement.
    """
    if module_path is None:
        module = importlib.import_module("Nonlocality_distillation")
    else:
        path = Path(module_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Could not find distillation module: {path}")

        parent = str(path.parent)
        if parent not in sys.path:
            # This also lets the loaded file find Distribution_distillation.py
            # when both files are stored in the same directory.
            sys.path.insert(0, parent)

        module_name = f"_nonlocality_distillation_{abs(hash(str(path)))}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not create an import specification for {path}")

        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

    required = (
        "bell_value",
        "build_multi_copy_Q_grouped",
        "distill_to_P_grouped",
        "iterate_best_binary_distillation",
        "_resolve_binary_wiring_sets",
    )
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise AttributeError(
            "The supplied distillation module is missing required functions: "
            + ", ".join(missing)
        )

    return module


def _get_distillation_module(
    distillation_module=None,
    module_path: str | Path | None = None,
):
    if distillation_module is not None and module_path is not None:
        raise ValueError(
            "Provide either distillation_module or module_path, not both."
        )
    if distillation_module is not None:
        return distillation_module
    return load_distillation_module(module_path)


def _validate_binary_distribution(P: np.ndarray, *, name: str) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64)

    if P.shape != (2, 2, 2, 2):
        raise ValueError(
            f"{name} must have shape (2,2,2,2), ordered as P[a,b,x,y]. "
            f"Got {P.shape}."
        )
    if not np.all(np.isfinite(P)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    if np.any(P < -1e-7):
        raise ValueError(
            f"{name} contains negative probabilities: min={float(P.min())}."
        )

    totals = P.sum(axis=(0, 1))
    if not np.allclose(totals, 1.0, atol=1e-7, rtol=0.0):
        max_error = float(np.max(np.abs(totals - 1.0)))
        raise ValueError(
            f"{name} is not normalized for every (x,y): "
            f"max error={max_error}."
        )

    return np.ascontiguousarray(P.astype(np.float32))


def _validate_distribution_vector(distributions) -> np.ndarray:
    array = np.asarray(distributions)
    if array.shape != (3, 2, 2, 2, 2):
        raise ValueError(
            "distributions must contain exactly three binary distributions and "
            "have shape (3,2,2,2,2). The mixture is eta*D[0] + "
            "alpha*D[1] + (1-eta-alpha)*D[2]. "
            f"Got {array.shape}."
        )

    validated = [
        _validate_binary_distribution(array[i], name=f"distributions[{i}]")
        for i in range(3)
    ]
    return np.stack(validated, axis=0)


def _prepare_grid(
    *,
    resolution: int,
    eta_values=None,
    alpha_values=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if eta_values is None:
        if not isinstance(resolution, (int, np.integer)) or int(resolution) < 2:
            raise ValueError("resolution must be an integer >= 2.")
        eta = np.linspace(0.0, 1.0, int(resolution), dtype=np.float64)
    else:
        eta = np.asarray(eta_values, dtype=np.float64)

    if alpha_values is None:
        if not isinstance(resolution, (int, np.integer)) or int(resolution) < 2:
            raise ValueError("resolution must be an integer >= 2.")
        alpha = np.linspace(0.0, 1.0, int(resolution), dtype=np.float64)
    else:
        alpha = np.asarray(alpha_values, dtype=np.float64)

    if eta.ndim != 1 or alpha.ndim != 1:
        raise ValueError("eta_values and alpha_values must be one-dimensional.")
    if eta.size < 2 or alpha.size < 2:
        raise ValueError("eta_values and alpha_values must each contain at least two points.")
    if not np.all(np.isfinite(eta)) or not np.all(np.isfinite(alpha)):
        raise ValueError("eta_values and alpha_values must be finite.")
    if np.any(eta < 0.0) or np.any(eta > 1.0):
        raise ValueError("Every eta value must lie in [0,1].")
    if np.any(alpha < 0.0) or np.any(alpha > 1.0):
        raise ValueError("Every alpha value must lie in [0,1].")
    if np.any(np.diff(eta) <= 0.0) or np.any(np.diff(alpha) <= 0.0):
        raise ValueError("eta_values and alpha_values must be strictly increasing.")

    ETA, ALPHA = np.meshgrid(eta, alpha, indexing="xy")
    remainder = 1.0 - ETA - ALPHA
    valid_mask = remainder >= 0.0
    return eta, alpha, ETA, ALPHA, valid_mask


def _resolve_names(wiring_set_names, n_sets: int) -> tuple[str, ...]:
    if wiring_set_names is None:
        return tuple(f"set_{i}" for i in range(n_sets))
    names = tuple(str(name) for name in wiring_set_names)
    if len(names) != n_sets:
        raise ValueError(
            f"wiring_set_names has length {len(names)}, but there are {n_sets} sets."
        )
    return names


class _ProgressPrinter:
    def __init__(self, total: int, enabled: bool):
        self.total = int(total)
        self.enabled = bool(enabled)
        self.done = 0
        self.next_percent = 0

    def update(self):
        self.done += 1
        if not self.enabled or self.total <= 0:
            return

        percent = int(np.floor(100.0 * self.done / self.total))
        if percent >= self.next_percent or self.done == self.total:
            print(
                f"\rProgress: {self.done}/{self.total} ({percent:3d}%)",
                end="",
                flush=True,
            )
            self.next_percent = percent + 1
            if self.done == self.total:
                print()


# =============================================================================
# Shared one-round scan
# =============================================================================


def scan_one_round_regions(
    distributions,
    wiring_sets,
    *,
    n_copies: int,
    wirings_library: np.ndarray | None = None,
    wiring_set_names: Sequence[str] | None = None,
    resolution: int = 101,
    eta_values=None,
    alpha_values=None,
    improvement_tol: float = 0.0,
    normalize: bool = True,
    distillation_module=None,
    module_path: str | Path | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    """
    Scan the triangular family and evaluate every wiring set for one round.

    A wiring set is marked as improving only when

        candidate_CHSH > original_CHSH + improvement_tol.

    In particular, the best-set map is formed only from improving candidates.
    When no candidate improves, ``best_set_index`` is -1.
    """
    if not isinstance(n_copies, (int, np.integer)) or int(n_copies) < 1:
        raise ValueError("n_copies must be an integer >= 1.")
    n_copies = int(n_copies)

    improvement_tol = float(improvement_tol)
    if improvement_tol < 0.0:
        raise ValueError("improvement_tol must be >= 0.")

    nd = _get_distillation_module(distillation_module, module_path)
    components = _validate_distribution_vector(distributions)

    bundles, index_sets = nd._resolve_binary_wiring_sets(
        wiring_sets,
        n_copies=n_copies,
        wirings_library=wirings_library,
    )
    n_sets = int(bundles.shape[0])
    if n_sets < 1:
        raise ValueError("At least one candidate wiring set is required.")
    names = _resolve_names(wiring_set_names, n_sets)

    eta, alpha, ETA, ALPHA, valid_mask = _prepare_grid(
        resolution=resolution,
        eta_values=eta_values,
        alpha_values=alpha_values,
    )

    shape = valid_mask.shape
    original_values = np.full(shape, np.nan, dtype=np.float64)
    candidate_values = np.full((n_sets,) + shape, np.nan, dtype=np.float64)
    improvement_mask = np.zeros((n_sets,) + shape, dtype=bool)
    best_set_index = np.full(shape, -1, dtype=np.int64)
    best_distilled_values = np.full(shape, np.nan, dtype=np.float64)
    best_increases = np.full(shape, np.nan, dtype=np.float64)

    total = int(np.count_nonzero(valid_mask))
    reporter = _ProgressPrinter(total, progress)

    for alpha_index, eta_index in zip(*np.nonzero(valid_mask)):
        eta_value = float(ETA[alpha_index, eta_index])
        alpha_value = float(ALPHA[alpha_index, eta_index])
        rest_value = 1.0 - eta_value - alpha_value

        distribution = (
            eta_value * components[0]
            + alpha_value * components[1]
            + rest_value * components[2]
        )
        distribution = _validate_binary_distribution(
            distribution,
            name=f"mixture at eta={eta_value}, alpha={alpha_value}",
        )

        original = float(nd.bell_value(distribution, which="chsh")["value"])
        original_values[alpha_index, eta_index] = original

        Q = nd.build_multi_copy_Q_grouped(
            n_copies,
            distribution,
            identical=True,
        )

        improving_indices = []
        for set_index in range(n_sets):
            try:
                distilled = nd.distill_to_P_grouped(
                    Q,
                    bundles[set_index],
                    normalize=normalize,
                )
                distilled = _validate_binary_distribution(
                    distilled,
                    name=(
                        f"distilled mixture from {names[set_index]} at "
                        f"eta={eta_value}, alpha={alpha_value}"
                    ),
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Wiring set {set_index} ({names[set_index]!r}) failed at "
                    f"eta={eta_value}, alpha={alpha_value}."
                ) from exc

            value = float(nd.bell_value(distilled, which="chsh")["value"])
            candidate_values[set_index, alpha_index, eta_index] = value

            if value > original + improvement_tol:
                improvement_mask[set_index, alpha_index, eta_index] = True
                improving_indices.append(set_index)

        if improving_indices:
            improving_indices_array = np.asarray(improving_indices, dtype=np.int64)
            local_values = candidate_values[
                improving_indices_array,
                alpha_index,
                eta_index,
            ]
            winner_position = int(np.argmax(local_values))
            winner = int(improving_indices_array[winner_position])
            winner_value = float(candidate_values[winner, alpha_index, eta_index])

            best_set_index[alpha_index, eta_index] = winner
            best_distilled_values[alpha_index, eta_index] = winner_value
            best_increases[alpha_index, eta_index] = winner_value - original

        reporter.update()

    distillable_union = np.any(improvement_mask, axis=0)

    return {
        "eta_values": eta,
        "alpha_values": alpha,
        "ETA": ETA,
        "ALPHA": ALPHA,
        "valid_mask": valid_mask,
        "remainder_values": 1.0 - ETA - ALPHA,
        "distributions": components,
        "original_values": original_values,
        "candidate_values": candidate_values,
        "improvement_mask": improvement_mask,
        "distillable_union": distillable_union,
        "best_set_index": best_set_index,
        "best_distilled_values": best_distilled_values,
        "best_increases": best_increases,
        "wiring_set_names": names,
        "wiring_index_sets": None if index_sets is None else index_sets.copy(),
        "n_copies": n_copies,
        "improvement_tol": improvement_tol,
        "normalize": bool(normalize),
    }


# =============================================================================
# Plot helpers
# =============================================================================


def _save_and_show(fig, *, save_path=None, show: bool):
    if save_path is not None:
        path = Path(save_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    if show:
        plt.show()


def _format_triangle_axes(ax, *, title: str):
    ax.plot([0.0, 1.0], [1.0, 0.0], linestyle="--", linewidth=1.2, label=r"$\eta+\alpha=1$")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$\eta$")
    ax.set_ylabel(r"$\alpha$")
    ax.set_title(title)


def _require_scan_keys(scan: dict[str, Any], keys: Sequence[str]):
    missing = [key for key in keys if key not in scan]
    if missing:
        raise KeyError("scan_data is missing keys: " + ", ".join(missing))


# =============================================================================
# Plot 1: union / outer distillability boundary
# =============================================================================


def plot_distillable_outer_bound(
    distributions=None,
    wiring_sets=None,
    *,
    scan_data: dict[str, Any] | None = None,
    n_copies: int | None = None,
    wirings_library: np.ndarray | None = None,
    wiring_set_names: Sequence[str] | None = None,
    resolution: int = 101,
    eta_values=None,
    alpha_values=None,
    improvement_tol: float = 0.0,
    normalize: bool = True,
    show_individual_bounds: bool = True,
    fill_union: bool = True,
    distillation_module=None,
    module_path: str | Path | None = None,
    progress: bool = True,
    title: str = "One-round distillability region",
    save_path: str | Path | None = None,
    show: bool = True,
):
    """
    Plot the union and outer boundary of all one-round distillable points.

    A point belongs to a set's region only when that set gives a strict CHSH
    increase over the original distribution.
    """
    if scan_data is None:
        if distributions is None or wiring_sets is None or n_copies is None:
            raise ValueError(
                "Provide scan_data, or provide distributions, wiring_sets, and n_copies."
            )
        scan_data = scan_one_round_regions(
            distributions,
            wiring_sets,
            n_copies=n_copies,
            wirings_library=wirings_library,
            wiring_set_names=wiring_set_names,
            resolution=resolution,
            eta_values=eta_values,
            alpha_values=alpha_values,
            improvement_tol=improvement_tol,
            normalize=normalize,
            distillation_module=distillation_module,
            module_path=module_path,
            progress=progress,
        )

    _require_scan_keys(
        scan_data,
        (
            "ETA",
            "ALPHA",
            "valid_mask",
            "distillable_union",
            "improvement_mask",
            "wiring_set_names",
        ),
    )

    ETA = scan_data["ETA"]
    ALPHA = scan_data["ALPHA"]
    valid = scan_data["valid_mask"]
    union = scan_data["distillable_union"]
    per_set = scan_data["improvement_mask"]
    names = scan_data["wiring_set_names"]

    fig, ax = plt.subplots(figsize=(8.0, 7.0))

    if fill_union:
        union_plot = np.ma.masked_where(~valid, union.astype(float))
        ax.contourf(
            ETA,
            ALPHA,
            union_plot,
            levels=[0.5, 1.5],
            alpha=0.30,
        )

    union_numeric = np.where(valid, union.astype(float), np.nan)
    if np.any(union):
        ax.contour(
            ETA,
            ALPHA,
            union_numeric,
            levels=[0.5],
            linewidths=2.5,
            colors="black",
        )

    legend_handles = [
        Patch(facecolor="black", alpha=0.30, label="Distillable by at least one set")
    ]

    if show_individual_bounds:
        default_colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
        for set_index, name in enumerate(names):
            mask = per_set[set_index]
            if not np.any(mask):
                continue
            numeric = np.where(valid, mask.astype(float), np.nan)
            color = default_colors[set_index % len(default_colors)] if default_colors else None
            if color is None:
                color = plt.get_cmap("tab20")(set_index % 20)
            ax.contour(
                ETA,
                ALPHA,
                numeric,
                levels=[0.5],
                linewidths=1.5,
                colors=[color],
            )
            legend_handles.append(
                Patch(facecolor="none", edgecolor=color, label=str(name))
            )

    _format_triangle_axes(ax, title=title)
    ax.legend(handles=legend_handles, loc="best")
    fig.tight_layout()
    _save_and_show(fig, save_path=save_path, show=show)
    return fig, ax, scan_data


# =============================================================================
# Plot 2: best improving wiring set
# =============================================================================


def plot_best_wiring_regions(
    distributions=None,
    wiring_sets=None,
    *,
    scan_data: dict[str, Any] | None = None,
    n_copies: int | None = None,
    wirings_library: np.ndarray | None = None,
    wiring_set_names: Sequence[str] | None = None,
    resolution: int = 101,
    eta_values=None,
    alpha_values=None,
    improvement_tol: float = 0.0,
    normalize: bool = True,
    distillation_module=None,
    module_path: str | Path | None = None,
    progress: bool = True,
    title: str = "Best strictly improving wiring set",
    save_path: str | Path | None = None,
    show: bool = True,
):
    """
    Colour each point by the wiring set giving the largest distilled CHSH.

    Crucially, only sets satisfying

        distilled_CHSH > original_CHSH + improvement_tol

    are eligible. Points where no set improves are displayed as a separate
    ``No wiring improves`` region and have ``best_set_index == -1``.
    """
    if scan_data is None:
        if distributions is None or wiring_sets is None or n_copies is None:
            raise ValueError(
                "Provide scan_data, or provide distributions, wiring_sets, and n_copies."
            )
        scan_data = scan_one_round_regions(
            distributions,
            wiring_sets,
            n_copies=n_copies,
            wirings_library=wirings_library,
            wiring_set_names=wiring_set_names,
            resolution=resolution,
            eta_values=eta_values,
            alpha_values=alpha_values,
            improvement_tol=improvement_tol,
            normalize=normalize,
            distillation_module=distillation_module,
            module_path=module_path,
            progress=progress,
        )

    _require_scan_keys(
        scan_data,
        ("ETA", "ALPHA", "valid_mask", "best_set_index", "wiring_set_names"),
    )

    ETA = scan_data["ETA"]
    ALPHA = scan_data["ALPHA"]
    valid = scan_data["valid_mask"]
    best = scan_data["best_set_index"]
    names = tuple(scan_data["wiring_set_names"])
    n_sets = len(names)

    base_cmap = plt.get_cmap("tab20", max(n_sets, 1))
    set_colors = [base_cmap(i) for i in range(n_sets)]
    no_improvement_color = (0.88, 0.88, 0.88, 1.0)
    cmap = ListedColormap([no_improvement_color] + set_colors)
    norm = BoundaryNorm(np.arange(-0.5, n_sets + 1.5, 1.0), cmap.N)

    # Map -1 -> 0 and set j -> j+1 for the discrete colormap.
    plot_values = np.where(valid, best + 1, np.nan)

    fig, ax = plt.subplots(figsize=(8.0, 7.0))
    ax.pcolormesh(
        ETA,
        ALPHA,
        plot_values,
        cmap=cmap,
        norm=norm,
        shading="nearest",
    )

    _format_triangle_axes(ax, title=title)

    handles = [
        Patch(facecolor=no_improvement_color, label="No wiring improves")
    ]
    handles.extend(
        Patch(facecolor=set_colors[i], label=names[i]) for i in range(n_sets)
    )
    ax.legend(handles=handles, loc="best")

    fig.tight_layout()
    _save_and_show(fig, save_path=save_path, show=show)
    return fig, ax, scan_data


# =============================================================================
# Iterative communication-complexity scan and plot
# =============================================================================


def scan_communication_complexity_region(
    distributions,
    wiring_sets,
    *,
    n_copies: int,
    wirings_library: np.ndarray | None = None,
    wiring_set_names: Sequence[str] | None = None,
    resolution: int = 101,
    eta_values=None,
    alpha_values=None,
    iteration_mode: str = "all_distilled",
    updated_copy_index: int = 0,
    max_iterations: int = 100,
    improvement_tol: float = 0.0,
    communication_complexity_bound: float = COMMUNICATION_COMPLEXITY_BOUND,
    normalize: bool = True,
    distillation_module=None,
    module_path: str | Path | None = None,
    keep_histories: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    """
    Determine which initial mixtures can be iteratively distilled past the CC bound.

    At each round, the existing ``iterate_best_binary_distillation`` function
    tests every supplied wiring set and accepts only the set producing the
    largest strict increase over the current CHSH value.

    ``crosses_after_distillation`` is true only when the initial CHSH does not
    already violate the bound, at least one round is accepted, and the final
    CHSH is strictly larger than the bound.
    """
    if not isinstance(n_copies, (int, np.integer)) or int(n_copies) < 1:
        raise ValueError("n_copies must be an integer >= 1.")
    n_copies = int(n_copies)

    communication_complexity_bound = float(communication_complexity_bound)
    if not np.isfinite(communication_complexity_bound):
        raise ValueError("communication_complexity_bound must be finite.")

    improvement_tol = float(improvement_tol)
    if improvement_tol < 0.0:
        raise ValueError("improvement_tol must be >= 0.")

    nd = _get_distillation_module(distillation_module, module_path)
    components = _validate_distribution_vector(distributions)

    # Resolve once for validation, naming, and stable metadata. The existing
    # iterative function receives the original user representation so it can
    # follow its normal code path.
    bundles, index_sets = nd._resolve_binary_wiring_sets(
        wiring_sets,
        n_copies=n_copies,
        wirings_library=wirings_library,
    )
    n_sets = int(bundles.shape[0])
    names = _resolve_names(wiring_set_names, n_sets)

    eta, alpha, ETA, ALPHA, valid_mask = _prepare_grid(
        resolution=resolution,
        eta_values=eta_values,
        alpha_values=alpha_values,
    )

    shape = valid_mask.shape
    initial_values = np.full(shape, np.nan, dtype=np.float64)
    final_values = np.full(shape, np.nan, dtype=np.float64)
    successful_iterations = np.zeros(shape, dtype=np.int64)
    attempted_rounds = np.zeros(shape, dtype=np.int64)
    already_above_bound = np.zeros(shape, dtype=bool)
    crosses_after_distillation = np.zeros(shape, dtype=bool)
    reaches_or_stays_above_bound = np.zeros(shape, dtype=bool)
    stop_reasons = np.full(shape, "outside_triangle", dtype=object)
    histories = {} if keep_histories else None

    total = int(np.count_nonzero(valid_mask))
    reporter = _ProgressPrinter(total, progress)

    for alpha_index, eta_index in zip(*np.nonzero(valid_mask)):
        eta_value = float(ETA[alpha_index, eta_index])
        alpha_value = float(ALPHA[alpha_index, eta_index])
        rest_value = 1.0 - eta_value - alpha_value

        distribution = (
            eta_value * components[0]
            + alpha_value * components[1]
            + rest_value * components[2]
        )
        distribution = _validate_binary_distribution(
            distribution,
            name=f"mixture at eta={eta_value}, alpha={alpha_value}",
        )

        result = nd.iterate_best_binary_distillation(
            distribution,
            wiring_sets,
            n_copies=n_copies,
            wirings_library=wirings_library,
            wiring_set_names=names,
            iteration_mode=iteration_mode,
            updated_copy_index=updated_copy_index,
            max_iterations=max_iterations,
            improvement_tol=improvement_tol,
            normalize=normalize,
            keep_distribution_history=keep_histories,
            verbose=False,
        )

        initial = float(result["initial_value"])
        final = float(result["final_value"])
        rounds = int(result["successful_iterations"])

        initial_values[alpha_index, eta_index] = initial
        final_values[alpha_index, eta_index] = final
        successful_iterations[alpha_index, eta_index] = rounds
        attempted_rounds[alpha_index, eta_index] = int(result["attempted_rounds"])
        stop_reasons[alpha_index, eta_index] = str(result["stop_reason"])

        initially_above = initial > communication_complexity_bound
        finally_above = final > communication_complexity_bound

        already_above_bound[alpha_index, eta_index] = initially_above
        reaches_or_stays_above_bound[alpha_index, eta_index] = finally_above
        crosses_after_distillation[alpha_index, eta_index] = (
            (not initially_above) and finally_above and rounds > 0
        )

        if keep_histories:
            histories[(alpha_index, eta_index)] = result

        reporter.update()

    return {
        "eta_values": eta,
        "alpha_values": alpha,
        "ETA": ETA,
        "ALPHA": ALPHA,
        "valid_mask": valid_mask,
        "remainder_values": 1.0 - ETA - ALPHA,
        "distributions": components,
        "initial_values": initial_values,
        "final_values": final_values,
        "successful_iterations": successful_iterations,
        "attempted_rounds": attempted_rounds,
        "already_above_bound": already_above_bound,
        "crosses_after_distillation": crosses_after_distillation,
        "reaches_or_stays_above_bound": reaches_or_stays_above_bound,
        "stop_reasons": stop_reasons,
        "histories": histories,
        "communication_complexity_bound": communication_complexity_bound,
        "wiring_set_names": names,
        "wiring_index_sets": None if index_sets is None else index_sets.copy(),
        "n_copies": n_copies,
        "iteration_mode": str(iteration_mode),
        "updated_copy_index": int(updated_copy_index),
        "max_iterations": int(max_iterations),
        "improvement_tol": improvement_tol,
        "normalize": bool(normalize),
    }


def plot_communication_complexity_region(
    distributions=None,
    wiring_sets=None,
    *,
    scan_data: dict[str, Any] | None = None,
    n_copies: int | None = None,
    wirings_library: np.ndarray | None = None,
    wiring_set_names: Sequence[str] | None = None,
    resolution: int = 101,
    eta_values=None,
    alpha_values=None,
    iteration_mode: str = "all_distilled",
    updated_copy_index: int = 0,
    max_iterations: int = 100,
    improvement_tol: float = 0.0,
    communication_complexity_bound: float = COMMUNICATION_COMPLEXITY_BOUND,
    normalize: bool = True,
    distinguish_initial_violations: bool = True,
    distillation_module=None,
    module_path: str | Path | None = None,
    progress: bool = True,
    title: str = "Iterative distillation to the communication-complexity bound",
    save_path: str | Path | None = None,
    show: bool = True,
):
    """
    Plot the initial mixtures that can be iteratively distilled past the CC bound.

    By default the plot separates distributions already violating the bound from
    distributions that cross it only after one or more accepted distillation
    rounds.
    """
    if scan_data is None:
        if distributions is None or wiring_sets is None or n_copies is None:
            raise ValueError(
                "Provide scan_data, or provide distributions, wiring_sets, and n_copies."
            )
        scan_data = scan_communication_complexity_region(
            distributions,
            wiring_sets,
            n_copies=n_copies,
            wirings_library=wirings_library,
            wiring_set_names=wiring_set_names,
            resolution=resolution,
            eta_values=eta_values,
            alpha_values=alpha_values,
            iteration_mode=iteration_mode,
            updated_copy_index=updated_copy_index,
            max_iterations=max_iterations,
            improvement_tol=improvement_tol,
            communication_complexity_bound=communication_complexity_bound,
            normalize=normalize,
            distillation_module=distillation_module,
            module_path=module_path,
            keep_histories=False,
            progress=progress,
        )

    _require_scan_keys(
        scan_data,
        (
            "ETA",
            "ALPHA",
            "valid_mask",
            "already_above_bound",
            "crosses_after_distillation",
            "reaches_or_stays_above_bound",
            "communication_complexity_bound",
        ),
    )

    ETA = scan_data["ETA"]
    ALPHA = scan_data["ALPHA"]
    valid = scan_data["valid_mask"]
    already = scan_data["already_above_bound"]
    crossed = scan_data["crosses_after_distillation"]
    reached = scan_data["reaches_or_stays_above_bound"]
    bound = float(scan_data["communication_complexity_bound"])

    fig, ax = plt.subplots(figsize=(8.0, 7.0))

    if distinguish_initial_violations:
        # 0: does not reach; 1: crosses after distillation; 2: already above.
        categories = np.zeros(valid.shape, dtype=np.int64)
        categories[crossed] = 1
        categories[already] = 2
        plot_values = np.where(valid, categories, np.nan)

        colors = [
            (0.88, 0.88, 0.88, 1.0),
            plt.get_cmap("tab10")(0),
            plt.get_cmap("tab10")(1),
        ]
        cmap = ListedColormap(colors)
        norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
        ax.pcolormesh(
            ETA,
            ALPHA,
            plot_values,
            cmap=cmap,
            norm=norm,
            shading="nearest",
        )
        handles = [
            Patch(facecolor=colors[0], label="Does not violate CC bound"),
            Patch(facecolor=colors[1], label="Crosses after distillation"),
            Patch(facecolor=colors[2], label="Already violates initially"),
        ]
    else:
        plot_values = np.where(valid, reached.astype(float), np.nan)
        ax.pcolormesh(
            ETA,
            ALPHA,
            plot_values,
            cmap=ListedColormap(
                [(0.88, 0.88, 0.88, 1.0), plt.get_cmap("tab10")(0)]
            ),
            norm=BoundaryNorm([-0.5, 0.5, 1.5], 2),
            shading="nearest",
        )
        handles = [
            Patch(facecolor=(0.88, 0.88, 0.88, 1.0), label="Does not violate CC bound"),
            Patch(facecolor=plt.get_cmap("tab10")(0), label="Final CHSH violates CC bound"),
        ]

    _format_triangle_axes(ax, title=title)
    ax.legend(
        handles=handles,
        title=rf"CC bound = $4\sqrt{{2/3}} \approx {bound:.6f}$",
        loc="best",
    )

    fig.tight_layout()
    _save_and_show(fig, save_path=save_path, show=show)
    return fig, ax, scan_data


# =============================================================================
# Minimal usage example
# =============================================================================

EXAMPLE = r'''
from Nonlocality_distillation_plots import (
    load_distillation_module,
    scan_one_round_regions,
    plot_distillable_outer_bound,
    plot_best_wiring_regions,
    plot_communication_complexity_region,
)

# The explicit loader also works with a file name containing parentheses.
nd = load_distillation_module("Nonlocality_distillation(7).py")

# distributions has shape (3,2,2,2,2):
# P(eta,alpha) = eta*distributions[0] + alpha*distributions[1]
#              + (1-eta-alpha)*distributions[2]
#
# wiring_sets has shape (M,4) when it stores library indices. Each row is
# [A0,A1,B0,B1].

scan = scan_one_round_regions(
    distributions,
    wiring_sets,
    n_copies=3,
    wirings_library=wirings,
    wiring_set_names=["FWW+", "ABL1+", "New wiring"],
    resolution=101,
    improvement_tol=0.0,
    distillation_module=nd,
)

# Reuse the same expensive scan for both one-round plots.
plot_distillable_outer_bound(scan_data=scan)
plot_best_wiring_regions(scan_data=scan)

plot_communication_complexity_region(
    distributions,
    wiring_sets,
    n_copies=3,
    wirings_library=wirings,
    wiring_set_names=["FWW+", "ABL1+", "New wiring"],
    resolution=101,
    iteration_mode="one_distilled",  # or "all_distilled"
    max_iterations=100,
    improvement_tol=0.0,
    distillation_module=nd,
)
'''


if __name__ == "__main__":
    print(__doc__)
    print("\nExample usage:\n")
    print(EXAMPLE)
