#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union, Tuple

import numpy as np
import pickle


# -------------------------
# Known totals (optional) for progress / warnings
# -------------------------
# Fill these dictionaries with scenarios you already know.
# Keys are (n_I, n_O, n_copies). Values are integers.
#
# - KNOWN_TOTAL_EFFECTS_ALL: total number of unique {0,1}-effects for which="all"
# - KNOWN_TOTAL_EFFECTS_WIRING: total for which="wiring"
# - KNOWN_TOTAL_EFFECTS_NONWIRING: total for which="nonwiring"
#
# If a scenario is not listed, we print that the total is unknown and continue anyway.
#
# Numbers included below come from:
#   • your screenshot table (n_copies=2 totals)
#   • your provided counts for (n_I,n_O)=(2,2) with n_copies=3,4 (split into wiring/nonwiring)
KNOWN_TOTAL_EFFECTS_ALL: dict[tuple[int, int, int], int] = {
    # n_copies = 2 (from your image)
    (2, 2, 2): 82,
    (2, 3, 2): 8930,
    (2, 4, 2): 2977858,
    (3, 2, 2): 248,
    (3, 3, 2): 43400,
    (4, 2, 2): 562,

    # n_copies = 3/4 for (n_I,n_O)=(2,2) (from your message)
    (2, 2, 3): 28886,
    (2, 2, 4): 7940781474,
}

KNOWN_TOTAL_EFFECTS_WIRING: dict[tuple[int, int, int], int] = {
    (2, 2, 3): 26838,
    (2, 2, 4): 4729832866,
}

KNOWN_TOTAL_EFFECTS_NONWIRING: dict[tuple[int, int, int], int] = {
    (2, 2, 3): 2048,
    (2, 2, 4): 3210948608,
}


def known_total_effects(n_I: int, n_O: int, n_copies: int, which: str = "all") -> Optional[int]:
    """Return a known total count for the scenario if available, else None.

    which ∈ {"all","wiring","nonwiring"}.
    """
    key = (int(n_I), int(n_O), int(n_copies))
    which = which.lower().strip()
    if which == "wiring":
        return KNOWN_TOTAL_EFFECTS_WIRING.get(key)
    if which == "nonwiring":
        return KNOWN_TOTAL_EFFECTS_NONWIRING.get(key)
    return KNOWN_TOTAL_EFFECTS_ALL.get(key)


def _progress_step(expected_total: int) -> int:
    # Aim for ~100 progress updates (≈1% steps), but never step below 1.
    expected_total = int(expected_total)
    return max(1, expected_total // 100)

try:
    import mosek.fusion as mf
except ImportError as e:
    mf = None
    _MOSEK_IMPORT_ERROR = e
else:
    _MOSEK_IMPORT_ERROR = None


# -------------------------
# Helpers (MOSEK + bitmasks)
# -------------------------

def _require_mosek():
    if mf is None:
        raise ImportError(
            "mosek.fusion could not be imported. Install/activate MOSEK Fusion to use this module."
        ) from _MOSEK_IMPORT_ERROR


def _sum_subset(xvar, idx):
    if not idx:
        return mf.Expr.constTerm(0.0)
    return mf.Expr.sum(xvar.pick(idx))


def _iter_submasks(mask: int):
    sub = mask
    while True:
        yield sub
        if sub == 0:
            break
        sub = (sub - 1) & mask


def _flat01_to_mask(flat01: np.ndarray) -> int:
    mask = 0
    ones = np.flatnonzero(flat01)
    for i in ones:
        mask |= (1 << int(i))
    return mask


def _mask_to_flat01(mask: int, n: int) -> np.ndarray:
    out = np.zeros(n, dtype=np.int8)
    i = 0
    while mask:
        if mask & 1:
            out[i] = 1
        mask >>= 1
        i += 1
    return out


def _indices_from_mask(mask: int) -> list[int]:
    """
    Return indices of set bits in mask, iterating only set bits (O(k)).
    """
    idx: list[int] = []
    while mask:
        lsb = mask & -mask
        i = lsb.bit_length() - 1
        idx.append(i)
        mask ^= lsb
    return idx



def _identity_constant_input_tuple(u01: np.ndarray, n_I: int, n_O: int, n_copies: int) -> Optional[Tuple[int, ...]]:
    """
    If u01 (flat {0,1} vector) has all its 1-entries at a single fixed input tuple (x_1,...,x_K),
    return that tuple. Otherwise return None.

    Assumes interleaved event indexing per copy: (x,a) -> x*n_O + a, Kronecker over copies.
    """
    idx = np.flatnonzero(u01)
    if idx.size == 0:
        return None
    base = n_I * n_O
    # Extract per-copy digit in base=(n_I*n_O)
    # digit_c = floor(idx / base^(K-1-c)) % base
    pows = (base ** np.arange(n_copies - 1, -1, -1, dtype=np.int64)).reshape(1, -1)
    digits = ((idx.reshape(-1, 1) // pows) % base).astype(np.int64)  # (ones, K)
    xs = (digits // n_O).astype(np.int64)  # (ones, K)
    x0 = tuple(int(v) for v in xs[0])
    if np.all(xs == xs[0]):
        return x0
    return None


def _sort_identities_constant_inputs_first(id_eff_flat: np.ndarray, n_I: int, n_O: int, n_copies: int) -> np.ndarray:
    """
    Reorder identity representations so that those supported on a single constant input tuple
    come first (then by that tuple lexicographically, then lexicographically by the flat vector).
    """
    # Deterministic tie-breaker uses packed bits/bytes
    def key_for_row(row: np.ndarray):
        x_tuple = _identity_constant_input_tuple(row, n_I, n_O, n_copies)
        is_const = 0 if x_tuple is not None else 1
        x_tuple_key = x_tuple if x_tuple is not None else tuple([n_I] * n_copies)
        # lexicographic bytes
        bits = (row.astype(np.uint8).ravel() & 1)
        b = np.packbits(bits, bitorder="little").tobytes()
        return (is_const, x_tuple_key, b)

    keys = [key_for_row(id_eff_flat[i]) for i in range(id_eff_flat.shape[0])]
    order = np.argsort(np.array([k[0] for k in keys], dtype=np.int32), kind="stable")
    # stable two-stage sort for tuple and bytes
    # We'll do full Python sort for correctness
    perm = sorted(range(id_eff_flat.shape[0]), key=lambda i: keys[i])
    return id_eff_flat[np.array(perm, dtype=np.int64)]


def _mask_input_constancy_score(mask: int, *, n_I: int, n_O: int, n_copies: int) -> tuple:
    """Score a {0,1}-effect mask by how "constant" its inputs are across its support.

    Lower is better. The returned tuple is compared lexicographically:

      1) n_varying_parties  : number of parties j for which x_j takes >1 value on the 1-support
      2) varying_pattern    : length-n_copies tuple with 1 if party j varies, else 0
                             (prefers earlier parties constant when n_varying ties)
      3) n_distinct_inputs  : number of distinct input tuples (x_1,...,x_K) appearing on the 1-support
      4) popcount           : number of 1s (smaller preferred as a mild tie-break)
      5) mask               : deterministic final tie-break

    Assumes the module's internal interleaved event indexing per copy:
      flat index -> base-(n_I*n_O) digits -> (x_j,a_j) with x_j = digit//n_O.
    """
    if mask == 0:
        return (0, tuple([0] * n_copies), 0, 0, 0)

    base = n_I * n_O
    idxs = _indices_from_mask(int(mask))
    pop = len(idxs)

    # Track distinct x-values per party, plus distinct full input tuples.
    x_sets = [set() for _ in range(n_copies)]
    x_tuples: set[tuple[int, ...]] = set()

    # Decode each set bit into per-party (x,a) digits.
    for idx in idxs:
        t = int(idx)
        xs: list[int] = [0] * n_copies
        # Extract digits from least significant copy upward.
        for c in range(n_copies - 1, -1, -1):
            d = t % base
            t //= base
            x = int(d // n_O)
            xs[c] = x
            x_sets[c].add(x)
        x_tuples.add(tuple(xs))

    varying_pattern = tuple(1 if len(s) > 1 else 0 for s in x_sets)
    n_varying = int(sum(varying_pattern))
    n_inputs = len(x_tuples)
    return (n_varying, varying_pattern, n_inputs, pop, int(mask))

def _idxs_is_wiring(idxs: list[int], n_I: int, n_O: int, n_copies: int) -> bool:
    d = (n_I * n_O) ** n_copies
    if not idxs:
        return True
    mask = 0
    for i in idxs:
        ii = int(i)
        if ii < 0 or ii >= d:
            raise ValueError(f"Index {ii} out of range for d={d}.")
        mask |= (1 << ii)
    return _mask_is_wiring(mask, n_I=n_I, n_O=n_O, n_copies=n_copies)


def _mask_is_wiring(mask: int, *, n_I: int, n_O: int, n_copies: int) -> bool:
    d = (n_I * n_O) ** n_copies
    flat = _mask_to_flat01(int(mask), d).astype(np.uint8, copy=False)
    # internal ordering is interleaved per party: (x1,a1,x2,a2,...)
    t = flat.reshape((n_I, n_O) * n_copies)
    return _tensor_is_wiring(t, n_I=n_I, n_O=n_O, n_parties=n_copies)


def _tensor_is_wiring(t: np.ndarray, *, n_I: int, n_O: int, n_parties: int) -> bool:
    # Implements Algorithm 3 (wiring representation test) from arXiv:2209.04474v3.
    if n_parties <= 1:
        return True
    if not np.any(t):
        return True

    # Try choosing which party is "first" (swap party 0 with party p).
    for p in range(n_parties):
        if p == 0:
            tp = t
        else:
            perm = list(range(t.ndim))
            perm[0], perm[2 * p] = perm[2 * p], perm[0]
            perm[1], perm[2 * p + 1] = perm[2 * p + 1], perm[1]
            tp = t.transpose(perm)

        # Determine which input values x1 appear in support.
        axes_except_x1 = tuple(range(1, tp.ndim))
        xs = np.where(tp.any(axis=axes_except_x1))[0]
        if xs.size == 0:
            return True
        if xs.size != 1:
            continue

        x_star = int(xs[0])

        # Relabel inputs of the first party to map x_star -> 0 (swap 0 <-> x_star).
        if x_star != 0:
            perm_x = np.arange(n_I, dtype=np.int64)
            perm_x[0], perm_x[x_star] = perm_x[x_star], perm_x[0]
            tp2 = np.take(tp, perm_x, axis=0)
        else:
            tp2 = tp

        # Ensure support only at x1=0.
        if np.any(tp2[1:]):
            continue

        # Condition on x1=0 and each outcome a1, recurse on remaining parties.
        ok = True
        for a1 in range(n_O):
            sub = tp2[0, a1]
            if not _tensor_is_wiring(sub, n_I=n_I, n_O=n_O, n_parties=n_parties - 1):
                ok = False
                break
        if ok:
            return True

    return False

def tensor_power_rows(rows: np.ndarray, n_copies: int, max_rows: int | None = None) -> np.ndarray:
    """
    Given rows shape (m, d), return all Kronecker products of length n_copies:
      rows[i1] ⊗ rows[i2] ⊗ ... ⊗ rows[in]
    Output shape is (m**n_copies, d**n_copies).
    """
    rows = np.asarray(rows, dtype=np.float64)
    m, d = rows.shape
    if n_copies < 1:
        raise ValueError("n_copies must be >= 1")

    total_rows = m ** n_copies
    total_dim = d ** n_copies

    if max_rows is None:
        out_rows = total_rows
    else:
        out_rows = min(int(max_rows), int(total_rows))

    out = np.empty((out_rows, total_dim), dtype=np.float64)

    for r in range(out_rows):
        idxs = []
        t = r
        for _ in range(n_copies):
            idxs.append(t % m)
            t //= m
        idxs = idxs[::-1]

        v = rows[idxs[0]]
        for j in idxs[1:]:
            v = np.kron(v, rows[j])
        out[r] = v

    if out_rows != total_rows:
        raise ValueError(
            f"Requested n_copies={n_copies} would require {total_rows} rows; "
            f"max_rows={max_rows} would truncate. Refusing to truncate silently."
        )
    return out



def gen_single_system_vertices(n_I: int, n_O: int) -> np.ndarray:
    """
    All vertex response functions for one system:
      p(a|x)=1 if a=f(x)
    Returns (m1, d1) with d1=n_I*n_O.
    """
    m1 = n_O ** n_I
    d1 = n_I * n_O
    out = np.zeros((m1, d1), dtype=np.float64)

    for idx in range(m1):
        t = idx
        for x in range(n_I):
            a = t % n_O
            t //= n_O
            out[idx, x * n_O + a] = 1.0
    return out


def build_state_rows_local_product(
    n_I: int,
    n_O: int,
    n_copies: int,
) -> np.ndarray:
    A1 = gen_single_system_vertices(n_I, n_O)  # (n_O^n_I, n_I*n_O)
    A_local = tensor_power_rows(A1, n_copies)  # ((n_O^n_I)^n_copies, (n_I*n_O)^n_copies)
    return A_local.astype(np.float64)



# -------------------------
# Indexing utilities
# -------------------------

def flat_to_tensor_interleaved(
    flat: np.ndarray,
    *,
    n_I: int,
    n_O: int,
    n_copies: int,
) -> np.ndarray:
    """
    Interpret the last axis of `flat` (length d=(n_I*n_O)^n_copies) as a tensor with
    interleaved per-copy axes:
        (x1, a1, x2, a2, ..., xN, aN)
    This matches the internal ordering used by this module (Kronecker over copies of (x*n_O + a)).
    """
    flat = np.asarray(flat)
    d_expected = (n_I * n_O) ** n_copies
    if flat.shape[-1] != d_expected:
        raise ValueError(f"Last axis must have length {(n_I*n_O)}^{n_copies}={d_expected}, got {flat.shape[-1]}.")
    shape = flat.shape[:-1] + (n_I, n_O) * n_copies
    return flat.reshape(shape)


def interleaved_tensor_to_grouped(
    t: np.ndarray,
    *,
    n_copies: int,
    mode: str,
) -> np.ndarray:
    """
    Convert an interleaved tensor (..., x1,a1,x2,a2,...,xN,aN) to grouped axes.

    mode:
      - "xa": (..., x1,...,xN, a1,...,aN)
      - "ax": (..., a1,...,aN, x1,...,xN)
    """
    if mode not in {"xa", "ax"}:
        raise ValueError("mode must be 'xa' or 'ax'.")

    t = np.asarray(t)
    lead = t.ndim - 2 * n_copies
    if lead < 0:
        raise ValueError("Tensor rank too small for given n_copies.")

    x_axes = [lead + 2 * i for i in range(n_copies)]
    a_axes = [lead + 2 * i + 1 for i in range(n_copies)]

    if mode == "xa":
        perm = list(range(lead)) + x_axes + a_axes
    else:  # "ax"
        perm = list(range(lead)) + a_axes + x_axes

    return t.transpose(perm)


def flat_reorder_interleaved_to(
    flat: np.ndarray,
    *,
    n_I: int,
    n_O: int,
    n_copies: int,
    order: str,
) -> np.ndarray:
    """
    Reorder a flat vector/array from the module's internal interleaved ordering
    (x1,a1,x2,a2,...) to a grouped ordering:

      order="xa": (x1,...,xN, a1,...,aN)  i.e. x-blocks then a-blocks
      order="ax": (a1,...,aN, x1,...,xN)

    Returns an array with the same shape as `flat`.
    """
    if order not in {"xa", "ax"}:
        raise ValueError("order must be 'xa' or 'ax'.")

    t_int = flat_to_tensor_interleaved(flat, n_I=n_I, n_O=n_O, n_copies=n_copies)
    t_grp = interleaved_tensor_to_grouped(t_int, n_copies=n_copies, mode=order)
    return t_grp.reshape(flat.shape)


def flat_to_tensor_grouped(
    flat: np.ndarray,
    *,
    n_I: int,
    n_O: int,
    n_copies: int,
    order: str = "xa",
) -> np.ndarray:
    """
    Interpret a flat array in the *internal* interleaved ordering and return a grouped tensor:

      order="xa": (..., x1,...,xN, a1,...,aN)
      order="ax": (..., a1,...,aN, x1,...,xN)

    This is meant for *inspection/debugging* (e.g. checking where x1=0 support lies).
    """
    if order not in {"xa", "ax"}:
        raise ValueError("order must be 'xa' or 'ax'.")
    t_int = flat_to_tensor_interleaved(flat, n_I=n_I, n_O=n_O, n_copies=n_copies)
    return interleaved_tensor_to_grouped(t_int, n_copies=n_copies, mode=order)
# -------------------------
# Public classes
# -------------------------

SaveTarget = Union[str, Path]


@dataclass
class EffectsConfig:
    n_I: int
    n_O: int
    n_copies: int

    ones_target: Optional[int] = None

    # Protection for subeffect enumeration:
    max_ones_per_identity: Optional[int] = None

    out_dtype: np.dtype = np.int32
    verbose: bool = True

    # Printing controls:
    print_counts: bool = True
    print_save_paths: bool = True

    # Identity ordering: put constant-input identities first (see paper discussion)
    prefer_constant_input_identities: bool = True

    # Effect representative selection inside each signature class:
    # prefer the representative whose 1-support uses the most "constant" inputs.
    prefer_constant_input_effect_reps: bool = True


class EffectsGenerator:
    """
    Identity-effect enumerator and generator for unique {0,1}-effects (“extremal effects”).
    """

    def __init__(self, config: EffectsConfig):
        _require_mosek()
        self.cfg = config

        self._id_eff_flat: Optional[np.ndarray] = None

        # Cache by kind ("all"|"wiring"|"nonwiring") tied to the identity array object
        self._effects_flat_by_kind: dict[str, np.ndarray] = {}
        self._effects_src_id_eff: Optional[np.ndarray] = None

    @property
    def d(self) -> int:
        return (self.cfg.n_I * self.cfg.n_O) ** self.cfg.n_copies

    @property
    def ones_target(self) -> int:
        if self.cfg.ones_target is None:
            return int(self.cfg.n_O ** self.cfg.n_copies)
        return int(self.cfg.ones_target)

    @property
    def max_ones_per_identity(self) -> int:
        if self.cfg.max_ones_per_identity is None:
            return self.ones_target
        return int(self.cfg.max_ones_per_identity)

    def _save_pickle(self, arr: np.ndarray, path: SaveTarget) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(arr, f, protocol=pickle.HIGHEST_PROTOCOL)
        return p

    def _resolve_default_path(self, kind: str, save_dir: Optional[SaveTarget], prefix: Optional[str]) -> Path:
        if save_dir is None or prefix is None:
            raise ValueError("For default filenames, provide both save_dir and prefix.")
        save_dir = Path(save_dir)
        if kind == "id":
            return save_dir / f"id_eff_{prefix}.pkl"
        if kind == "effects":
            return save_dir / f"effects_01_{prefix}.pkl"
        raise ValueError(f"Unknown kind={kind!r}")

    # -------------------------
    # Algorithm 1: enumerate identity effects
    # -------------------------

    def _enumerate_identity_effects(self) -> np.ndarray:
        n_I, n_O, n_copies = self.cfg.n_I, self.cfg.n_O, self.cfg.n_copies
        d = self.d

        if self.cfg.verbose or self.cfg.print_counts:
            print(
                f"[effects_generation] Identity-effect total is unknown for (n_I={n_I}, n_O={n_O}, n_copies={n_copies}). "
                "This might take a while."
            )

        A = build_state_rows_local_product(n_I, n_O, n_copies)
        m = A.shape[0]
        ones_vec = np.ones(m, dtype=float)
        ones_target = float(self.ones_target)

        solutions: list[np.ndarray] = []

        while True:
            M = mf.Model("identity_effects")
            try:
                x = M.variable("x", d, mf.Domain.binary())

                # Identity constraints on local product vertices: A x = 1
                M.constraint(mf.Expr.mul(A, x), mf.Domain.equalsTo(ones_vec))

                # Fix number of ones in x
                M.constraint(mf.Expr.sum(x), mf.Domain.equalsTo(ones_target))

                # No-good cuts to enumerate distinct solutions
                for sol in solutions:
                    idx1 = [i for i, v in enumerate(sol) if v == 1]
                    idx0 = [i for i, v in enumerate(sol) if v == 0]
                    sum_ones = _sum_subset(x, idx1)
                    sum_x_zeros = _sum_subset(x, idx0)
                    lhs = mf.Expr.add(sum_ones, mf.Expr.sub(float(len(idx0)), sum_x_zeros))
                    M.constraint(lhs, mf.Domain.lessThan(float(d - 1)))

                M.objective(mf.ObjectiveSense.Minimize, mf.Expr.constTerm(0.0))
                M.solve()

                sol_vec = np.rint(x.level()).astype(int)
                sol_vec = np.clip(sol_vec, 0, 1)

                if any(np.array_equal(sol_vec, s) for s in solutions):
                    break
                solutions.append(sol_vec)

                if self.cfg.verbose:
                    print(f"[identity] found {len(solutions)}")

            except mf.SolutionError:
                break
            finally:
                M.dispose()

        if not solutions:
            return np.empty((0, d), dtype=self.cfg.out_dtype)
        id_eff = np.vstack(solutions).astype(self.cfg.out_dtype)
        if getattr(self.cfg, "prefer_constant_input_identities", False) and id_eff.shape[0] > 1:
            id_eff = _sort_identities_constant_inputs_first(id_eff, n_I, n_O, n_copies)
        return id_eff

    # -------------------------
    # Generate unique {0,1}-effects from identities (partition-by-signature)
    # -------------------------

    def _generate_extremal_effects(self, id_eff_flat: np.ndarray, *, which: str = "all") -> np.ndarray:
        n_I, n_O, n_copies = self.cfg.n_I, self.cfg.n_O, self.cfg.n_copies
        d = self.d

        which = which.lower().strip()
        if which not in {"all", "wiring", "nonwiring"}:
            raise ValueError("which must be one of: 'all', 'wiring', 'nonwiring'")
        n_I, n_O, n_copies = self.cfg.n_I, self.cfg.n_O, self.cfg.n_copies
        expected_total = known_total_effects(n_I, n_O, n_copies, which=which)

        if self.cfg.verbose or self.cfg.print_counts:
            if (n_I, n_O, n_copies) == (2, 2, 4):
                print(
                    "[effects_generation] WARNING: (n_I=2, n_O=2, n_copies=4) has an astronomically large known effect count. "
                    "Generating/storing all effects will almost surely exceed typical RAM."
                )

            if expected_total is None:
                print(
                    f"[effects_generation] We don't know the total number of effects for (n_I={n_I}, n_O={n_O}, n_copies={n_copies}, which={which}). "
                    "This might take a while."
                )
            else:
                msg = (
                    f"[effects_generation] Known effect total for (n_I={n_I}, n_O={n_O}, n_copies={n_copies}, which={which}): {expected_total}"
                )
                print(msg)

        A1 = gen_single_system_vertices(n_I, n_O)
        SL = tensor_power_rows((A1 > 0.5).astype(np.float64), n_copies).astype(np.int8)
        mL = SL.shape[0]

        if id_eff_flat is None or id_eff_flat.size == 0 or id_eff_flat.shape[0] == 0:
            return np.empty((0, d), dtype=self.cfg.out_dtype)

        # Enumerate all subeffect masks
        all_masks: set[int] = set()
        max_ones = self.max_ones_per_identity

        for r in range(id_eff_flat.shape[0]):
            flat = id_eff_flat[r].astype(np.int8)
            ones = int(flat.sum())
            if ones > max_ones:
                raise ValueError(
                    f"Identity #{r} has {ones} ones; enumerating 2^{ones} subeffects is too large.\n"
                    f"Increase max_ones_per_identity only if intended."
                )
            base_mask = _flat01_to_mask(flat)
            for sub in _iter_submasks(base_mask):
                all_masks.add(sub)

        if not all_masks:
            return np.empty((0, d), dtype=self.cfg.out_dtype)

        # Partition-by-signature bookkeeping:
        # For each signature store:
        #   any_rep:     canonical representative for that signature
        #   wiring_rep:  canonical wiring representative if signature admits one, else None
        # Representative selection rule is controlled by cfg.prefer_constant_input_effect_reps.
        sig_to_choice: dict[
            bytes,
            tuple[
                tuple[int, tuple],
                Optional[tuple[int, tuple]],
            ],
        ] = {}

        def _better_rep(new_mask: int, new_score: tuple, old: tuple[int, tuple]) -> bool:
            """Return True if (new_mask,new_score) should replace old."""
            old_mask, old_score = old
            if self.cfg.prefer_constant_input_effect_reps:
                if new_score < old_score:
                    return True
                if new_score == old_score and new_mask < old_mask:
                    return True
                return False
            # legacy: smallest mask
            return new_mask < old_mask

        n_sig = 0
        step = _progress_step(expected_total) if (expected_total is not None) else None

        for mask in all_masks:
            idxs = _indices_from_mask(mask)

            # signature key
            if idxs:
                L = SL[:, idxs].sum(axis=1).astype(np.int32)
            else:
                L = np.zeros(mL, dtype=np.int32)
            key = L.tobytes()

            wiring = _idxs_is_wiring(idxs, n_I, n_O, n_copies)

            score = _mask_input_constancy_score(mask, n_I=n_I, n_O=n_O, n_copies=n_copies)

            if key not in sig_to_choice:
                any_rep = (mask, score)
                wiring_rep = (mask, score) if wiring else None
                sig_to_choice[key] = (any_rep, wiring_rep)

                n_sig += 1
                if self.cfg.verbose and expected_total is not None and step is not None:
                    if (n_sig % step == 0) or (n_sig == expected_total):
                        pct = 100.0 * n_sig / float(expected_total)
                        print(f"[effects] discovered {n_sig}/{expected_total} signatures ({pct:.2f}%)")
                elif self.cfg.verbose and expected_total is None:
                    # Unknown total; still show something lightweight.
                    if n_sig % 1000 == 0:
                        print(f"[effects] discovered {n_sig} signatures")
            else:
                any_rep, wiring_rep = sig_to_choice[key]

                # Update "any" representative
                if _better_rep(mask, score, any_rep):
                    any_rep = (mask, score)

                # Update wiring representative if applicable
                if wiring:
                    if wiring_rep is None or _better_rep(mask, score, wiring_rep):
                        wiring_rep = (mask, score)

                sig_to_choice[key] = (any_rep, wiring_rep)

        # Selection rules (guaranteed partition):
        if which == "wiring":
            chosen = [w[0] for (a, w) in sig_to_choice.values() if w is not None]

        elif which == "nonwiring":
            chosen = [a[0] for (a, w) in sig_to_choice.values() if w is None]

        else:  # which == "all"
            chosen = [(w[0] if w is not None else a[0]) for (a, w) in sig_to_choice.values()]

        if not chosen:
            return np.empty((0, d), dtype=self.cfg.out_dtype)

        effects = np.zeros((len(chosen), d), dtype=np.int8)
        for t, mask in enumerate(chosen):
            effects[t] = _mask_to_flat01(int(mask), d)

        return effects.astype(self.cfg.out_dtype)

    # -------------------------
    # Public API: two callables
    # -------------------------

    def get_id_effects(
        self,
        *,
        save_to: Optional[SaveTarget] = None,
        save_dir: Optional[SaveTarget] = None,
        prefix: Optional[str] = None,
        return_array: bool = True,
        force_recompute: bool = False,
    ) -> Optional[np.ndarray]:
        """
        Compute (or return cached) identity effects.

        Saving options:
          - save_to="path/to/file.pkl" (explicit filename you choose)
          - save_dir="outdir", prefix="..." (uses id_eff_<prefix>.pkl)
        """
        if force_recompute or self._id_eff_flat is None:
            self._id_eff_flat = self._enumerate_identity_effects()

        saved_path: Optional[Path] = None
        if save_to is not None:
            saved_path = self._save_pickle(self._id_eff_flat, save_to)
        elif save_dir is not None or prefix is not None:
            path = self._resolve_default_path("id", save_dir, prefix)
            saved_path = self._save_pickle(self._id_eff_flat, path)

        if self.cfg.print_counts:
            n_id = int(self._id_eff_flat.shape[0])
            print(f"[get_id_effects] identity effects: {n_id}")

        if saved_path is not None and self.cfg.print_save_paths:
            print(f"[get_id_effects] saved to: {saved_path}")

        return self._id_eff_flat if return_array else None

    def get_extremal_effects(
        self,
        *,
        id_effects: Optional[np.ndarray] = None,
        which: str = "all",          # "all" | "wiring" | "nonwiring"
        prompt_user: bool = False,   # prompts all vs wiring (nonwiring can be requested via which)
        save_to: Optional[SaveTarget] = None,
        save_dir: Optional[SaveTarget] = None,
        prefix: Optional[str] = None,
        return_array: bool = True,
        force_recompute: bool = False,
    ) -> Optional[np.ndarray]:
        """
        Compute (or return cached) unique {0,1}-effects generated from identities,
        partitioned by wiring/nonwiring at the SIGNATURE level (general case).

        If id_effects is None, it uses cached identities or computes them.

        which:
          - "all":       one rep per signature, wiring rep if it exists else any rep
          - "wiring":    one rep per signature among signatures that admit a wiring rep
          - "nonwiring": one rep per signature among signatures that admit NO wiring rep

        This guarantees:  count(all) = count(wiring) + count(nonwiring).

        prompt_user=True:
          Prompts: (a)ll or (w)iring, default all.

        Saving options:
          - save_to="path/to/file.pkl" (explicit filename you choose)
          - save_dir="outdir", prefix="..." (uses effects_01_<prefix>.pkl)
        """
        if prompt_user:
            ans = input("Return (a)ll effects or only (w)iring effects? [a/w, default=a]: ").strip().lower()
            which = "wiring" if ans.startswith("w") else "all"

        which = which.lower().strip()
        if which not in {"all", "wiring", "nonwiring"}:
            raise ValueError("which must be one of: 'all', 'wiring', 'nonwiring'")

        n_I, n_O, n_copies = self.cfg.n_I, self.cfg.n_O, self.cfg.n_copies

        expected_total = known_total_effects(n_I, n_O, n_copies, which=which)

        if self.cfg.verbose or self.cfg.print_counts:
            if (n_I, n_O, n_copies) == (2, 2, 4):
                print(
                    "[effects_generation] WARNING: (n_I=2, n_O=2, n_copies=4) has an astronomically large known effect count. "
                    "Generating/storing all effects will almost surely exceed typical RAM."
                )

            if expected_total is None:
                print(
                    f"[effects_generation] We don't know the total number of effects for (n_I={n_I}, n_O={n_O}, n_copies={n_copies}, which={which}). "
                    "This might take a while."
                )
            else:
                msg = (
                    f"[effects_generation] Known effect total for (n_I={n_I}, n_O={n_O}, n_copies={n_copies}, which={which}): {expected_total}"
                )
                print(msg)

        if id_effects is None:
            id_effects = self.get_id_effects(return_array=True)

        # If identities object changed or forced, drop cached effects
        if force_recompute or (self._effects_src_id_eff is not id_effects):
            self._effects_flat_by_kind.clear()
            self._effects_src_id_eff = id_effects

        if which not in self._effects_flat_by_kind:
            self._effects_flat_by_kind[which] = self._generate_extremal_effects(id_effects, which=which)

        out = self._effects_flat_by_kind[which]

        saved_path: Optional[Path] = None
        if save_to is not None:
            saved_path = self._save_pickle(out, save_to)
        elif save_dir is not None or prefix is not None:
            path = self._resolve_default_path("effects", save_dir, prefix)
            saved_path = self._save_pickle(out, path)

        if self.cfg.print_counts:
            n_eff = int(out.shape[0])
            print(f"[get_extremal_effects:{which}] extremal effects: {n_eff}")

        if saved_path is not None and self.cfg.print_save_paths:
            print(f"[get_extremal_effects:{which}] saved to: {saved_path}")

        return out if return_array else None



