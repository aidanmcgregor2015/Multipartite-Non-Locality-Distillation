#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union, Literal, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import numpy as np
import pickle
from numba import njit, prange
import ast
import itertools
import importlib

SaveTarget = Union[str, Path]
OutputMode = Literal["indices", "flat", "tensor"]


# -------------------------
# Known totals (optional) for wiring generation (progress / warnings)
# -------------------------
# Fill this dictionary with any wiring totals you already know.
# Key: (n_I_effects, n_O_effects, n_copies, n_O_wir, effects_which)
# Value: total number of wirings produced by WiringGenerator.generate_wiring_indices (rows).
#
# If a key is not listed, we print that the total is unknown and continue anyway.
KNOWN_TOTAL_WIRINGS: Dict[Tuple[int, int, int, int, str], int] = {
    # Example:
    # (2, 2, 3, 2, "all"): 28886,
}


def known_total_wirings(
    n_I_effects: int,
    n_O_effects: int,
    n_copies: int,
    n_O_wir: int,
    effects_which: str,
) -> Optional[int]:
    key = (int(n_I_effects), int(n_O_effects), int(n_copies), int(n_O_wir), str(effects_which).lower().strip())
    return KNOWN_TOTAL_WIRINGS.get(key)

def _import_effects_module():
    """Import the effects_generation module (expected filename: effects_generation.py)."""
    for name in ("effects_generation",):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError:
            continue
    return None




def _known_effect_total_from_effects_module(
    n_I: int, n_O: int, n_copies: int, which: str
) -> Optional[int]:
    # Import lazily to avoid import-time coupling/cycles.
    mod = _import_effects_module()
    if mod is None:
        return None
    fn = getattr(mod, "known_total_effects", None)
    if fn is None:
        return None
    try:
        return fn(n_I, n_O, n_copies, which=which)
    except Exception:
        return None


def _fmt_scenario_effects(n_I: int, n_O: int, n_copies: int, which: str) -> str:
    return f"(n_I={n_I}, n_O={n_O}, n_copies={n_copies}, effects_which={which})"


def _fmt_scenario_wirings(n_I: int, n_O: int, n_copies: int, n_O_wir: int, which: str) -> str:
    return f"(n_I={n_I}, n_O={n_O}, n_copies={n_copies}, n_O_wir={n_O_wir}, effects_which={which})"



# -------------------------
# Bit-packing utilities (NumPy side)
# -------------------------

def pack01_to_u64(x01: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Pack a {0,1} matrix of shape (N, d) into uint64 words.
    Returns (packed, d) where packed has shape (N, W) with W=ceil(d/64).
    Uses little-endian bit order within bytes/words.
    """
    x01 = np.asarray(x01)
    if x01.ndim != 2:
        raise ValueError("pack01_to_u64 expects a 2D array (N, d).")
    if not (np.issubdtype(x01.dtype, np.integer) or x01.dtype == np.bool_):
        raise ValueError("pack01_to_u64 expects integer/bool inputs.")
    if np.any((x01 != 0) & (x01 != 1)):
        raise ValueError("pack01_to_u64 expects only 0/1 entries.")

    _, d = x01.shape
    bits = x01.astype(np.uint8, copy=False)

    packed_bytes = np.packbits(bits, axis=1, bitorder="little")  # (N, ceil(d/8))
    byte_cols = packed_bytes.shape[1]
    pad = (-byte_cols) % 8
    if pad:
        packed_bytes = np.pad(packed_bytes, ((0, 0), (0, pad)), mode="constant", constant_values=0)

    packed_u64 = np.ascontiguousarray(packed_bytes).view(np.uint64)  # (N, ceil(d/64))
    return packed_u64, d


# -------------------------
# Numba bit-ops
# -------------------------

@njit(inline="always")
def _popcount_u64(x: np.uint64) -> np.int32:
    x = x - ((x >> 1) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> 2) & np.uint64(0x3333333333333333))
    x = (x + (x >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
    x = x + (x >> 8)
    x = x + (x >> 16)
    x = x + (x >> 32)
    return np.int32(x & np.uint64(0x7F))


@njit(parallel=True)
def popcount_rows_u64(masks: np.ndarray) -> np.ndarray:
    N, W = masks.shape
    out = np.zeros(N, dtype=np.int32)
    for i in prange(N):
        s = np.int32(0)
        for w in range(W):
            s += _popcount_u64(masks[i, w])
        out[i] = s
    return out


@njit(inline="always")
def is_subset_u64(a: np.ndarray, b: np.ndarray) -> bool:
    """True iff a ⊆ b."""
    W = a.shape[0]
    for w in range(W):
        if (a[w] & (~b[w])) != 0:
            return False
    return True


@njit(inline="always")
def is_disjoint_u64(a: np.ndarray, b: np.ndarray) -> bool:
    """True iff (a & b) == 0."""
    W = a.shape[0]
    for w in range(W):
        if (a[w] & b[w]) != 0:
            return False
    return True


@njit(inline="always")
def union_subset_of_identity_2(ei: np.ndarray, ej: np.ndarray, I: np.ndarray) -> bool:
    """True iff (ei | ej) ⊆ I (no allocations)."""
    W = I.shape[0]
    for w in range(W):
        if ((ei[w] | ej[w]) & (~I[w])) != 0:
            return False
    return True


@njit(inline="always")
def or_into(dst: np.ndarray, src: np.ndarray) -> None:
    W = dst.shape[0]
    for w in range(W):
        dst[w] |= src[w]


@njit(inline="always")
def copy_u64(dst: np.ndarray, src: np.ndarray) -> None:
    W = dst.shape[0]
    for w in range(W):
        dst[w] = src[w]


@njit(inline="always")
def has_prior_identity_containing_mask(id_masks: np.ndarray, upto_k: int, mask: np.ndarray) -> bool:
    """True iff ∃ kk < upto_k with mask ⊆ id_masks[kk]."""
    for kk in range(upto_k):
        if is_subset_u64(mask, id_masks[kk]):
            return True
    return False


@njit(inline="always")
def has_prior_identity_containing_union2(id_masks: np.ndarray, upto_k: int, ei: np.ndarray, ej: np.ndarray) -> bool:
    """True iff ∃ kk < upto_k with (ei|ej) ⊆ id_masks[kk]."""
    for kk in range(upto_k):
        if union_subset_of_identity_2(ei, ej, id_masks[kk]):
            return True
    return False


@njit(parallel=True)
def _pick_first_identity_per_effect(id_masks: np.ndarray, eff_masks: np.ndarray) -> np.ndarray:
    """
    For each effect i, find the first identity k such that eff_i ⊆ id_k.
    Returns first_id[i] = k, or -1 if none found.
    """
    n_id = id_masks.shape[0]
    n_eff = eff_masks.shape[0]
    out = np.full(n_eff, -1, dtype=np.int32)

    for i in prange(n_eff):
        for k in range(n_id):
            if is_subset_u64(eff_masks[i], id_masks[k]):
                out[i] = k
                break
    return out


# -------------------------
# n_O_wir = 3 (FIRST identity only; include swapped pairs always True)
# -------------------------

@njit(parallel=True)
def _count_wirings_o3_firstid(
    id_masks: np.ndarray, eff_masks: np.ndarray,
    id_pop: np.ndarray, eff_pop: np.ndarray
) -> np.ndarray:
    """
    Count wirings for n_O_wir=3 using the FIRST containing identity only.
    No max-candidate cap: candidate list allocated at exact size per identity.
    """
    n_id, W = id_masks.shape
    n_eff = eff_masks.shape[0]
    counts = np.zeros(n_id, dtype=np.int64)

    for k in prange(n_id):
        I = id_masks[k]
        ones_I = id_pop[k]

        # First pass: count candidate effects i with eff_i ⊆ I.
        c = 0
        for i in range(n_eff):
            if eff_pop[i] <= ones_I and is_subset_u64(eff_masks[i], I):
                c += 1

        if c <= 1:
            counts[k] = 0
            continue

        # Second pass: materialize candidates.
        cand = np.empty(c, dtype=np.int32)
        cc = 0
        for i in range(n_eff):
            if eff_pop[i] <= ones_I and is_subset_u64(eff_masks[i], I):
                cand[cc] = i
                cc += 1

        total = np.int64(0)
        for u in range(c):
            ei_idx = cand[u]
            ei = eff_masks[ei_idx]
            for v in range(u + 1, c):
                ej_idx = cand[v]
                ej = eff_masks[ej_idx]

                if is_disjoint_u64(ei, ej):
                    if not has_prior_identity_containing_union2(id_masks, k, ei, ej):
                        total += 2  # swapped always included

        counts[k] = total

    return counts


@njit(parallel=True)
def _fill_wirings_o3_firstid(
    id_masks: np.ndarray, eff_masks: np.ndarray,
    id_pop: np.ndarray, eff_pop: np.ndarray,
    offsets: np.ndarray,
    out_idx: np.ndarray
) -> None:
    """
    Fill wiring indices for n_O_wir=3 using the FIRST containing identity only.
    No max-candidate cap: candidate list allocated at exact size per identity.
    """
    n_id, W = id_masks.shape
    n_eff = eff_masks.shape[0]

    for k in prange(n_id):
        start = offsets[k]
        if start < 0:
            continue

        I = id_masks[k]
        ones_I = id_pop[k]

        # Count candidates
        c = 0
        for i in range(n_eff):
            if eff_pop[i] <= ones_I and is_subset_u64(eff_masks[i], I):
                c += 1

        if c <= 1:
            continue

        cand = np.empty(c, dtype=np.int32)
        cc = 0
        for i in range(n_eff):
            if eff_pop[i] <= ones_I and is_subset_u64(eff_masks[i], I):
                cand[cc] = i
                cc += 1

        write_pos = start
        for u in range(c):
            ei_idx = cand[u]
            ei = eff_masks[ei_idx]
            for v in range(u + 1, c):
                ej_idx = cand[v]
                ej = eff_masks[ej_idx]

                if is_disjoint_u64(ei, ej):
                    if not has_prior_identity_containing_union2(id_masks, k, ei, ej):
                        # (ei, ej)
                        out_idx[write_pos, 0] = k
                        out_idx[write_pos, 1] = ei_idx
                        out_idx[write_pos, 2] = ej_idx
                        write_pos += 1
                        # (ej, ei)
                        out_idx[write_pos, 0] = k
                        out_idx[write_pos, 1] = ej_idx
                        out_idx[write_pos, 2] = ei_idx
                        write_pos += 1


# -------------------------
# n_O_wir >= 4: canonical combinations only (FIRST identity only)
# -------------------------

@njit
def _count_combos_disjoint_k_firstid(
    cand: np.ndarray,
    eff_masks: np.ndarray,
    id_masks: np.ndarray,
    id_idx: int,
    k_choose: int
) -> np.int64:
    c = cand.shape[0]
    if k_choose <= 0 or c < k_choose:
        return np.int64(0)

    W = eff_masks.shape[1]
    used_stack = np.zeros((k_choose + 1, W), dtype=np.uint64)
    chosen_pos = np.empty(k_choose, dtype=np.int32)
    next_pos = np.zeros(k_choose, dtype=np.int32)

    depth = 0
    total = np.int64(0)
    next_pos[0] = 0

    while True:
        if depth == k_choose:
            if not has_prior_identity_containing_mask(id_masks, id_idx, used_stack[depth]):
                total += 1
            depth -= 1
            if depth < 0:
                break
            continue

        start = next_pos[depth]
        if depth > 0:
            prev = chosen_pos[depth - 1]
            if start <= prev:
                start = prev + 1

        found = False
        for p in range(start, c):
            idx = cand[p]
            if is_disjoint_u64(eff_masks[idx], used_stack[depth]):
                chosen_pos[depth] = p
                copy_u64(used_stack[depth + 1], used_stack[depth])
                or_into(used_stack[depth + 1], eff_masks[idx])

                next_pos[depth] = p + 1
                depth += 1
                if depth < k_choose:
                    next_pos[depth] = 0
                found = True
                break

        if not found:
            if depth == 0:
                break
            depth -= 1

    return total


@njit
def _fill_combos_disjoint_k_firstid(
    cand: np.ndarray,
    eff_masks: np.ndarray,
    id_masks: np.ndarray,
    id_idx: int,
    k_choose: int,
    out_idx: np.ndarray,
    out_start: int
) -> int:
    c = cand.shape[0]
    if k_choose <= 0 or c < k_choose:
        return 0

    W = eff_masks.shape[1]
    used_stack = np.zeros((k_choose + 1, W), dtype=np.uint64)
    chosen_pos = np.empty(k_choose, dtype=np.int32)
    next_pos = np.zeros(k_choose, dtype=np.int32)

    depth = 0
    written = 0
    next_pos[0] = 0

    while True:
        if depth == k_choose:
            if not has_prior_identity_containing_mask(id_masks, id_idx, used_stack[depth]):
                row = out_start + written
                out_idx[row, 0] = id_idx
                for t in range(k_choose):
                    out_idx[row, 1 + t] = cand[chosen_pos[t]]
                written += 1

            depth -= 1
            if depth < 0:
                break
            continue

        start = next_pos[depth]
        if depth > 0:
            prev = chosen_pos[depth - 1]
            if start <= prev:
                start = prev + 1

        found = False
        for p in range(start, c):
            idx = cand[p]
            if is_disjoint_u64(eff_masks[idx], used_stack[depth]):
                chosen_pos[depth] = p
                copy_u64(used_stack[depth + 1], used_stack[depth])
                or_into(used_stack[depth + 1], eff_masks[idx])

                next_pos[depth] = p + 1
                depth += 1
                if depth < k_choose:
                    next_pos[depth] = 0
                found = True
                break

        if not found:
            if depth == 0:
                break
            depth -= 1

    return written


@njit(parallel=True)
def _count_wirings_ok_firstid(
    id_masks: np.ndarray, eff_masks: np.ndarray,
    id_pop: np.ndarray, eff_pop: np.ndarray,
    k_choose: int
) -> np.ndarray:
    """
    Count wirings for n_O_wir >= 4 (choose k_choose = n_O_wir-1 disjoint effects),
    using the FIRST containing identity only.
    No max-candidate cap: candidate list allocated at exact size per identity.
    """
    n_id, W = id_masks.shape
    n_eff = eff_masks.shape[0]
    counts = np.zeros(n_id, dtype=np.int64)

    for k in prange(n_id):
        I = id_masks[k]
        ones_I = id_pop[k]

        # Count candidates
        c = 0
        for i in range(n_eff):
            if eff_pop[i] <= ones_I and is_subset_u64(eff_masks[i], I):
                c += 1

        if c < k_choose:
            counts[k] = 0
            continue

        cand = np.empty(c, dtype=np.int32)
        cc = 0
        for i in range(n_eff):
            if eff_pop[i] <= ones_I and is_subset_u64(eff_masks[i], I):
                cand[cc] = i
                cc += 1

        counts[k] = _count_combos_disjoint_k_firstid(cand, eff_masks, id_masks, k, k_choose)

    return counts


@njit(parallel=True)
def _fill_wirings_ok_firstid(
    id_masks: np.ndarray, eff_masks: np.ndarray,
    id_pop: np.ndarray, eff_pop: np.ndarray,
    k_choose: int,
    offsets: np.ndarray,
    out_idx: np.ndarray
) -> None:
    """
    Fill wiring indices for n_O_wir >= 4 using the FIRST containing identity only.
    No max-candidate cap: candidate list allocated at exact size per identity.
    """
    n_id, W = id_masks.shape
    n_eff = eff_masks.shape[0]

    for k in prange(n_id):
        start = offsets[k]
        if start < 0:
            continue

        I = id_masks[k]
        ones_I = id_pop[k]

        # Count candidates
        c = 0
        for i in range(n_eff):
            if eff_pop[i] <= ones_I and is_subset_u64(eff_masks[i], I):
                c += 1

        if c < k_choose:
            continue

        cand = np.empty(c, dtype=np.int32)
        cc = 0
        for i in range(n_eff):
            if eff_pop[i] <= ones_I and is_subset_u64(eff_masks[i], I):
                cand[cc] = i
                cc += 1

        _fill_combos_disjoint_k_firstid(cand, eff_masks, id_masks, k, k_choose, out_idx, start)


# -------------------------
# Materialization: build full wiring effects from indices
# -------------------------

@njit(parallel=True)
def build_wirings_flat_from_indices(
    id_eff_flat: np.ndarray,
    effects_flat: np.ndarray,
    wiring_idx: np.ndarray,
    n_O_wir: int
) -> np.ndarray:
    N = wiring_idx.shape[0]
    d = id_eff_flat.shape[1]
    out = np.zeros((N, n_O_wir, d), dtype=np.int8)

    for t in prange(N):
        id_idx = wiring_idx[t, 0]

        rem = np.empty(d, dtype=np.int16)
        for j in range(d):
            rem[j] = id_eff_flat[id_idx, j]

        for a in range(n_O_wir - 1):
            e_idx = wiring_idx[t, 1 + a]
            for j in range(d):
                v = effects_flat[e_idx, j]
                out[t, a, j] = np.int8(v)
                rem[j] -= v

        for j in range(d):
            out[t, n_O_wir - 1, j] = np.int8(rem[j])

    return out


# -------------------------
# Public API
# -------------------------

EffectsWhich = Literal["all", "wiring", "nonwiring"]  # matches EffectsGenerator.get_extremal_effects(which=...)


@dataclass
class WiringConfig:
    # Effect space
    n_I_effects: int
    n_O_effects: int
    n_copies: int

    # Wiring space
    n_O_wir: int

    # NEW: choose which types of effects are used as the candidate pool
    # - "all": use EffectsGenerator default: one rep per signature (prefers wiring rep if exists)
    # - "wiring": only effects classified as wiring (one rep per signature among those)
    # - "nonwiring": only effects classified as nonwiring (one rep per signature among those)
    effects_which: EffectsWhich = "all"

    # Optional; ignored because broadcast_over_n_I_wir is always False
    n_I_wir: int = 1

    # Fixed defaults per your request:
    include_swapped_pairs_o3: bool = True
    pick_first_identity_only: bool = True
    print_counts: bool = True
    broadcast_over_n_I_wir: bool = False

    # Saving
    save_to: Optional[SaveTarget] = None
    save_protocol: int = pickle.HIGHEST_PROTOCOL


class WiringGenerator:
    def __init__(self, cfg: WiringConfig):
        self.cfg = cfg
        # Enforce your required defaults
        self.cfg.broadcast_over_n_I_wir = False
        self.cfg.include_swapped_pairs_o3 = True
        self.cfg.pick_first_identity_only = True
        self.cfg.print_counts = True

    @property
    def d(self) -> int:
        return (self.cfg.n_I_effects * self.cfg.n_O_effects) ** self.cfg.n_copies

    def _save_pickle(self, obj, path: SaveTarget) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(obj, f, protocol=self.cfg.save_protocol)
        return p

    def generate_wiring_indices(self, id_eff_flat: np.ndarray, effects_flat: np.ndarray) -> np.ndarray:
        id_eff_flat = np.asarray(id_eff_flat)
        effects_flat = np.asarray(effects_flat)

        if id_eff_flat.ndim != 2 or effects_flat.ndim != 2:
            raise ValueError("id_eff_flat and effects_flat must both be 2D arrays (N, d).")
        if id_eff_flat.shape[1] != effects_flat.shape[1]:
            raise ValueError("id_eff_flat and effects_flat must have the same second dimension d.")
        if id_eff_flat.shape[1] != self.d:
            raise ValueError(f"Expected d={self.d} from config, but arrays have d={id_eff_flat.shape[1]}.")

        if np.any((id_eff_flat != 0) & (id_eff_flat != 1)):
            raise ValueError("id_eff_flat must be binary (0/1).")
        if np.any((effects_flat != 0) & (effects_flat != 1)):
            raise ValueError("effects_flat must be binary (0/1).")

        n_O = self.cfg.n_O_wir
        if n_O < 2:
            raise ValueError("n_O_wir must be >= 2.")

        # Known totals (optional): warn when unknown, show the known number when available.
        expected_total = known_total_wirings(
            self.cfg.n_I_effects, self.cfg.n_O_effects, self.cfg.n_copies, n_O, self.cfg.effects_which
        )
        if expected_total is None and n_O == 2:
            # For n_O_wir=2, number of wirings equals number of effects used.
            expected_total = _known_effect_total_from_effects_module(
                self.cfg.n_I_effects, self.cfg.n_O_effects, self.cfg.n_copies, which=self.cfg.effects_which
            )

        if self.cfg.print_counts:
            scenario = _fmt_scenario_wirings(
                self.cfg.n_I_effects, self.cfg.n_O_effects, self.cfg.n_copies, n_O, self.cfg.effects_which
            )
            if expected_total is None:
                print(f"[generate_wiring_indices] Total number of wirings is unknown for {scenario}. This might take a while.")
            else:
                print(f"[generate_wiring_indices] Known wiring total for {scenario}: {expected_total}")

        id_masks, _ = pack01_to_u64(id_eff_flat.astype(np.uint8, copy=False))
        eff_masks, _ = pack01_to_u64(effects_flat.astype(np.uint8, copy=False))

        # n_O == 2: exactly one wiring per effect (pick first containing identity)
        if n_O == 2:
            first_id = _pick_first_identity_per_effect(id_masks, eff_masks)
            if np.any(first_id < 0):
                bad = int(np.flatnonzero(first_id < 0)[0])
                raise ValueError(
                    f"Effect {bad} is not contained in any identity. "
                    "Unexpected if extremal effects were generated from identities."
                )
            out_idx = np.empty((eff_masks.shape[0], 2), dtype=np.int32)
            out_idx[:, 0] = first_id
            out_idx[:, 1] = np.arange(eff_masks.shape[0], dtype=np.int32)

            n_found = int(out_idx.shape[0])
            if self.cfg.print_counts:
                if expected_total is None:
                    print(f"[generate_wiring_indices] wirings: {n_found}  (n_O_wir=2)")
                else:
                    pct = 100.0 * n_found / float(expected_total) if expected_total else 100.0
                    print(f"[generate_wiring_indices] wirings: {n_found}/{expected_total} ({pct:.2f}%)  (n_O_wir=2)")
            return out_idx

        # For n_O >= 3 we need popcounts to prune candidates
        id_pop = popcount_rows_u64(id_masks)
        eff_pop = popcount_rows_u64(eff_masks)

        n_id = id_masks.shape[0]

        if n_O == 3:
            counts = _count_wirings_o3_firstid(id_masks, eff_masks, id_pop, eff_pop)
        else:
            k_choose = n_O - 1
            counts = _count_wirings_ok_firstid(id_masks, eff_masks, id_pop, eff_pop, k_choose)

        offsets = np.empty(n_id, dtype=np.int64)
        total = np.int64(0)
        for k in range(n_id):
            offsets[k] = total
            total += counts[k]

        if total == 0:
            if self.cfg.print_counts:
                if expected_total is None:
                    print(f"[generate_wiring_indices] wirings: 0  (n_O_wir={n_O})")
                else:
                    print(f"[generate_wiring_indices] wirings: 0/{expected_total} (0.00%)  (n_O_wir={n_O})")
            return np.empty((0, n_O), dtype=np.int32)

        out_idx = np.empty((int(total), n_O), dtype=np.int32)

        if n_O == 3:
            _fill_wirings_o3_firstid(id_masks, eff_masks, id_pop, eff_pop, offsets, out_idx)
        else:
            k_choose = n_O - 1
            _fill_wirings_ok_firstid(id_masks, eff_masks, id_pop, eff_pop, k_choose, offsets, out_idx)

        n_found = int(out_idx.shape[0])
        if self.cfg.print_counts:
            if expected_total is None:
                print(f"[generate_wiring_indices] wirings: {n_found}  (n_O_wir={n_O})")
            else:
                pct = 100.0 * n_found / float(expected_total) if expected_total else 100.0
                print(f"[generate_wiring_indices] wirings: {n_found}/{expected_total} ({pct:.2f}%)  (n_O_wir={n_O})")
        return out_idx

    def materialize_wirings(self, id_eff_flat: np.ndarray, effects_flat: np.ndarray, wiring_idx: np.ndarray) -> np.ndarray:
        n_O = self.cfg.n_O_wir
        n_Ie = self.cfg.n_I_effects
        n_Oe = self.cfg.n_O_effects
        K = self.cfg.n_copies

        id_eff_flat = np.asarray(id_eff_flat, dtype=np.int8)
        effects_flat = np.asarray(effects_flat, dtype=np.int8)
        wiring_idx = np.asarray(wiring_idx, dtype=np.int32)

        if wiring_idx.ndim != 2 or wiring_idx.shape[1] != n_O:
            raise ValueError(f"wiring_idx must have shape (N, {n_O}).")

        # flat shape: (Nw, n_O_wir, d) where d=(n_Ie*n_Oe)^K, with per-copy interleaved ordering:
        #   (x1,a1,x2,a2,...,xK,aK)
        flat = build_wirings_flat_from_indices(id_eff_flat, effects_flat, wiring_idx, n_O)

        # Convert to tensor with grouped axes:
        #   (Nw, n_O_wir, x1,...,xK, a1,...,aK)
        Nw = flat.shape[0]
        inter = flat.reshape((Nw, n_O) + (n_Ie, n_Oe) * K)  # (Nw, o, x1,a1,x2,a2,...)
        perm = [0, 1] + [2 + 2*i for i in range(K)] + [2 + 2*i + 1 for i in range(K)]
        tensor = inter.transpose(perm)

        print(f"[materialize_wirings] tensor shape: {tensor.shape}")
        return tensor

    def run(self, id_eff_flat: np.ndarray, effects_flat: np.ndarray):
        wiring_idx = self.generate_wiring_indices(id_eff_flat, effects_flat)

        result = self.materialize_wirings(id_eff_flat, effects_flat, wiring_idx)

        if self.cfg.save_to is not None:
            saved_path = self._save_pickle(result, self.cfg.save_to)
            print(f"[run] saved to: {saved_path}")

        return result


# -------------------------
# End-to-end helper using effects_generation
# -------------------------

def generate_wirings_via_effects_generation(
    *,
    effects_cfg,                 # EffectsConfig from effects_generation
    wiring_cfg: WiringConfig,
    id_save_to: Optional[SaveTarget] = None,
    ext_save_to: Optional[SaveTarget] = None,
    wirings_save_to: Optional[SaveTarget] = None,
):
    # Use the module that defined EffectsConfig/EffectsGenerator (based on effects_cfg instance).
    try:
        effects_mod = importlib.import_module(effects_cfg.__class__.__module__)
    except Exception:
        effects_mod = _import_effects_module()
    if effects_mod is None or not hasattr(effects_mod, "EffectsGenerator"):
        raise ModuleNotFoundError(
            "Could not import effects_generation. Ensure effects_generation.py is on PYTHONPATH."
        )
    EffectsGenerator = effects_mod.EffectsGenerator

    if (wiring_cfg.n_I_effects != effects_cfg.n_I or
        wiring_cfg.n_O_effects != effects_cfg.n_O or
        wiring_cfg.n_copies != effects_cfg.n_copies):
        raise ValueError(
            "Mismatch between wiring effect-space and effects_cfg:\n"
            f"  wiring_cfg: n_I={wiring_cfg.n_I_effects}, n_O={wiring_cfg.n_O_effects}, n_copies={wiring_cfg.n_copies}\n"
            f"  effects_cfg: n_I={effects_cfg.n_I}, n_O={effects_cfg.n_O}, n_copies={effects_cfg.n_copies}\n"
        )


    # Known totals (optional): print a warning when unknown, and the known number when available.
    if wiring_cfg.print_counts:
        exp_eff = _known_effect_total_from_effects_module(
            effects_cfg.n_I, effects_cfg.n_O, effects_cfg.n_copies, which=wiring_cfg.effects_which
        )
        if exp_eff is None:
            print(
                "[generate_wirings_via_effects_generation] Total number of effects is unknown for "
                + _fmt_scenario_effects(effects_cfg.n_I, effects_cfg.n_O, effects_cfg.n_copies, wiring_cfg.effects_which)
                + ". This might take a while."
            )
        else:
            print(
                "[generate_wirings_via_effects_generation] Known effect total for "
                + _fmt_scenario_effects(effects_cfg.n_I, effects_cfg.n_O, effects_cfg.n_copies, wiring_cfg.effects_which)
                + f": {exp_eff}"
            )

        exp_w = known_total_wirings(
            wiring_cfg.n_I_effects, wiring_cfg.n_O_effects, wiring_cfg.n_copies, wiring_cfg.n_O_wir, wiring_cfg.effects_which
        )
        if exp_w is None and wiring_cfg.n_O_wir == 2:
            # For n_O_wir=2, number of wirings equals number of effects used.
            exp_w = exp_eff

        if exp_w is None:
            print(
                "[generate_wirings_via_effects_generation] Total number of wirings is unknown for "
                + _fmt_scenario_wirings(
                    wiring_cfg.n_I_effects, wiring_cfg.n_O_effects, wiring_cfg.n_copies, wiring_cfg.n_O_wir, wiring_cfg.effects_which
                )
                + ". This might take a while."
            )
        else:
            print(
                "[generate_wirings_via_effects_generation] Known wiring total for "
                + _fmt_scenario_wirings(
                    wiring_cfg.n_I_effects, wiring_cfg.n_O_effects, wiring_cfg.n_copies, wiring_cfg.n_O_wir, wiring_cfg.effects_which
                )
                + f": {exp_w}"
            )

    gen = EffectsGenerator(effects_cfg)

    id_eff = gen.get_id_effects(save_to=id_save_to) if id_save_to else gen.get_id_effects()

    # KEY CHANGE: choose which effect pool is used
    which = wiring_cfg.effects_which
    ext_eff = (
        gen.get_extremal_effects(id_effects=id_eff, which=which, save_to=ext_save_to)
        if ext_save_to else
        gen.get_extremal_effects(id_effects=id_eff, which=which)
    )

    id_eff = np.asarray(id_eff)
    ext_eff = np.asarray(ext_eff)
    if id_eff.ndim != 2:
        id_eff = id_eff.reshape(id_eff.shape[0], -1)
    if ext_eff.ndim != 2:
        ext_eff = ext_eff.reshape(ext_eff.shape[0], -1)

    wg = WiringGenerator(wiring_cfg)

    if wirings_save_to is not None:
        old = wg.cfg.save_to
        wg.cfg.save_to = wirings_save_to
        try:
            return wg.run(id_eff, ext_eff)
        finally:
            wg.cfg.save_to = old
    else:
        return wg.run(id_eff, ext_eff)














# ---------- Safe modular expression parsing ----------

_ALLOWED_BINOPS = (ast.Add, ast.Mult, ast.Sub)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)


def _q_normalize_expr(s: str) -> str:
    s = s.strip()
    s = s.replace(" ", "")
    # allow a_1 style
    s = s.replace("a_", "a")
    return s


def _q_parse_mod_expr(expr: str, *, allowed_vars: Sequence[str], modulus: int):
    """
    Parse expr like:  a1 + a2*3  into a safe AST evaluator returning value mod modulus.
    Allowed nodes: ints, names in allowed_vars, +, -, *, parentheses, unary +/-.
    """
    expr = _q_normalize_expr(expr)
    if expr == "":
        raise ValueError("Empty expression.")

    allowed = set(allowed_vars)
    tree = ast.parse(expr, mode="eval")

    def eval_node(node: ast.AST, env: Dict[str, int]) -> int:
        if isinstance(node, ast.Expression):
            return eval_node(node.body, env) % modulus

        if isinstance(node, ast.Constant):
            if not isinstance(node.value, int):
                raise ValueError(f"Only integer constants allowed, got {node.value!r}.")
            return int(node.value) % modulus

        if isinstance(node, ast.Num):  # pragma: no cover
            return int(node.n) % modulus

        if isinstance(node, ast.Name):
            if node.id not in allowed:
                raise ValueError(f"Variable {node.id!r} not allowed. Allowed: {sorted(allowed)}")
            return int(env[node.id]) % modulus

        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARYOPS):
                raise ValueError("Only unary + / - allowed.")
            v = eval_node(node.operand, env)
            return (+v if isinstance(node.op, ast.UAdd) else (-v)) % modulus

        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BINOPS):
                raise ValueError("Only +, -, * allowed.")
            a = eval_node(node.left, env)
            b = eval_node(node.right, env)
            if isinstance(node.op, ast.Add):
                return (a + b) % modulus
            if isinstance(node.op, ast.Sub):
                return (a - b) % modulus
            if isinstance(node.op, ast.Mult):
                return (a * b) % modulus
            raise ValueError("Unsupported binary op.")  # unreachable

        raise ValueError(f"Unsupported syntax element: {type(node).__name__}")

    def f(env: Dict[str, int]) -> int:
        return eval_node(tree, env) % modulus

    return f


# ---------- Build a wiring tensor from x_i(a_1..a_K) and global output g(a_1..a_K) ----------

def build_wiring_tensor_from_logic(
    *,
    n_I: int,
    n_O: int,
    n_O_global: int,
    n_copies: int,
    x_exprs: Sequence[str],
    out_expr: str,
    dtype=np.int8,
) -> np.ndarray:
    """
    Returns wiring tensor W[o, x1,...,xK, a1,...,aK] in {0,1}.

    For each a=(a1..aK):
      - compute x_i = f_i(a) mod n_I
      - compute global outcome o = g(a) mod n_O_global
      - set W[o, x(a), a] = 1
    """
    K = int(n_copies)
    if len(x_exprs) != K:
        raise ValueError(f"x_exprs must have length n_copies={K}.")

    allowed_a = [f"a{i+1}" for i in range(K)]
    fx = [_q_parse_mod_expr(x_exprs[i], allowed_vars=allowed_a, modulus=int(n_I)) for i in range(K)]
    gout = _q_parse_mod_expr(out_expr, allowed_vars=allowed_a, modulus=int(n_O_global))

    W = np.zeros((int(n_O_global),) + (int(n_I),) * K + (int(n_O),) * K, dtype=dtype)

    for a_tuple in np.ndindex(*((int(n_O),) * K)):
        env = {f"a{i+1}": int(a_tuple[i]) for i in range(K)}
        x_tuple = tuple(int(fx[i](env)) for i in range(K))
        o = int(gout(env))
        W[(o,) + x_tuple + a_tuple] = 1

    return W


# ---------- Reshape helpers & hashing for membership ----------

def _q_as_wiring_tensor(
    wirings: Union[np.ndarray, Sequence[np.ndarray]],
    *,
    n_I: int,
    n_O: int,
    n_O_global: int,
    n_copies: int,
) -> np.ndarray:
    """
    Accepts either:
      - tensor: (N, n_Og, n_I,...,n_O,...)
      - flat:   (N, n_Og, d)  where d=(n_I*n_O)**K
    Returns tensor: (N, n_Og, n_I,...,n_O,...)
    """
    K = int(n_copies)
    n_I = int(n_I)
    n_O = int(n_O)
    n_Og = int(n_O_global)
    d = (n_I * n_O) ** K
    target_shape = (n_Og,) + (n_I,) * K + (n_O,) * K

    if isinstance(wirings, (list, tuple)):
        wirings = np.asarray(wirings)

    W = np.asarray(wirings)
    if W.ndim == 0:
        raise ValueError("wirings is empty or not an array-like of wirings.")

    # already tensor
    if W.ndim == 2 + 2 * K and W.shape[1:] == target_shape:
        return W

    # flat
    if W.ndim == 3 and W.shape[1] == n_Og and W.shape[2] == d:
        return W.reshape((W.shape[0],) + target_shape)

    raise ValueError(
        "wirings has incompatible shape.\n"
        f"Expected tensor: (N, {n_Og}, " + ", ".join([str(n_I)] * K) + ", " + ", ".join([str(n_O)] * K) + ")\n"
        f"Or flat: (N, {n_Og}, {d})\n"
        f"Got: {W.shape}"
    )


def _q_wiring_key_bytes(W_one: np.ndarray) -> bytes:
    x01 = (np.asarray(W_one, dtype=np.uint8).ravel() & 1).astype(np.uint8, copy=False)
    return np.packbits(x01, bitorder="little").tobytes()


def _q_build_lookup_dict(W_all: np.ndarray) -> Dict[bytes, List[int]]:
    mp: Dict[bytes, List[int]] = {}
    for i in range(W_all.shape[0]):
        k = _q_wiring_key_bytes(W_all[i])
        mp.setdefault(k, []).append(i)
    return mp


# ---------- Symmetry actions ----------

def _q_apply_party_permutation(T: np.ndarray, perm: Tuple[int, ...], K: int) -> np.ndarray:
    axes = [0] + [1 + p for p in perm] + [1 + K + p for p in perm]
    return np.transpose(T, axes=axes)


def _q_take_axis(T: np.ndarray, axis: int, indices: Sequence[int]) -> np.ndarray:
    return np.take(T, indices=np.asarray(indices, dtype=np.int64), axis=axis)


def _q_apply_x_shift_sum_others(
    T: np.ndarray,
    *,
    n_I: int,
    n_O: int,
    K: int,
    direction: int,
) -> np.ndarray:
    """
    x_i -> x_i + direction * sum_{j!=i} a_j (mod n_I), for each i.
    Implemented by rolling x-axes slice-by-slice over a=(a1..aK).
    """
    n_I = int(n_I)
    n_O = int(n_O)
    direction = 1 if direction >= 0 else -1

    out = np.empty_like(T)
    for a_tuple in np.ndindex(*((n_O,) * K)):
        a = np.array(a_tuple, dtype=np.int64)
        shifts = np.empty(K, dtype=np.int64)
        for i in range(K):
            shifts[i] = (np.sum(a) - a[i]) % n_I

        sub = T[(slice(None),) + (slice(None),) * K + a_tuple]  # (n_Og, n_I,...,n_I)
        for i in range(K):
            sub = np.roll(sub, shift=int(direction * shifts[i]), axis=1 + i)
        out[(slice(None),) + (slice(None),) * K + a_tuple] = sub

    return out


@dataclass(frozen=True)
class RelabelingOptions:
    party_commutation: bool = True

    relabel_x_each_party: bool = True
    relabel_x_same_for_all: bool = False

    relabel_a_each_party: bool = True
    relabel_a_same_for_all: bool = False

    relabel_global_output: bool = True

    x_shift_sum_others: bool = True
    x_shift_include_inverse: bool = True


def _q_iter_transformed_queries(
    Q: np.ndarray,
    *,
    n_I: int,
    n_O: int,
    n_O_global: int,
    K: int,
    opt: RelabelingOptions,
) -> Iterable[np.ndarray]:
    n_I = int(n_I)
    n_O = int(n_O)
    n_Og = int(n_O_global)

    party_perms = list(itertools.permutations(range(K))) if opt.party_commutation else [tuple(range(K))]
    x_label_perms = list(itertools.permutations(range(n_I))) if (opt.relabel_x_each_party or opt.relabel_x_same_for_all) else [tuple(range(n_I))]
    a_label_perms = list(itertools.permutations(range(n_O))) if (opt.relabel_a_each_party or opt.relabel_a_same_for_all) else [tuple(range(n_O))]
    g_perms = list(itertools.permutations(range(n_Og))) if opt.relabel_global_output else [tuple(range(n_Og))]

    if opt.relabel_x_each_party and not opt.relabel_x_same_for_all:
        x_perm_products = itertools.product(x_label_perms, repeat=K)
    elif opt.relabel_x_same_for_all:
        x_perm_products = ((p,) * K for p in x_label_perms)
    else:
        x_perm_products = ((tuple(range(n_I)),) * K,)

    if opt.relabel_a_each_party and not opt.relabel_a_same_for_all:
        a_perm_products = itertools.product(a_label_perms, repeat=K)
    elif opt.relabel_a_same_for_all:
        a_perm_products = ((p,) * K for p in a_label_perms)
    else:
        a_perm_products = ((tuple(range(n_O)),) * K,)

    # Always include 0 (no shift). If enabled, include all multiples t in Z_{n_I},
    # which covers repeated applications of the shift generator.
    shift_dirs = [0]
    if opt.x_shift_sum_others:
        shift_dirs = list(range(n_I))

    for perm_parties in party_perms:
        T0 = _q_apply_party_permutation(Q, perm_parties, K)

        for a_perms in a_perm_products:
            T1 = T0
            for i in range(K):
                axis_a = 1 + K + i
                T1 = _q_take_axis(T1, axis=axis_a, indices=a_perms[i])

            for x_perms in x_perm_products:
                T2 = T1
                for i in range(K):
                    axis_x = 1 + i
                    T2 = _q_take_axis(T2, axis=axis_x, indices=x_perms[i])

                for sd in shift_dirs:
                    T3 = T2 if sd == 0 else _q_apply_x_shift_sum_others(T2, n_I=n_I, n_O=n_O, K=K, direction=sd)

                    for gp in g_perms:
                        yield _q_take_axis(T3, axis=0, indices=gp)


# ---------- Main function (corrected questionnaire behavior) ----------

def find_wirings_from_questions(
    wirings: Union[np.ndarray, Sequence[np.ndarray]],
    *,
    n_I: int,
    n_O: int,
    n_O_global: int,
    n_copies: int,
) -> np.ndarray:
    """
    Always returns a single TENSOR array of matching wirings:
        (M, n_O_global, n_I,...,n_I, n_O,...,n_O)  with K=n_copies

    Questionnaire:
      - Ask whether to specify x_i(a1..aK). If no, only constrain global output g(a).
      - Ask for global output expression.
      - Ask whether to include all relabelings.
    """
    K = int(n_copies)

    # Ensure bank is tensor (and fix "ndim=1 object array" pitfall)
    W = np.asarray(wirings)
    if W.ndim == 1 and W.dtype == object and W.shape[0] > 0 and isinstance(W[0], np.ndarray):
        W = np.stack([np.asarray(w) for w in W], axis=0)

    Wbank = _q_as_wiring_tensor(W, n_I=n_I, n_O=n_O, n_O_global=n_O_global, n_copies=K)
    lookup = _q_build_lookup_dict(Wbank)

    target_shape = (int(n_O_global),) + (int(n_I),) * K + (int(n_O),) * K

    def _empty_result() -> np.ndarray:
        return np.zeros((0,) + target_shape, dtype=Wbank.dtype)

    def _yn(prompt: str, default: bool) -> bool:
        suf = "Y/n" if default else "y/N"
        ans = input(f"{prompt} [{suf}]: ").strip().lower()
        if ans == "":
            return default
        return ans in ("y", "yes", "1", "true", "t")

    print(f"[questions] n_copies={K}, n_I={n_I}, n_O={n_O}, n_O_global={n_O_global}")

    # ---- Questionnaire: whether to specify inputs x_i ----
    specify_inputs = _yn(
        "[questions] Specify the input-selection rules x_i(a1..aK)? (If 'no', only constrain the global output.)",
        True,
    )

    x_exprs: List[str] = []
    if specify_inputs:
        print()
        print("[questions] Define each x_i as an expression in a1..aK (allowed: +, -, *, integers, parentheses).")
        print("            Type 'constant' to mean x_i is a constant (treated as 0 wlog).")
        print()
        for i in range(1, K + 1):
            ans = input(f"x_{i} expression (or 'constant'): ").strip()
            x_exprs.append("0" if ans.lower() == "constant" else ans)

    # ---- Questionnaire: global output ----
    print()
    print("[questions] Define the global output as an expression in a1..aK (allowed: +, -, *, integers, parentheses).")
    print("            Type 'constant' to mean constant global output (treated as 0 wlog).")
    out_expr = input("Global output expression (or 'constant'): ").strip()
    if out_expr.lower() == "constant":
        out_expr = "0"

    # ---- Questionnaire: relabelings ----
    include_all = _yn(
        "[questions] Include ALL relabelings (party swaps, x relabel, a relabel, global relabel, and x_i -> x_i ± sum_{j!=i} a_j)?",
        True,
    )

    if include_all:
        opt = RelabelingOptions(
            party_commutation=True,
            relabel_x_each_party=True,
            relabel_x_same_for_all=False,
            relabel_a_each_party=True,
            relabel_a_same_for_all=False,
            relabel_global_output=True,
            x_shift_sum_others=True,
            x_shift_include_inverse=True,
        )
    else:
        opt = RelabelingOptions(
            party_commutation=False,
            relabel_x_each_party=False,
            relabel_x_same_for_all=False,
            relabel_a_each_party=False,
            relabel_a_same_for_all=False,
            relabel_global_output=False,
            x_shift_sum_others=False,
            x_shift_include_inverse=False,
        )

    # ---- Build candidate set ----
    found: set[int] = set()

    if specify_inputs:
        # Build query wiring tensor from logic
        Q = build_wiring_tensor_from_logic(
            n_I=int(n_I),
            n_O=int(n_O),
            n_O_global=int(n_O_global),
            n_copies=K,
            x_exprs=x_exprs,
            out_expr=out_expr,
            dtype=np.int8,
        )

        # Match exact and (optionally) all relabeled versions
        k0 = _q_wiring_key_bytes(Q)
        found.update(lookup.get(k0, []))

        if include_all:
            for T in _q_iter_transformed_queries(Q, n_I=n_I, n_O=n_O, n_O_global=n_O_global, K=K, opt=opt):
                kb = _q_wiring_key_bytes(T)
                if kb in lookup:
                    found.update(lookup[kb])

    else:
        # Only constrain global output g(a): compare reduced output map R[o, a1..aK]
        allowed_a = [f"a{i+1}" for i in range(K)]
        gout = _q_parse_mod_expr(out_expr, allowed_vars=allowed_a, modulus=int(n_O_global))

        Rq = np.zeros((int(n_O_global),) + (int(n_O),) * K, dtype=np.uint8)
        for a_tuple in np.ndindex(*((int(n_O),) * K)):
            env = {f"a{i+1}": int(a_tuple[i]) for i in range(K)}
            o = int(gout(env))
            Rq[(o,) + a_tuple] = 1

        def _rkey(R: np.ndarray) -> bytes:
            x01 = (np.asarray(R, dtype=np.uint8).ravel() & 1).astype(np.uint8, copy=False)
            return np.packbits(x01, bitorder="little").tobytes()

        # Build reduced-map lookup: key(R01) -> indices
        mp: Dict[bytes, List[int]] = {}
        x_axes = tuple(range(1, 1 + K))
        for i in range(Wbank.shape[0]):
            R = np.sum(Wbank[i], axis=x_axes, dtype=np.int64)  # (n_Og, a1..aK)
            R01 = (R > 0).astype(np.uint8, copy=False)
            mp.setdefault(_rkey(R01), []).append(i)

        if not include_all:
            found.update(mp.get(_rkey(Rq), []))
        else:
            # Expand the condition under relabelings (party swaps, a relabelings, global output relabelings)
            party_perms = list(itertools.permutations(range(K))) if opt.party_commutation else [tuple(range(K))]
            a_label_perms = list(itertools.permutations(range(int(n_O)))) if (opt.relabel_a_each_party or opt.relabel_a_same_for_all) else [tuple(range(int(n_O)))]
            g_perms = list(itertools.permutations(range(int(n_O_global)))) if opt.relabel_global_output else [tuple(range(int(n_O_global)))]

            if opt.relabel_a_each_party and not opt.relabel_a_same_for_all:
                a_perm_products = itertools.product(a_label_perms, repeat=K)
            elif opt.relabel_a_same_for_all:
                a_perm_products = ((p,) * K for p in a_label_perms)
            else:
                a_perm_products = ((tuple(range(int(n_O))),) * K,)

            keys: set[bytes] = set()

            for perm_parties in party_perms:
                axes = [0] + [1 + p for p in perm_parties]  # permute a-axes
                T0 = np.transpose(Rq, axes=axes)

                for a_perms in a_perm_products:
                    T1 = T0
                    for i in range(K):
                        T1 = np.take(T1, np.asarray(a_perms[i], dtype=np.int64), axis=1 + i)

                    for gp in g_perms:
                        T2 = np.take(T1, np.asarray(gp, dtype=np.int64), axis=0)
                        keys.add(_rkey(T2))

            for kb in keys:
                found.update(mp.get(kb, []))

    if not found:
        return _empty_result()

    # ---- If relabelings enabled: expand each found element to its full class in the bank, then merge ----
    if include_all:
        remaining = set(int(i) for i in found)
        all_idx: set[int] = set()

        while remaining:
            i0 = min(remaining)
            Q0 = Wbank[i0]

            orbit: set[int] = {i0}
            for T in _q_iter_transformed_queries(Q0, n_I=n_I, n_O=n_O, n_O_global=n_O_global, K=K, opt=opt):
                kb = _q_wiring_key_bytes(T)
                if kb in lookup:
                    orbit.update(lookup[kb])

            cls = orbit.intersection(remaining)
            all_idx.update(cls)
            remaining.difference_update(cls)

        idx = np.array(sorted(all_idx), dtype=np.int32)
        return Wbank[idx]

    # ---- No relabelings: just return matches as tensor ----
    idx = np.array(sorted(found), dtype=np.int32)
    return Wbank[idx]














def generate_wiring_classes(
    wirings: Union[np.ndarray, Sequence[np.ndarray]],
) -> List[np.ndarray]:
    W = np.asarray(wirings)

    if W.ndim == 1 and W.dtype == object and W.shape[0] > 0 and isinstance(W[0], np.ndarray):
        W = np.stack([np.asarray(w) for w in W], axis=0)

    if W.ndim < 4:
        raise ValueError(f"Expected bank with ndim>=4, got shape {W.shape}.")

    tail = tuple(int(d) for d in W.shape[1:])
    if len(tail) % 2 != 1:
        raise ValueError(
            "Expected shape (N, n_O_global, x1..xK, a1..aK) so tail length must be odd. "
            f"Got tail={tail}."
        )

    n_O_global = int(tail[0])
    rest = tail[1:]
    if len(rest) % 2 != 0:
        raise ValueError(f"Expected 2*K axes after global axis, got rest={rest}.")

    K = len(rest) // 2
    x_sizes = rest[:K]
    a_sizes = rest[K:]

    if not all(s == x_sizes[0] for s in x_sizes):
        raise ValueError(f"All x-axes must have same size. Got x_sizes={x_sizes}")
    if not all(s == a_sizes[0] for s in a_sizes):
        raise ValueError(f"All a-axes must have same size. Got a_sizes={a_sizes}")

    n_I = int(x_sizes[0])
    n_O = int(a_sizes[0])

    def key_bytes(T: np.ndarray) -> bytes:
        arr = np.asarray(T)
        if np.issubdtype(arr.dtype, np.bool_) or np.all((arr == 0) | (arr == 1)):
            bits = (arr.astype(np.uint8).ravel() & 1)
            return np.packbits(bits, bitorder="little").tobytes()
        return arr.tobytes()

    party_perms = list(itertools.permutations(range(K)))
    global_shifts = list(range(n_O_global))
    input_shift_vecs = [np.array(v, dtype=np.int64) for v in itertools.product(range(n_I), repeat=K)]
    output_shift_vecs = [np.array(v, dtype=np.int64) for v in itertools.product(range(n_O), repeat=K)]

    Ms: List[np.ndarray] = []
    for m_int in range(1 << (K * K)):
        M = np.zeros((K, K), dtype=np.int64)
        for idx in range(K * K):
            if (m_int >> idx) & 1:
                i = idx // K
                j = idx % K
                M[i, j] = 1
        Ms.append(M)

    dims_x = (n_I,) * K
    dims_a = (n_O,) * K
    nX = int(np.prod(dims_x))
    nA = int(np.prod(dims_a))

    x_tuples = np.array(np.unravel_index(np.arange(nX), dims_x)).T.astype(np.int64)
    a_tuples = np.array(np.unravel_index(np.arange(nA), dims_a)).T.astype(np.int64)

    def to_matrix(T: np.ndarray) -> np.ndarray:
        return T.reshape(n_O_global, nX, nA)

    def from_matrix(A: np.ndarray) -> np.ndarray:
        return A.reshape(n_O_global, *dims_x, *dims_a)

    def apply_party_perm(T: np.ndarray, perm: Tuple[int, ...]) -> np.ndarray:
        if perm == tuple(range(K)):
            return T
        axes = [0] + [1 + p for p in perm] + [1 + K + p for p in perm]
        return np.transpose(T, axes=axes)

    def canonical_key_for_tensor(T: np.ndarray) -> bytes:
        best: Optional[bytes] = None

        for perm in party_perms:
            Tp = apply_party_perm(T, perm)
            A0 = to_matrix(Tp)

            for u in global_shifts:
                if u != 0:
                    old_g = (np.arange(n_O_global, dtype=np.int64) - u) % n_O_global
                    A_g = A0[old_g, :, :]
                else:
                    A_g = A0

                for s_vec in input_shift_vecs:
                    old_x = (x_tuples - s_vec) % n_I
                    old_x_idx = np.ravel_multi_index(old_x.T, dims_x).astype(np.int64)
                    A_x = A_g[:, old_x_idx, :]

                    for M in Ms:
                        mx = (x_tuples @ M.T) % n_O

                        for t_vec in output_shift_vecs:
                            out = np.empty_like(A_x)
                            for x_idx in range(nX):
                                add_vec = (t_vec + mx[x_idx]) % n_O
                                old_a = (a_tuples - add_vec) % n_O
                                old_a_idx = np.ravel_multi_index(old_a.T, dims_a).astype(np.int64)
                                out[:, x_idx, :] = A_x[:, x_idx, old_a_idx]

                            T2 = from_matrix(out)
                            kb = key_bytes(T2)
                            if best is None or kb < best:
                                best = kb

        if best is None:
            raise RuntimeError("Canonicalization failed.")
        return best

    groups: Dict[bytes, List[int]] = {}
    for i in range(int(W.shape[0])):
        kb = canonical_key_for_tensor(W[i])
        groups.setdefault(kb, []).append(i)

    items = [(idxs, min(idxs)) for idxs in groups.values()]
    items.sort(key=lambda t: (-len(t[0]), t[1]))

    classes: List[np.ndarray] = []
    for idxs, _ in items:
        idxs_sorted = np.array(sorted(idxs), dtype=np.int32)
        classes.append(W[idxs_sorted])

    return classes
