#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Nonlocality_distillation.py  (single file)

What you asked for:
  - NO prange anywhere (no parallelization at all).
  - Correlator-matrix generation is njit-accelerated with njit sub-kernels.
  - Max Bell-value search is also njit-accelerated, with njit sub-kernels.
  - Full code returned as one coherent module.

Important correction (why you saw CHSH > 4):
  The raw overlap contraction can have a scale factor if your "wirings" are
  effects / masks (not conditional maps). Therefore we compute correlators
  as NORMALIZED quantities per wiring-pair:
      E = (P_eq - P_neq) / (P_eq + P_neq)
  and similarly for the CGLMP-like (S_plus,S_minus) coefficients:
      S = (sum coef * P_raw) / (sum P_raw)
  This guarantees E in [-1,1] when the wiring-pair produces nonzero mass.

Assumptions (matching your pipeline):
  - Q is grouped: Q[a1..aK, b1..bK, x1..xK, y1..yK]  (float32)
  - Wirings are grouped tensors:
        W[i, out, x1..xK, a1..aK]   for Alice
    and same object used for Bob:
        W[j, out, y1..yK, b1..bK]
    OR flat (N, n_O_wir, d) with d=(n_I*n_O)^K, base index per copy (x*n_O + a).
"""

import numpy as np
from numba import njit

try:
    # Package-style import.
    from .Distribution_distillation import (
        build_multi_copy_Q_grouped,
        distill_to_P_grouped,
    )
except ImportError:
    # Direct script/module import.
    from Distribution_distillation import (
        build_multi_copy_Q_grouped,
        distill_to_P_grouped,
    )


# ============================================================
# Utilities (Python, not njit)
# ============================================================

def _infer_K_from_Q(Q: np.ndarray) -> int:
    if Q.ndim % 4 != 0:
        raise ValueError(f"Q.ndim must be a multiple of 4. Got {Q.ndim}.")
    return Q.ndim // 4


def _ensure_grouped_wirings(wirings: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """
    Accept wirings either as:
      (N, n_O_wir, (n_I,)*K, (n_O,)*K)   [grouped tensor]
    or
      (N, n_O_wir, d) with d=(n_I*n_O)^K [flat base-indexed per copy]
    Return grouped tensor W[out, x1..xK, a1..aK].
    """
    W = np.asarray(wirings)
    Q = np.asarray(Q)

    K = _infer_K_from_Q(Q)
    n_O_internal = int(Q.shape[0])
    n_I_internal = int(Q.shape[2 * K])

    expected_ndim = 2 + 2 * K  # (N, out, x... , a...)
    if W.ndim == expected_ndim:
        return np.ascontiguousarray(W)

    if W.ndim != 3:
        raise ValueError(
            f"Unsupported wirings ndim={W.ndim}. Expected grouped tensor ndim={expected_ndim} or flat ndim=3."
        )

    N, n_O_wir, d = W.shape
    base = n_I_internal * n_O_internal
    expected_d = base ** K
    if d != expected_d:
        raise ValueError(f"Flat wirings have d={d}, expected d=(n_I*n_O)^K={expected_d}.")

    # Convert flat length d into shape (n_I,)*K + (n_O,)*K grouped
    inter_shape = (base,) * K
    interleaved_shape = tuple(sum(([n_I_internal, n_O_internal] for _ in range(K)), []))
    perm = tuple(range(0, 2 * K, 2)) + tuple(range(1, 2 * K, 2))

    Wt = np.empty((N, n_O_wir) + (n_I_internal,) * K + (n_O_internal,) * K, dtype=W.dtype)
    for i in range(N):
        for o in range(n_O_wir):
            v = W[i, o].reshape(inter_shape).reshape(interleaved_shape).transpose(perm)
            Wt[i, o] = v

    return np.ascontiguousarray(Wt)


def _q_strides_elems(Q: np.ndarray) -> np.ndarray:
    # C-order element strides for flat indexing (numba-friendly)
    shape = Q.shape
    strides = np.empty(Q.ndim, dtype=np.int64)
    s = 1
    for ax in range(Q.ndim - 1, -1, -1):
        strides[ax] = s
        s *= shape[ax]
    return strides


def _coef_binary(n_O_wir: int) -> np.ndarray:
    # coef[a,b] = +1 if a==b else -1
    coef = np.empty((n_O_wir, n_O_wir), dtype=np.int8)
    for a in range(n_O_wir):
        for b in range(n_O_wir):
            coef[a, b] = 1 if a == b else -1
    return coef


def _coef_cglmp_like(n_O_wir: int, k_max: int):
    """
    Standard weighted CGLMP coefficients.

    coef_plus[a,b] =
        sum_k w_k [1_{a=b+k} - 1_{a=b-k-1}]

    coef_minus[a,b] =
        sum_k w_k [1_{a=b-k} - 1_{a=b+k+1}]

    where

        w_k = 1 - 2k/(d-1).

    All output equalities are understood modulo d.
    """
    d = int(n_O_wir)
    kp = int(k_max)

    coef_plus = np.zeros((d, d), dtype=np.float32)
    coef_minus = np.zeros((d, d), dtype=np.float32)

    for a in range(d):
        for b in range(d):
            s1 = 0.0
            s2 = 0.0

            for k in range(kp + 1):
                weight = 1.0 - (2.0 * k) / (d - 1.0)

                if a == (b + k) % d:
                    s1 += weight
                if a == (b - k - 1) % d:
                    s1 -= weight

                if a == (b - k) % d:
                    s2 += weight
                if a == (b + k + 1) % d:
                    s2 -= weight

            coef_plus[a, b] = np.float32(s1)
            coef_minus[a, b] = np.float32(s2)

    return coef_plus, coef_minus


# ============================================================
# Numba kernels: correlator pair evaluation (normalized)
# ============================================================

@njit(inline="always")
def _flat_index_from_positions(pos_a, ia, pos_b, ib, strides, K):
    """
    Q grouped: Q[a1..aK, b1..bK, x1..xK, y1..yK]
    pos arrays come from np.nonzero on wirings:
      Alice wiring axes: [out, x1..xK, a1..aK]
      Bob   wiring axes: [out, y1..yK, b1..bK]
    """
    idx = 0

    # a_vec
    for t in range(K):
        idx += pos_a[1 + K + t][ia] * strides[t]

    # b_vec
    for t in range(K):
        idx += pos_b[1 + K + t][ib] * strides[K + t]

    # x_vec
    for t in range(K):
        idx += pos_a[1 + t][ia] * strides[2 * K + t]

    # y_vec
    for t in range(K):
        idx += pos_b[1 + t][ib] * strides[3 * K + t]

    return idx


@njit
def _pair_num_den_one(wir_a, wir_b, Qflat, strides, K, coef):
    """
    Compute (num, den) where:
      den = sum_{events} Q(...)
      num = sum_{events} coef[a_out,b_out] * Q(...)
    """
    pos_a = np.nonzero(wir_a)
    pos_b = np.nonzero(wir_b)

    num = 0.0
    den = 0.0

    for ia in range(len(pos_a[0])):
        a_out = pos_a[0][ia]
        for ib in range(len(pos_b[0])):
            b_out = pos_b[0][ib]
            qidx = _flat_index_from_positions(pos_a, ia, pos_b, ib, strides, K)
            qv = Qflat[qidx]
            den += qv
            num += float(coef[a_out, b_out]) * qv

    return np.float32(num), np.float32(den)


@njit
def _pair_num_den_two(wir_a, wir_b, Qflat, strides, K, coef1, coef2):
    """
    Compute (num1, num2, den) with same den for both.
    """
    pos_a = np.nonzero(wir_a)
    pos_b = np.nonzero(wir_b)

    num1 = 0.0
    num2 = 0.0
    den = 0.0

    for ia in range(len(pos_a[0])):
        a_out = pos_a[0][ia]
        for ib in range(len(pos_b[0])):
            b_out = pos_b[0][ib]
            qidx = _flat_index_from_positions(pos_a, ia, pos_b, ib, strides, K)
            qv = Qflat[qidx]
            den += qv

            c1 = coef1[a_out, b_out]
            c2 = coef2[a_out, b_out]
            if c1 != 0:
                num1 += float(c1) * qv
            if c2 != 0:
                num2 += float(c2) * qv

    return np.float32(num1), np.float32(num2), np.float32(den)


@njit
def _all_corr_one_matrix(W, Qflat, strides, K, coef):
    """
    NOT PARALLEL. Returns E (N,N), normalized per (i,j):
      E[i,j] = num/den   (0 if den==0)
    """
    N = W.shape[0]
    out = np.empty((N, N), dtype=np.float32)
    for i in range(N):
        wi = W[i]
        for j in range(N):
            num, den = _pair_num_den_one(wi, W[j], Qflat, strides, K, coef)
            if den == 0.0:
                out[i, j] = np.float32(0.0)
            else:
                out[i, j] = num / den
    return out


@njit
def _all_corr_two_matrices(W, Qflat, strides, K, coef1, coef2):
    """
    NOT PARALLEL. Returns (S_plus,S_minus) (N,N) normalized per (i,j).
    """
    N = W.shape[0]
    out1 = np.empty((N, N), dtype=np.float32)
    out2 = np.empty((N, N), dtype=np.float32)
    for i in range(N):
        wi = W[i]
        for j in range(N):
            n1, n2, den = _pair_num_den_two(wi, W[j], Qflat, strides, K, coef1, coef2)
            if den == 0.0:
                out1[i, j] = np.float32(0.0)
                out2[i, j] = np.float32(0.0)
            else:
                inv = 1.0 / den
                out1[i, j] = n1 * inv
                out2[i, j] = n2 * inv
    return out1, out2


def get_correlator_matrices(Q: np.ndarray, wirings: np.ndarray, *, k_max: int | None = None):
    """
    If n_O_wir == 2:
        returns E  (N,N) normalized
    If n_O_wir  > 2:
        returns (S_plus, S_minus) two (N,N) matrices normalized.

    Auto-detects grouped vs flat wirings and converts if needed.
    """
    Q = np.ascontiguousarray(np.asarray(Q, dtype=np.float32))
    K = _infer_K_from_Q(Q)

    W = _ensure_grouped_wirings(wirings, Q)
    n_O_wir = int(W.shape[1])

    Qflat = Q.ravel()
    strides = _q_strides_elems(Q)
    if strides.shape[0] != 4 * K:
        raise RuntimeError("Internal: stride length mismatch.")

    if n_O_wir == 2:
        coef = _coef_binary(n_O_wir)
        return _all_corr_one_matrix(W, Qflat, strides, K, coef)

    if k_max is None:
        k_max = (n_O_wir // 2) - 1

    coef1, coef2 = _coef_cglmp_like(n_O_wir, int(k_max))
    return _all_corr_two_matrices(W, Qflat, strides, K, coef1, coef2)


# ============================================================
# Numba kernels: maximizers (NO parallel, with sub-kernels)
# ============================================================

@njit
def _chsh_best_for_fixed_b0b1(E, b0, b1):
    """
    For fixed (b0,b1), return:
      max_p = max_a (E[a,b0] + E[a,b1])
      max_m = max_a (E[a,b0] - E[a,b1])
      best_val = max_p + max_m
      (also return max_p,max_m so caller can reuse)
    """
    N = E.shape[0]
    max_p = np.float32(-1e30)
    max_m = np.float32(-1e30)
    for a in range(N):
        vp = E[a, b0] + E[a, b1]
        vm = E[a, b0] - E[a, b1]
        if vp > max_p:
            max_p = vp
        if vm > max_m:
            max_m = vm
    return max_p + max_m, max_p, max_m


@njit
def chsh_max_value(E, tol=1e-6):
    N = E.shape[0]
    best = np.float32(-1e30)
    for b0 in range(N):
        for b1 in range(N):
            val, _, _ = _chsh_best_for_fixed_b0b1(E, b0, b1)
            if val > best + tol:
                best = val
    return best


@njit
def _count_argmax(vec, vmax, tol):
    c = 0
    for i in range(vec.shape[0]):
        if abs(vec[i] - vmax) <= tol:
            c += 1
    return c


@njit
def _fill_argmax(vec, vmax, tol, out):
    t = 0
    for i in range(vec.shape[0]):
        if abs(vec[i] - vmax) <= tol:
            out[t] = i
            t += 1
    return t


@njit
def chsh_all_maximizers(E, tol=1e-6):
    """
    Returns:
      best_val (float32),
      combos (int32 array (M,4)) rows [A0, A1, B0, B1]
    """
    N = E.shape[0]
    best = chsh_max_value(E, tol)

    tmp_p = np.empty(N, dtype=np.float32)
    tmp_m = np.empty(N, dtype=np.float32)

    # count
    total = 0
    for b0 in range(N):
        for b1 in range(N):
            # compute vectors and maxima
            max_p = np.float32(-1e30)
            max_m = np.float32(-1e30)
            for a in range(N):
                vp = E[a, b0] + E[a, b1]
                vm = E[a, b0] - E[a, b1]
                tmp_p[a] = vp
                tmp_m[a] = vm
                if vp > max_p:
                    max_p = vp
                if vm > max_m:
                    max_m = vm

            val = max_p + max_m
            if abs(val - best) <= tol:
                cp = _count_argmax(tmp_p, max_p, tol)
                cm = _count_argmax(tmp_m, max_m, tol)
                total += cp * cm

    combos = np.empty((total, 4), dtype=np.int32)

    # fill
    a0_list = np.empty(N, dtype=np.int32)
    a1_list = np.empty(N, dtype=np.int32)
    idx = 0

    for b0 in range(N):
        for b1 in range(N):
            max_p = np.float32(-1e30)
            max_m = np.float32(-1e30)
            for a in range(N):
                vp = E[a, b0] + E[a, b1]
                vm = E[a, b0] - E[a, b1]
                tmp_p[a] = vp
                tmp_m[a] = vm
                if vp > max_p:
                    max_p = vp
                if vm > max_m:
                    max_m = vm

            val = max_p + max_m
            if abs(val - best) <= tol:
                cp = _count_argmax(tmp_p, max_p, tol)
                cm = _count_argmax(tmp_m, max_m, tol)

                _fill_argmax(tmp_p, max_p, tol, a0_list)
                _fill_argmax(tmp_m, max_m, tol, a1_list)

                for i in range(cp):
                    for j in range(cm):
                        combos[idx, 0] = a0_list[i]
                        combos[idx, 1] = a1_list[j]
                        combos[idx, 2] = b0
                        combos[idx, 3] = b1
                        idx += 1

    return best, combos


@njit
def _cglmp_best_for_fixed_y1y2(S_plus, S_minus, y1, y2):
    """
    For fixed Bob wirings (y1,y2), maximize the standard CGLMP expression:

        t1 = max_x [
            S_plus[x,y1] + S_minus[x,y2]
        ]

        t2 = max_x [
            -S_plus[x,y1] + S_plus[x,y2]
        ]

        value = t1 + t2

    The first maximization selects Alice's wiring for input x=0.
    The second maximization selects Alice's wiring for input x=1.
    """
    N = S_plus.shape[0]

    max_t1 = np.float32(-1e30)
    max_t2 = np.float32(-1e30)

    for x in range(N):
        t1 = S_plus[x, y1] + S_minus[x, y2]
        t2 = -S_plus[x, y1] + S_plus[x, y2]

        if t1 > max_t1:
            max_t1 = t1
        if t2 > max_t2:
            max_t2 = t2

    return max_t1 + max_t2, max_t1, max_t2


@njit
def cglmp_max_value(S_plus, S_minus, tol=1e-6):
    N = S_plus.shape[0]
    best = np.float32(-1e30)
    for y1 in range(N):
        for y2 in range(N):
            val, _, _ = _cglmp_best_for_fixed_y1y2(S_plus, S_minus, y1, y2)
            if val > best + tol:
                best = val
    return best


@njit
def cglmp_all_maximizers(S_plus, S_minus, tol=1e-6):
    """
    Returns:
      best_val (float32),
      combos (int32 array (M,4)) rows [X1, X2, Y1, Y2]
    """
    N = S_plus.shape[0]
    best = cglmp_max_value(S_plus, S_minus, tol)

    tmp1 = np.empty(N, dtype=np.float32)
    tmp2 = np.empty(N, dtype=np.float32)

    # count
    total = 0
    for y1 in range(N):
        for y2 in range(N):
            max_t1 = np.float32(-1e30)
            max_t2 = np.float32(-1e30)
            for x in range(N):
                t1 = S_plus[x, y1] + S_minus[x, y2]
                t2 = -S_plus[x, y1] + S_plus[x, y2]
                tmp1[x] = t1
                tmp2[x] = t2
                if t1 > max_t1:
                    max_t1 = t1
                if t2 > max_t2:
                    max_t2 = t2

            val = max_t1 + max_t2
            if abs(val - best) <= tol:
                c1 = _count_argmax(tmp1, max_t1, tol)
                c2 = _count_argmax(tmp2, max_t2, tol)
                total += c1 * c2

    combos = np.empty((total, 4), dtype=np.int32)

    # fill
    x1_list = np.empty(N, dtype=np.int32)
    x2_list = np.empty(N, dtype=np.int32)
    idx = 0

    for y1 in range(N):
        for y2 in range(N):
            max_t1 = np.float32(-1e30)
            max_t2 = np.float32(-1e30)
            for x in range(N):
                t1 = S_plus[x, y1] + S_minus[x, y2]
                t2 = -S_plus[x, y1] + S_plus[x, y2]
                tmp1[x] = t1
                tmp2[x] = t2
                if t1 > max_t1:
                    max_t1 = t1
                if t2 > max_t2:
                    max_t2 = t2

            val = max_t1 + max_t2
            if abs(val - best) <= tol:
                c1 = _count_argmax(tmp1, max_t1, tol)
                c2 = _count_argmax(tmp2, max_t2, tol)

                _fill_argmax(tmp1, max_t1, tol, x1_list)
                _fill_argmax(tmp2, max_t2, tol, x2_list)

                for i in range(c1):
                    for j in range(c2):
                        combos[idx, 0] = x1_list[i]
                        combos[idx, 1] = x2_list[j]
                        combos[idx, 2] = y1
                        combos[idx, 3] = y2
                        idx += 1

    return best, combos


# ============================================================
# Dispatcher (Python)
# ============================================================

def all_best_wirings(corr, wirings, tol=1e-6):
    """
    Identify scenario from wirings.shape[1]:
      - n_O_wir == 2 => CHSH on E (corr must be E)
      - n_O_wir >  2 => CGLMP-split on (S_plus,S_minus) (corr must be tuple)
    Returns:
      best_value, combos
    """
    n_O_wir = int(wirings.shape[1])

    if n_O_wir == 2:
        E = corr
        best, combos = chsh_all_maximizers(E, tol)
        print("Max CHSH =", float(best))
        return best, combos

    S_plus, S_minus = corr
    best, combos = cglmp_all_maximizers(S_plus, S_minus, tol)
    print("Max CGLMP-split value =", float(best))
    return best, combos



def bell_value(P: np.ndarray, which: str = "auto"):
    """
    Compute Bell inequality values + standard violation bounds from a distribution P[a,b,x,y].

    Supported:
      - CHSH:   P shape (2,2,2,2)
      - CHAIN:  binary outputs (2,2) and mA=mB=N>=2
      - CGLMP:  P shape (d,d,2,2) with d>=2

    Parameters
    ----------
    P : np.ndarray
        Distribution with shape (dA, dB, mA, mB) representing P(a,b|x,y).
    which : str
        "auto", "chsh", "chain", "cglmp"

    Returns
    -------
    out : dict with keys
        - "type": "chsh" | "chain" | "cglmp"
        - "value": float
        - "bounds": dict with local/quantum/nonsignaling bounds (quantum may be None for cglmp)
        - "violates_local": bool
    """
    P = np.asarray(P, dtype=np.float64)

    # --------------------------
    # helpers (local to wrapper)
    # --------------------------

    def _check():
        if P.ndim != 4:
            raise ValueError(f"P must have 4 dims (dA,dB,mA,mB). Got {P.ndim}.")
        s = P.sum(axis=(0, 1))
        if not np.allclose(s, 1.0, atol=1e-7):
            raise ValueError(f"Not normalized: max |sum-1| = {float(np.max(np.abs(s-1.0)))}")
        if np.any(P < -1e-7):
            raise ValueError(f"Negative probabilities: min(P)={float(P.min())}")

    def _E_binary():
        dA, dB, mA, mB = P.shape
        if dA != 2 or dB != 2:
            raise ValueError("Binary correlators require dA=dB=2.")
        E = np.empty((mA, mB), dtype=np.float64)
        for x in range(mA):
            for y in range(mB):
                s = 0.0
                for a in range(2):
                    for b in range(2):
                        s += (1.0 if ((a + b) & 1) == 0 else -1.0) * P[a, b, x, y]
                E[x, y] = s
        return E

    def _prob_AeqB_plus(x, y, k):
        d = P.shape[0]
        s = 0.0
        for b in range(d):
            a = (b + k) % d
            s += P[a, b, x, y]
        return s

    def _prob_BeqA_plus(x, y, k):
        d = P.shape[0]
        s = 0.0
        for a in range(d):
            b = (a + k) % d
            s += P[a, b, x, y]
        return s

    # --------------------------
    # decide type
    # --------------------------

    _check()
    dA, dB, mA, mB = P.shape

    if which == "auto":
        if (dA, dB, mA, mB) == (2, 2, 2, 2):
            which_use = "chsh"
        elif dA == 2 and dB == 2 and mA == mB and mA >= 2:
            which_use = "chain"
        elif mA == 2 and mB == 2 and dA == dB and dA >= 2:
            which_use = "cglmp"
        else:
            raise ValueError(
                f"Cannot auto-detect inequality from shape {P.shape}. "
                "Use which='chsh'|'chain'|'cglmp' explicitly."
            )
    else:
        which_use = which.lower()

    # --------------------------
    # CHSH
    # --------------------------

    if which_use == "chsh":
        if P.shape != (2, 2, 2, 2):
            raise ValueError(f"CHSH expects shape (2,2,2,2). Got {P.shape}.")
        E = _E_binary()
        S = float(E[0, 0] + E[0, 1] + E[1, 0] - E[1, 1])
        bounds = {
            "local_bound": 2.0,
            "quantum_bound": float(2.0 * np.sqrt(2.0)),
            "nonsignaling_bound": 4.0,
        }
        return {
            "type": "chsh",
            "value": S,
            "bounds": bounds,
            "violates_local": (S > bounds["local_bound"] + 1e-12),
        }

    # --------------------------
    # CHAINED (binary, N inputs)
    # --------------------------

    if which_use == "chain":
        if dA != 2 or dB != 2:
            raise ValueError("Chained here requires binary outputs: (dA,dB)=(2,2).")
        if mA != mB or mA < 2:
            raise ValueError("Chained here requires mA=mB=N with N>=2.")
        N = mA
        E = _E_binary()

        I = float(E[0, 0] - E[0, N - 1])
        for i in range(1, N):
            I += float(E[i, i - 1] + E[i, i])

        bounds = {
            "local_bound": float(2 * N - 2),
            "quantum_bound": float(2 * N * np.cos(np.pi / (2.0 * N))),
            "nonsignaling_bound": float(2 * N),
        }
        return {
            "type": "chain",
            "value": I,
            "bounds": bounds,
            "violates_local": (I > bounds["local_bound"] + 1e-12),
        }

    # --------------------------
    # CGLMP (2 inputs, d outputs)
    # --------------------------

    if which_use == "cglmp":
        if mA != 2 or mB != 2:
            raise ValueError("CGLMP requires 2 inputs each side: mA=mB=2.")
        if dA != dB or dA < 2:
            raise ValueError("CGLMP requires equal outputs dA=dB=d>=2.")
        d = dA

        k_max = (d // 2) - 1
        I = 0.0
        for k in range(k_max + 1):
            w = 1.0 - (2.0 * k) / (d - 1.0)

            t_pos = 0.0
            t_pos += _prob_AeqB_plus(0, 0, +k)
            t_pos += _prob_BeqA_plus(1, 0, +(k + 1))
            t_pos += _prob_AeqB_plus(1, 1, +k)
            t_pos += _prob_BeqA_plus(0, 1, +k)

            t_neg = 0.0
            t_neg += _prob_AeqB_plus(0, 0, -(k + 1))
            t_neg += _prob_BeqA_plus(1, 0, -k)
            t_neg += _prob_AeqB_plus(1, 1, -(k + 1))
            t_neg += _prob_BeqA_plus(0, 1, -(k + 1))

            I += w * (t_pos - t_neg)

        bounds = {
            "local_bound": 2.0,
            "quantum_bound": None,
            "nonsignaling_bound": 4.0,
        }
        return {
            "type": "cglmp",
            "value": float(I),
            "bounds": bounds,
            "violates_local": (I > bounds["local_bound"] + 1e-12),
        }

    raise ValueError(f"Unknown which='{which}'. Use 'auto','chsh','chain','cglmp'.")

# ============================================================
# Iterated binary distillation with one or more wiring sets
# ============================================================

def _validate_binary_distribution(P: np.ndarray, *, name: str) -> np.ndarray:
    """Validate and return a contiguous binary-input/binary-output distribution."""
    P = np.asarray(P, dtype=np.float64)

    if P.shape != (2, 2, 2, 2):
        raise ValueError(
            f"{name} must have shape (2,2,2,2) ordered as P[a,b,x,y]. "
            f"Got {P.shape}."
        )
    if not np.all(np.isfinite(P)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    if np.any(P < -1e-7):
        raise ValueError(f"{name} contains negative probabilities: min={float(P.min())}.")

    totals = P.sum(axis=(0, 1))
    if not np.allclose(totals, 1.0, atol=1e-7, rtol=0.0):
        max_error = float(np.max(np.abs(totals - 1.0)))
        raise ValueError(
            f"{name} is not normalized for every (x,y): "
            f"max |sum_(a,b) P(a,b|x,y)-1|={max_error}."
        )

    return np.ascontiguousarray(P.astype(np.float32))


def _resolve_binary_wiring_sets(
    wiring_sets,
    *,
    n_copies: int,
    wirings_library: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Resolve candidate protocols into grouped bundles with ordering [A0,A1,B0,B1].

    Accepted forms
    --------------
    1. Indices into a shared wiring library:
         wiring_sets = [A0,A1,B0,B1]
       or
         wiring_sets = [[A0,A1,B0,B1], ...]
       together with wirings_library.

    2. Direct wiring tensors:
         wiring_sets.shape = (4,2,(2,)*K,(2,)*K)
       or
         wiring_sets.shape = (M,4,2,(2,)*K,(2,)*K).

    Returns
    -------
    bundles : ndarray
        Shape (M,4,2,(2,)*K,(2,)*K).
    index_sets : ndarray or None
        Shape (M,4) when a library was used.
    """
    K = int(n_copies)
    expected_wiring_shape = (2,) + (2,) * K + (2,) * K
    expected_bundle_shape = (4,) + expected_wiring_shape

    if wirings_library is not None:
        library = np.asarray(wirings_library)
        expected_library_ndim = 2 + 2 * K
        expected_library_tail = expected_wiring_shape

        if library.ndim != expected_library_ndim:
            raise ValueError(
                "wirings_library must be a grouped wiring tensor with shape "
                f"(N,2,(2,)*{K},(2,)*{K}). Got {library.shape}."
            )
        if library.shape[1:] != expected_library_tail:
            raise ValueError(
                "wirings_library has a shape incompatible with binary inputs, "
                f"binary outputs, and n_copies={K}. Got {library.shape}; expected "
                f"(N,) + {expected_library_tail}."
            )

        index_sets = np.asarray(wiring_sets)
        if index_sets.ndim == 1:
            if index_sets.shape != (4,):
                raise ValueError(
                    "A single wiring-index set must contain exactly four entries "
                    "ordered as [A0,A1,B0,B1]."
                )
            index_sets = index_sets.reshape(1, 4)
        elif index_sets.ndim != 2 or index_sets.shape[1] != 4:
            raise ValueError(
                "Multiple wiring-index sets must have shape (M,4), with rows "
                "ordered as [A0,A1,B0,B1]."
            )

        if not np.issubdtype(index_sets.dtype, np.integer):
            if not np.all(np.equal(index_sets, np.floor(index_sets))):
                raise TypeError("Wiring-library indices must be integers.")
            index_sets = index_sets.astype(np.int64)
        else:
            index_sets = index_sets.astype(np.int64, copy=False)

        if np.any(index_sets < 0) or np.any(index_sets >= library.shape[0]):
            raise IndexError(
                f"Wiring index outside the valid range [0,{library.shape[0] - 1}]."
            )

        bundles = np.stack(
            [library[row] for row in index_sets],
            axis=0,
        )
        return np.ascontiguousarray(bundles), np.ascontiguousarray(index_sets)

    bundles = np.asarray(wiring_sets)

    if bundles.ndim == 2 + 2 * K:
        if bundles.shape != expected_bundle_shape:
            raise ValueError(
                "A single direct wiring set must have shape "
                f"{expected_bundle_shape}. Got {bundles.shape}."
            )
        bundles = bundles[np.newaxis, ...]
    elif bundles.ndim == 3 + 2 * K:
        if bundles.shape[1:] != expected_bundle_shape:
            raise ValueError(
                "Multiple direct wiring sets must have shape "
                f"(M,) + {expected_bundle_shape}. Got {bundles.shape}."
            )
    else:
        raise ValueError(
            "Direct wiring sets must be either one bundle with shape "
            f"{expected_bundle_shape}, or several bundles with shape "
            f"(M,) + {expected_bundle_shape}. Got {bundles.shape}."
        )

    return np.ascontiguousarray(bundles), None


def iterate_best_binary_distillation(
    distribution: np.ndarray,
    wiring_sets,
    *,
    n_copies: int,
    wirings_library: np.ndarray | None = None,
    wiring_set_names=None,
    iteration_mode: str = "all_distilled",
    updated_copy_index: int = 0,
    max_iterations: int = 100,
    improvement_tol: float = 1e-7,
    normalize: bool = True,
    keep_distribution_history: bool = True,
    verbose: bool = True,
):
    """
    Iteratively distill a binary-input/binary-output distribution.

    At each round every candidate wiring set is applied to the same grouped
    N-copy resource. The candidate producing the largest standard CHSH value
    is selected. The round is accepted only when this value is strictly larger
    than the current CHSH value by more than improvement_tol.

    A wiring set always contains four wirings ordered as
        [Alice x=0, Alice x=1, Bob y=0, Bob y=1].

    Parameters
    ----------
    distribution : ndarray, shape (2,2,2,2)
        Initial P[a,b,x,y]. This array is also retained as the fixed original
        distribution in iteration_mode="one_distilled".
    wiring_sets : array-like
        Either one/many rows of four indices into wirings_library, or one/many
        direct bundles of four grouped wiring tensors.
    n_copies : int
        Number N of boxes consumed by every application of a wiring set.
    wirings_library : ndarray, optional
        Grouped binary wiring library. Required when wiring_sets contains indices.
    wiring_set_names : sequence of str, optional
        Human-readable names for the candidate sets. Defaults to set_0, set_1, ...
    iteration_mode : {"all_distilled", "one_distilled"}
        "all_distilled": use current_distribution ** tensor N.
        "one_distilled": use one current distribution and N-1 fixed copies of
        the original distribution.
    updated_copy_index : int
        Position of the evolving distribution in "one_distilled" mode.
    max_iterations : int
        Maximum number of accepted/attempted distillation rounds.
    improvement_tol : float
        A candidate is accepted only if best_value > current_value + improvement_tol.
        The default 1e-7 suppresses false increases caused only by float32 rounding.
        Set it to 0.0 for a strict numerical comparison.
    normalize : bool
        Forwarded to distill_to_P_grouped.
    keep_distribution_history : bool
        Store every accepted distribution, including the initial one.
    verbose : bool
        Print candidate values and the selected set at every round.

    Returns
    -------
    result : dict
        Important entries are:
          - final_value
          - final_distribution
          - value_history
          - candidate_value_history
          - chosen_set_indices
          - chosen_set_names
          - stop_reason

    Notes
    -----
    The selection is greedy: it chooses the largest immediate CHSH value at
    each round. It does not optimize over all possible future sequences of
    wiring-set choices.
    """
    if not isinstance(n_copies, (int, np.integer)) or int(n_copies) < 1:
        raise ValueError("n_copies must be an integer >= 1.")
    K = int(n_copies)

    if not isinstance(max_iterations, (int, np.integer)) or int(max_iterations) < 1:
        raise ValueError("max_iterations must be an integer >= 1.")
    max_iterations = int(max_iterations)

    improvement_tol = float(improvement_tol)
    if improvement_tol < 0.0:
        raise ValueError("improvement_tol must be >= 0.")

    mode = str(iteration_mode).lower()
    allowed_modes = {"all_distilled", "one_distilled"}
    if mode not in allowed_modes:
        raise ValueError(
            "iteration_mode must be 'all_distilled' or 'one_distilled'."
        )

    if not isinstance(updated_copy_index, (int, np.integer)):
        raise TypeError("updated_copy_index must be an integer.")
    updated_copy_index = int(updated_copy_index)
    if updated_copy_index < 0 or updated_copy_index >= K:
        raise ValueError(
            f"updated_copy_index must lie in [0,{K - 1}] for n_copies={K}."
        )

    original_distribution = _validate_binary_distribution(
        distribution,
        name="distribution",
    )

    bundles, index_sets = _resolve_binary_wiring_sets(
        wiring_sets,
        n_copies=K,
        wirings_library=wirings_library,
    )
    n_sets = int(bundles.shape[0])
    if n_sets < 1:
        raise ValueError("At least one candidate wiring set is required.")

    if wiring_set_names is None:
        names = [f"set_{i}" for i in range(n_sets)]
    else:
        names = [str(name) for name in wiring_set_names]
        if len(names) != n_sets:
            raise ValueError(
                f"wiring_set_names has length {len(names)}, but there are {n_sets} sets."
            )

    current_distribution = original_distribution.copy()
    current_value = float(bell_value(current_distribution, which="chsh")["value"])
    initial_value = current_value

    value_history = [current_value]
    distribution_history = [current_distribution.copy()]
    candidate_value_history = []
    best_set_per_attempt = []
    best_name_per_attempt = []
    chosen_set_indices = []
    chosen_set_names = []

    stop_reason = "max_iterations"

    if verbose:
        print("=" * 78)
        print("Iterated binary distillation")
        print("=" * 78)
        print(f"n_copies       : {K}")
        print(f"iteration_mode : {mode}")
        if mode == "one_distilled":
            print(f"updated copy   : {updated_copy_index}")
        print(f"candidate sets : {n_sets}")
        print(f"initial CHSH   : {current_value:.12g}")

    for round_index in range(max_iterations):
        if mode == "all_distilled":
            Q = build_multi_copy_Q_grouped(
                K,
                current_distribution,
                identical=True,
            )
        else:
            copies = [original_distribution] * K
            copies[updated_copy_index] = current_distribution
            Q = build_multi_copy_Q_grouped(
                K,
                copies,
                identical=False,
            )

        round_distributions = []
        round_values = np.empty(n_sets, dtype=np.float64)

        for set_index in range(n_sets):
            try:
                candidate_distribution = distill_to_P_grouped(
                    Q,
                    bundles[set_index],
                    normalize=normalize,
                )
                candidate_distribution = _validate_binary_distribution(
                    candidate_distribution,
                    name=f"candidate distribution from {names[set_index]}",
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Candidate wiring set {set_index} ({names[set_index]!r}) "
                    f"failed at round {round_index + 1}."
                ) from exc

            candidate_value = float(
                bell_value(candidate_distribution, which="chsh")["value"]
            )
            round_distributions.append(candidate_distribution)
            round_values[set_index] = candidate_value

        best_set_index = int(np.argmax(round_values))
        best_name = names[best_set_index]
        best_value = float(round_values[best_set_index])
        best_distribution = round_distributions[best_set_index]

        candidate_value_history.append(round_values.copy())
        best_set_per_attempt.append(best_set_index)
        best_name_per_attempt.append(best_name)

        if verbose:
            print(f"\nRound {round_index + 1}")
            for set_index, candidate_value in enumerate(round_values):
                print(
                    f"  {set_index:>3}  {names[set_index]:<24} "
                    f"CHSH = {float(candidate_value):.12g}"
                )
            print(
                f"  best candidate: {best_name} "
                f"(set {best_set_index}), CHSH = {best_value:.12g}"
            )

        if best_value > current_value + improvement_tol:
            current_distribution = best_distribution.copy()
            current_value = best_value
            value_history.append(current_value)
            distribution_history.append(current_distribution.copy())
            chosen_set_indices.append(best_set_index)
            chosen_set_names.append(best_name)

            if verbose:
                print(f"  accepted increase -> {current_value:.12g}")
        else:
            stop_reason = "no_improvement"
            if verbose:
                print(
                    "  stopped: no candidate exceeds the current CHSH value "
                    f"{current_value:.12g} by more than {improvement_tol:.12g}."
                )
            break

    candidate_values_array = (
        np.vstack(candidate_value_history)
        if candidate_value_history
        else np.empty((0, n_sets), dtype=np.float64)
    )

    result = {
        "initial_value": initial_value,
        "final_value": current_value,
        "final_distribution": current_distribution.copy(),
        "successful_iterations": len(chosen_set_indices),
        "attempted_rounds": len(candidate_value_history),
        "converged": stop_reason == "no_improvement",
        "stop_reason": stop_reason,
        "iteration_mode": mode,
        "n_copies": K,
        "updated_copy_index": updated_copy_index if mode == "one_distilled" else None,
        "improvement_tol": improvement_tol,
        "value_history": np.asarray(value_history, dtype=np.float64),
        "candidate_value_history": candidate_values_array,
        "candidate_set_names": tuple(names),
        "best_set_indices_per_attempt": np.asarray(best_set_per_attempt, dtype=np.int64),
        "best_set_names_per_attempt": tuple(best_name_per_attempt),
        "chosen_set_indices": np.asarray(chosen_set_indices, dtype=np.int64),
        "chosen_set_names": tuple(chosen_set_names),
        "wiring_index_sets": None if index_sets is None else index_sets.copy(),
    }

    if keep_distribution_history:
        result["distribution_history"] = np.stack(distribution_history, axis=0)
    else:
        result["distribution_history"] = None

    if verbose:
        print("\n" + "=" * 78)
        print(f"final CHSH          : {current_value:.12g}")
        print(f"successful rounds   : {len(chosen_set_indices)}")
        print(f"stop reason         : {stop_reason}")
        print("=" * 78)

    return result

