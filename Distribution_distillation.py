#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 21 16:11:22 2026

@author: aidanmcgregor
"""

# distillation_grouped.py
# Keep Q and W in the native grouped-index form:
#   Q[a1..aK, b1..bK, x1..xK, y1..yK]
#   W_A[a, x1..xK, a1..aK],   W_B[b, y1..yK, b1..bK]

import numpy as np
from typing import Sequence, Tuple, Union


def build_multi_copy_Q_grouped(
    n_copies: int,
    base: Union[np.ndarray, Sequence[np.ndarray]],
    *,
    identical: bool = True,
) -> np.ndarray:
    """
    Build Q[a1..aK, b1..bK, x1..xK, y1..yK] from single-copy distributions D[a,b,x,y].

    Inputs
    ------
    n_copies : K
    base :
      - if identical=True: a single array D[a,b,x,y]
      - if identical=False: a list/tuple of length K, each D_i[a,b,x,y]
    identical : whether all copies use the same D

    Returns
    -------
    Q grouped with axis order:
      (a1..aK, b1..bK, x1..xK, y1..yK)
    """
    K = int(n_copies)
    if K < 1:
        raise ValueError("n_copies must be >= 1.")

    if identical:
        D0 = np.asarray(base)
        Ds = [D0] * K
    else:
        Ds = [np.asarray(d) for d in base]
        if len(Ds) != K:
            raise ValueError(f"identical=False requires {K} distributions, got {len(Ds)}.")

    if Ds[0].ndim != 4:
        raise ValueError(f"Each D must be 4D D[a,b,x,y]. Got ndim={Ds[0].ndim}.")
    if any(d.shape != Ds[0].shape for d in Ds):
        raise ValueError("All D_i must have the same shape.")

    # Interleaved tensor product: (a1,b1,x1,y1,a2,b2,x2,y2,...)
    Q = Ds[0]
    for i in range(1, K):
        Q = np.tensordot(Q, Ds[i], axes=0)

    # Permute to grouped axis order: (a_vec, b_vec, x_vec, y_vec)
    perm = (
        tuple(range(0, 4 * K, 4)) +  # a_i
        tuple(range(1, 4 * K, 4)) +  # b_i
        tuple(range(2, 4 * K, 4)) +  # x_i
        tuple(range(3, 4 * K, 4))    # y_i
    )
    return np.transpose(Q, perm)


def pack_wirings_vector(
    wirings_library: np.ndarray,
    *,
    alice_indices: Sequence[int],
    bob_indices: Sequence[int],
) -> np.ndarray:
    """
    Convenience: build a wirings_vector from your library.

    Returns a tensor of shape:
      (4, n_O_wir, (n_I,)*K, (n_O,)*K)
    ordered as:
      [A_x0, A_x1, B_y0, B_y1]   (assumes 2 global inputs for each party)

    For general n_I_global != 2, use your own container and call distill_to_P_grouped().
    """
    if len(alice_indices) != 2 or len(bob_indices) != 2:
        raise ValueError("This helper assumes CHSH-style 2 inputs: alice_indices and bob_indices must be length 2.")
    lib = np.asarray(wirings_library)
    W = np.empty((4,) + lib.shape[1:], dtype=lib.dtype)
    W[0] = lib[int(alice_indices[0])]
    W[1] = lib[int(alice_indices[1])]
    W[2] = lib[int(bob_indices[0])]
    W[3] = lib[int(bob_indices[1])]
    return W


def _infer_K_from_Q(Q: np.ndarray) -> int:
    if Q.ndim % 4 != 0:
        raise ValueError(f"Q must have ndim multiple of 4. Got Q.ndim={Q.ndim}.")
    return Q.ndim // 4


def _check_Q_and_wiring_shapes(Q: np.ndarray, W: np.ndarray, *, party: str) -> Tuple[int, int, int, int]:
    """
    Validate that W has shape (n_O_wir, (n_I,)*K, (n_O,)*K) matching Q.
    Returns (K, n_O_internal, n_I_internal, n_O_wir).
    """
    K = _infer_K_from_Q(Q)

    a_shape = Q.shape[0:K]
    b_shape = Q.shape[K:2*K]
    x_shape = Q.shape[2*K:3*K]
    y_shape = Q.shape[3*K:4*K]

    if a_shape != b_shape:
        raise ValueError(f"Q internal output shapes mismatch: a_shape={a_shape}, b_shape={b_shape}")
    if x_shape != y_shape:
        raise ValueError(f"Q internal input shapes mismatch: x_shape={x_shape}, y_shape={y_shape}")
    if len(set(a_shape)) != 1 or len(set(x_shape)) != 1:
        raise ValueError("Q must use the same n_O on all copies and same n_I on all copies.")

    n_O_internal = int(a_shape[0])
    n_I_internal = int(x_shape[0])

    W = np.asarray(W)
    if W.ndim != 1 + 2 * K:
        raise ValueError(
            f"{party} wiring must have ndim = 1+2K. Got W.ndim={W.ndim}, K={K}."
        )

    n_O_wir = int(W.shape[0])

    expected = (n_O_wir,) + (n_I_internal,) * K + (n_O_internal,) * K
    if W.shape != expected:
        raise ValueError(
            f"{party} wiring shape mismatch.\n"
            f"  got:      {W.shape}\n"
            f"  expected: {expected}\n"
            f"Expected ordering: W[out, x1..xK, a1..aK] (or W[out, y1..yK, b1..bK].)"
        )

    return K, n_O_internal, n_I_internal, n_O_wir


def distill_to_P_grouped(
    Q: np.ndarray,
    wirings_vector: Union[np.ndarray, Sequence[np.ndarray]],
    *,
    normalize: bool = True,
) -> np.ndarray:
    """
    Distill a grouped multi-copy distribution
        Q[a1..aK, b1..bK, x1..xK, y1..yK]
    into a single-copy box
        P[a,b,x,y]
    using **exactly four** wirings (CHSH-style global inputs x,y ∈ {0,1}).

    You must pass 4 wirings in the bundle order:
      wirings_vector[0] = Alice wiring for global x=0
      wirings_vector[1] = Alice wiring for global x=1
      wirings_vector[2] = Bob   wiring for global y=0
      wirings_vector[3] = Bob   wiring for global y=1

    Each wiring must have your native index order:
      W[out, x1..xK, a1..aK]   (Alice)
      W[out, y1..yK, b1..bK]   (Bob)

    Accepted input forms:
      - a numpy array of shape (4, n_O_wir, (n_I,)*K, (n_O,)*K)
      - a list/tuple of 4 wiring arrays, each shape (n_O_wir, (n_I,)*K, (n_O,)*K)

    Returns:
      P with shape (n_O_wir, n_O_wir, 2, 2), ordered as P[a,b,x,y].
    """
    Q = np.asarray(Q)
    K = _infer_K_from_Q(Q)

    # Normalize input to a single ndarray Wv with leading axis size 4.
    if isinstance(wirings_vector, (list, tuple)):
        if len(wirings_vector) != 4:
            raise ValueError(f"wirings_vector must contain exactly 4 wirings, got {len(wirings_vector)}.")
        Wv = np.stack([np.asarray(w) for w in wirings_vector], axis=0)
    else:
        Wv = np.asarray(wirings_vector)

    expected_ndim = 2 + 2 * K  # (4, n_O_wir) + K x-axes + K output-axes
    if Wv.ndim != expected_ndim or Wv.shape[0] != 4:
        raise ValueError(
            "wirings_vector must have shape (4, n_O_wir, (n_I,)*K, (n_O,)*K).\n"
            f"  got shape: {Wv.shape} (ndim={Wv.ndim})\n"
            f"  expected:  (4, n_O_wir, (n_I,)*{K}, (n_O,)*{K})  => ndim={expected_ndim}."
        )

    # Fixed CHSH-style global inputs
    WA_list = [Wv[0], Wv[1]]
    WB_list = [Wv[2], Wv[3]]
    n_I_global_A = 2
    n_I_global_B = 2

    # Validate shapes
    K_A, n_O_int, n_I_int, n_O_wir = _check_Q_and_wiring_shapes(Q, WA_list[0], party="Alice")
    K_B, _, _, _ = _check_Q_and_wiring_shapes(Q, WB_list[0], party="Bob")
    if K_A != K or K_B != K:
        raise ValueError("Internal error: inferred K mismatch.")

    # Precompute axis lists for tensordot (keeps grouped form; no flattening)
    WA_x_axes = list(range(1, 1 + K))          # x1..xK in WA
    WA_a_axes = list(range(1 + K, 1 + 2 * K))  # a1..aK in WA
    Q_x_axes  = list(range(2 * K, 3 * K))      # x1..xK in Q
    Q_a_axes  = list(range(0, K))              # a1..aK in Q

    # After contracting WA with Q:
    # inter has axes: (a_out, b1..bK, y1..yK)
    inter_b_axes = list(range(1, 1 + K))       # b1..bK in inter
    inter_y_axes = list(range(1 + K, 1 + 2*K)) # y1..yK in inter

    WB_y_axes = list(range(1, 1 + K))          # y1..yK in WB
    WB_b_axes = list(range(1 + K, 1 + 2 * K))  # b1..bK in WB

    P = np.zeros((n_O_wir, n_O_wir, n_I_global_A, n_I_global_B), dtype=np.result_type(Q.dtype, np.float64))

    for x in range(n_I_global_A):
        WA = np.asarray(WA_list[x])

        # inter[a_out, b_vec, y_vec] = sum_{x_vec,a_vec} WA[a_out,x_vec,a_vec] * Q[a_vec,b_vec,x_vec,y_vec]
        inter = np.tensordot(
            WA,
            Q,
            axes=(WA_x_axes + WA_a_axes, Q_x_axes + Q_a_axes),
        )

        for y in range(n_I_global_B):
            WB = np.asarray(WB_list[y])

            # temp[b_out, a_out] = sum_{y_vec,b_vec} WB[b_out,y_vec,b_vec] * inter[a_out,b_vec,y_vec]
            temp = np.tensordot(
                WB,
                inter,
                axes=(WB_y_axes + WB_b_axes, inter_y_axes + inter_b_axes),
            )

            # want P[a_out,b_out,x,y]
            P[:, :, x, y] = temp.T

    if normalize:
        Z = P.sum(axis=(0, 1), keepdims=True)
        if np.any(Z == 0):
            raise ValueError("Normalization failed: some (x,y) slice sums to 0.")
        P = P / Z

    return P
