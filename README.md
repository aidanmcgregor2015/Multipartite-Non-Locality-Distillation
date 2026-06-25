# Generating, searching, and plotting nonlocality-distillation protocols

This repository separates the workflow into six files:

| File | Purpose |
|---|---|
| `effects_generation.py` | Generates identity effects and extremal binary effects. |
| `wirings_generation.py` | Combines compatible effects into complete individual wirings. |
| `distribution_generation.py` | Generates normalized single-copy distributions \(P(a,b|x,y)\). |
| `Distribution_distillation.py` | Builds multi-copy product distributions and applies a chosen wiring strategy. |
| `Nonlocality_distillation.py` | Evaluates Bell inequalities, searches over wiring libraries, and iterates candidate protocols. |
| `Nonlocality_distillation_plots.py` | Scans two-parameter families and plots distillability and communication-complexity regions. |

The test file checks that the generated libraries contain copy-selection wirings and that the optimized Bell value is never below the original value.

## Before running the code

Install the required packages:

```bash
pip install numpy numba matplotlib scipy Mosek
```

Effect generation requires a working MOSEK licence. The later distribution, distillation, search, and plotting stages do not themselves require MOSEK if the effects and wirings have already been generated and saved.

For normal imports, use the canonical filenames:

```text
effects_generation.py
wirings_generation.py
distribution_generation.py
Distribution_distillation.py
Nonlocality_distillation.py
Nonlocality_distillation_plots.py
```

Files with names such as `Nonlocality_distillation(8).py` cannot be imported with a standard Python `import`. Either rename them or load the distillation module through the plotting helper described below.

---

# 1. Choose the scenario

The basic parameters are:

- `n_I`: number of inputs of each original box;
- `n_O`: number of outputs of each original box;
- `n_copies`: number of boxes consumed by one application of the wiring;
- `n_O_wir`: number of outputs of the final effective box.

For three-copy binary CHSH distillation:

```python
n_I = 2
n_O = 2
n_copies = 3
n_O_wir = 2
```

For this example, a single-copy distribution has shape

```text
P.shape = (2, 2, 2, 2)
```

and one generated wiring has shape

```text
W.shape = (2, 2, 2, 2, 2, 2, 2)
```

with axes

```text
W[final_output, x1, x2, x3, a1, a2, a3].
```

The complete wiring library has one additional leading axis:

```text
wirings[wiring_index, final_output, x1, x2, x3, a1, a2, a3].
```

A library element is only one local wiring. A complete CHSH protocol requires four elements:

```text
[A0, A1, B0, B1].
```

---

# 2. Generate identity effects

Import the generator:

```python
from effects_generation import EffectsConfig, EffectsGenerator
```

Configure the effect space:

```python
effects_cfg = EffectsConfig(
    n_I=n_I,
    n_O=n_O,
    n_copies=n_copies,
    verbose=True,
)

effects_generator = EffectsGenerator(effects_cfg)
```

Generate the identity effects:

```python
id_effects = effects_generator.get_id_effects(
    save_to="generated/id_effects_2_2_3.pkl",
)
```

The output is a binary array

```text
id_effects.shape = (N_identities, d),
```

where

```python
d = (n_I * n_O) ** n_copies
```

and the flattened event ordering is

```text
(x1,a1,x2,a2,...,xK,aK).
```

Conceptually, an identity effect is a binary mask that acts as the unit effect on all local deterministic product states used by the generator. These identities determine which collections of output effects can form a normalized wiring.

The current generator caches the identities inside the `EffectsGenerator` object. Calling `get_id_effects()` again on the same object normally returns the cached result. Use a new generator object, or the current file's `force_recompute=True` option, when a fresh enumeration is required.

Saving the identities is strongly recommended because the enumeration can be expensive.

---

# 3. Generate extremal effects

Generate the extremal effects from the identity effects:

```python
ext_effects = effects_generator.get_extremal_effects(
    id_effects=id_effects,
    which="wiring",
    save_to="generated/ext_effects_2_2_3.pkl",
)
```

The main choices are:

- `which="all"`: one representative for every effect signature;
- `which="wiring"`: only signatures admitting a wiring representation;
- `which="nonwiring"`: signatures that do not admit a wiring representation.

For building physical wiring libraries, the usual choice is:

```python
which="wiring"
```

The returned array again has shape

```text
ext_effects.shape = (N_effects, d).
```

Each row is a binary effect in the same flattened ordering as the identities.

The generator first enumerates binary subeffects of the identities. Effects with the same action on the tested local product states are grouped into the same signature class, and one representative is retained. This avoids keeping many different binary masks that represent the same operational effect.

In the current file, `id_effects` can be omitted, in which case the generator uses cached identities or generates them. Supplying the array explicitly is clearer and prevents accidental recomputation.

---

# 4. Generate the wiring library

Import the wiring generator:

```python
from wirings_generation import WiringConfig, WiringGenerator
```

Configure it:

```python
wiring_cfg = WiringConfig(
    n_I_effects=n_I,
    n_O_effects=n_O,
    n_copies=n_copies,
    n_O_wir=n_O_wir,
    effects_which="wiring",
    save_to="generated/wirings_2_2_3.pkl",
)

wiring_generator = WiringGenerator(wiring_cfg)
```

Generate the library:

```python
wirings = wiring_generator.run(
    id_effects,
    ext_effects,
)
```

The generator searches for compatible output effects belonging to a common identity:

- the selected output effects must be disjoint;
- their union must lie inside an identity;
- the final output effect is the remainder of that identity;
- duplicate representations are removed through the first-containing-identity convention.

For binary-output wirings, selecting one effect fixes the second output as

```text
identity - selected effect.
```

The returned tensor has shape

```text
(
    N_wirings,
    n_O_wir,
    n_I, ..., n_I,
    n_O, ..., n_O
)
```

with `n_copies` input axes followed by `n_copies` output axes.

For the binary three-copy example:

```text
wirings.shape = (N_wirings, 2, 2, 2, 2, 2, 2, 2).
```

You can also run the complete effects-to-wirings pipeline with:

```python
from wirings_generation import generate_wirings_via_effects_generation

wirings = generate_wirings_via_effects_generation(
    effects_cfg=effects_cfg,
    wiring_cfg=wiring_cfg,
    id_save_to="generated/id_effects_2_2_3.pkl",
    ext_save_to="generated/ext_effects_2_2_3.pkl",
    wirings_save_to="generated/wirings_2_2_3.pkl",
)
```

This helper generates the identities, extremal effects, and final wiring tensor in one call.

---

# 5. Generate a single-copy distribution

Every function in `distribution_generation.py` returns a normalized array

```text
P[a,b,x,y] = P(a,b|x,y).
```

For a noisy binary PR box:

```python
import numpy as np
from distribution_generation import (
    pr_box_2in_dout,
    white_noise_2in_dout,
)

visibility = 0.8

P_pr = pr_box_2in_dout(2)
P_white = white_noise_2in_dout(2)

P = (
    visibility * P_pr
    + (1.0 - visibility) * P_white
)

P = np.ascontiguousarray(P.astype(np.float32))
```

Other available constructors include:

```python
correlated_noise_2in_dout(d)
pr_box_din_2out(d_inputs, f=...)
white_noise_din_2out(d_inputs)
correlated_noise_din_2out(d_inputs)
```

Use the `2in_dout` functions when Alice and Bob have two inputs and possibly more than two outputs. Use the `din_2out` functions when they have several inputs and binary outputs.

A valid distribution must satisfy, for every input pair,

```python
P[:, :, x, y].sum() == 1
```

and all probabilities must be non-negative.

---

# 6. Build the multi-copy resource

Import:

```python
from Distribution_distillation import build_multi_copy_Q_grouped
```

For `n_copies` identical copies:

```python
Q = build_multi_copy_Q_grouped(
    n_copies=n_copies,
    base=P,
    identical=True,
)
```

The returned tensor is ordered as

```text
Q[
    a1, ..., aK,
    b1, ..., bK,
    x1, ..., xK,
    y1, ..., yK
].
```

For three binary copies:

```text
Q.shape = (2,2,2, 2,2,2, 2,2,2, 2,2,2).
```

Different distributions can be placed in the different copies:

```python
Q = build_multi_copy_Q_grouped(
    n_copies=3,
    base=[P1, P2, P3],
    identical=False,
)
```

This is used by the `"one_distilled"` iterative mode, where one copy evolves while the remaining copies stay equal to the original distribution.

---

# 7. Apply a known wiring protocol directly

When the four wiring indices are already known, construct the complete protocol:

```python
from Distribution_distillation import (
    pack_wirings_vector,
    distill_to_P_grouped,
)

bundle = pack_wirings_vector(
    wirings,
    alice_indices=[A0, A1],
    bob_indices=[B0, B1],
)
```

The result is ordered as:

```text
bundle[0] = Alice's wiring for x=0
bundle[1] = Alice's wiring for x=1
bundle[2] = Bob's wiring for y=0
bundle[3] = Bob's wiring for y=1
```

Apply it:

```python
P_out = distill_to_P_grouped(
    Q,
    bundle,
    normalize=True,
)
```

The function contracts the internal inputs and outputs of the wiring tensors with `Q` and returns the effective distribution

```text
P_out[a,b,x,y].
```

Evaluate the original and distilled Bell values:

```python
from Nonlocality_distillation import bell_value

original = bell_value(P, which="chsh")
distilled = bell_value(P_out, which="chsh")

print("Original CHSH:", original["value"])
print("Distilled CHSH:", distilled["value"])
```

This direct path is the correct choice when testing a protocol supplied by a paper or when a previous search has already found the four indices.

---

# 8. Search over the complete wiring library

When the best protocol is not known, first construct all pairwise wiring correlators:

```python
from Nonlocality_distillation import get_correlator_matrices

corr = get_correlator_matrices(Q, wirings)
```

For binary final outputs, `corr` is a matrix

```text
E.shape = (N_wirings, N_wirings),
```

where `E[i,j]` is the correlator obtained when Alice uses wiring `i` and Bob uses wiring `j`.

Then maximize CHSH:

```python
from Nonlocality_distillation import chsh_all_maximizers

best_value, best_sets = chsh_all_maximizers(
    corr,
    tol=0.0,
)
```

Each returned row is:

```text
[A0, A1, B0, B1].
```

For multi-output wirings, `get_correlator_matrices` returns:

```python
S_plus, S_minus = get_correlator_matrices(Q, wirings)
```

and the corresponding optimizer is:

```python
from Nonlocality_distillation import cglmp_all_maximizers

best_value, best_sets = cglmp_all_maximizers(
    S_plus,
    S_minus,
    tol=0.0,
)
```

The search avoids an explicit four-level loop over all possible `[A0,A1,B0,B1]` choices by separating the Bell expression into terms that can be maximized independently for fixed Bob wirings.

The main limitation is memory. A matrix for `N` wirings contains `N**2` entries. For example, `26,838**2` float32 entries require roughly 2.9 GB for one matrix, before counting the wiring library and temporary arrays.

---

# 9. Iteratively distil with several candidate protocols

After selecting a manageable list of candidate protocols, use:

```python
from Nonlocality_distillation import iterate_best_binary_distillation
```

Candidate protocols can be supplied as library indices:

```python
candidate_sets = np.array([
    [A0_1, A1_1, B0_1, B1_1],
    [A0_2, A1_2, B0_2, B1_2],
])
```

Run the iteration:

```python
result = iterate_best_binary_distillation(
    P,
    candidate_sets,
    n_copies=3,
    wirings_library=wirings,
    wiring_set_names=["protocol 1", "protocol 2"],
    iteration_mode="all_distilled",
    max_iterations=100,
    improvement_tol=0.0,
    keep_distribution_history=True,
    verbose=True,
)
```

At each round the routine:

1. constructs the required multi-copy resource;
2. applies every candidate protocol;
3. calculates the CHSH value of every candidate output;
4. chooses the protocol giving the largest immediate CHSH value;
5. accepts the round only if that value is strictly larger than the current value.

The optimization is greedy. It chooses the best next round, not the globally optimal future sequence.

The two iteration modes are:

### `iteration_mode="all_distilled"`

Every copy in the next round is the current distribution:

```text
P_r ⊗ P_r ⊗ ... ⊗ P_r.
```

### `iteration_mode="one_distilled"`

One copy is the current distribution and all other copies remain equal to the original one:

```text
P_r ⊗ P_0 ⊗ ... ⊗ P_0.
```

Use `updated_copy_index` to choose the position of the evolving copy.

Important returned fields include:

```python
result["initial_value"]
result["final_value"]
result["final_distribution"]
result["successful_iterations"]
result["attempted_rounds"]
result["value_history"]
result["candidate_value_history"]
result["chosen_set_indices"]
result["chosen_set_names"]
result["stop_reason"]
result["distribution_history"]
```

`stop_reason` is usually `"no_improvement"` or `"max_iterations"`.

---

# 10. Define the three-distribution plane used by the plots

The plotting file is specifically designed for binary-input, binary-output CHSH distributions.

Provide three distributions:

```python
distributions = np.stack([
    P_eta,
    P_alpha,
    P_remainder,
])
```

At every point, it constructs:

```text
P(eta,alpha)
  = eta P_eta
  + alpha P_alpha
  + (1-eta-alpha) P_remainder.
```

Only the triangular physical region is scanned:

```text
eta >= 0,
alpha >= 0,
eta + alpha <= 1.
```

The horizontal axis is `eta` and the vertical axis is `alpha`.

If your distillation file still has a suffixed filename, load it with:

```python
from Nonlocality_distillation_plots import load_distillation_module

nd = load_distillation_module(
    "Nonlocality_distillation(8).py"
)
```

Then pass:

```python
distillation_module=nd
```

to the scan functions. With canonical filenames, this is not necessary.

---

# 11. One-round scan

Run the expensive numerical scan once:

```python
from Nonlocality_distillation_plots import scan_one_round_regions

one_round = scan_one_round_regions(
    distributions,
    candidate_sets,
    n_copies=3,
    wirings_library=wirings,
    wiring_set_names=["protocol 1", "protocol 2"],
    resolution=101,
    improvement_tol=0.0,
    progress=True,
)
```

For every valid grid point, the function:

1. constructs the mixture;
2. computes its original CHSH value;
3. applies each candidate wiring set once to identical copies;
4. computes every distilled CHSH value;
5. marks a set as improving only when

```text
distilled_CHSH > original_CHSH + improvement_tol.
```

Important returned arrays are:

```python
one_round["original_values"]
one_round["candidate_values"]
one_round["improvement_mask"]
one_round["distillable_union"]
one_round["best_set_index"]
one_round["best_distilled_values"]
one_round["best_increases"]
```

Their meanings are:

- `candidate_values[j,i,k]`: output CHSH from wiring set `j`;
- `improvement_mask[j,i,k]`: whether set `j` strictly improves the original;
- `distillable_union[i,k]`: whether at least one set improves;
- `best_set_index[i,k]`: index of the best improving set, or `-1` if none improves;
- `best_increases[i,k]`: best output CHSH minus the original CHSH.

---

# 12. Plot the one-round regions

Use the previously computed `scan_data` so the scan is not repeated.

## Union and outer boundaries

```python
from Nonlocality_distillation_plots import plot_distillable_outer_bound

fig, ax, _ = plot_distillable_outer_bound(
    scan_data=one_round,
    show_individual_bounds=True,
    fill_union=True,
    save_path="distillable_region.png",
)
```

This plot shows:

- the union of all points distilled by at least one protocol;
- a black outer boundary for the union;
- optionally, the separate boundary of every supplied protocol.

## Best improving protocol

```python
from Nonlocality_distillation_plots import plot_best_wiring_regions

fig, ax, _ = plot_best_wiring_regions(
    scan_data=one_round,
    save_path="best_protocol_region.png",
)
```

At each point, this plot compares only protocols that strictly improve the original CHSH value. A protocol that gives the largest candidate value but does not improve the original distribution is not allowed to win.

Points where no protocol improves are shown in the `"No wiring improves"` region.

---

# 13. Scan the communication-complexity region

The default communication-complexity threshold is

```text
CC = 4*sqrt(2/3) ≈ 3.265986.
```

Run:

```python
from Nonlocality_distillation_plots import (
    scan_communication_complexity_region,
)

cc_scan = scan_communication_complexity_region(
    distributions,
    candidate_sets,
    n_copies=3,
    wirings_library=wirings,
    wiring_set_names=["protocol 1", "protocol 2"],
    resolution=101,
    iteration_mode="all_distilled",
    max_iterations=100,
    improvement_tol=0.0,
    keep_histories=False,
    progress=True,
)
```

For every grid point, this function calls `iterate_best_binary_distillation`. The protocol is allowed to change from round to round because the best improving candidate is selected at every step.

Important returned masks are:

```python
cc_scan["already_above_bound"]
cc_scan["crosses_after_distillation"]
cc_scan["reaches_or_stays_above_bound"]
```

They mean:

- `already_above_bound`: the original distribution already has CHSH above the CC threshold;
- `crosses_after_distillation`: the original distribution is not above the bound, but iterative distillation pushes it strictly above;
- `reaches_or_stays_above_bound`: the final distribution is above the bound, whether initially or after distillation.

The scan also returns:

```python
cc_scan["initial_values"]
cc_scan["final_values"]
cc_scan["successful_iterations"]
cc_scan["attempted_rounds"]
cc_scan["stop_reasons"]
```

The comparison with the CC bound is strict:

```text
CHSH > 4*sqrt(2/3).
```

---

# 14. Plot and extract the CC points

Plot the scan:

```python
from Nonlocality_distillation_plots import (
    plot_communication_complexity_region,
)

fig, ax, _ = plot_communication_complexity_region(
    scan_data=cc_scan,
    distinguish_initial_violations=True,
    save_path="cc_region.png",
)
```

With `distinguish_initial_violations=True`, the figure separates:

1. points that never reach the bound;
2. points crossing it only after distillation;
3. points already above it initially.

Extract the discrete grid coordinates that cross only after distillation:

```python
mask = cc_scan["crosses_after_distillation"]

cc_points = np.column_stack([
    cc_scan["ETA"][mask],
    cc_scan["ALPHA"][mask],
    cc_scan["initial_values"][mask],
    cc_scan["final_values"][mask],
    cc_scan["successful_iterations"][mask],
])
```

Save them:

```python
np.savetxt(
    "cc_points.csv",
    cc_points,
    delimiter=",",
    header="eta,alpha,initial_chsh,final_chsh,iterations",
    comments="",
)
```

These are sampled grid points, not an analytical continuous boundary.

---

# 15. Resolution, runtime, and accuracy

With:

```python
resolution=101
```

the scan uses 101 values on each axis but keeps only the points satisfying `eta + alpha <= 1`, giving approximately 5,151 valid mixtures.

A larger resolution:

- makes boundaries smoother;
- detects narrower regions;
- increases runtime approximately with the number of valid grid points.

The CC scan is significantly more expensive than the one-round scan because each point may require many rounds and tests every candidate protocol at every round.

A practical workflow is:

```text
resolution=21 or 31  -> check that everything works
resolution=101       -> normal figure
resolution=301+      -> refined boundary, if runtime permits
```

Increasing `max_iterations` can also enlarge the detected CC region near a slowly converging boundary.

---

# 16. Recommended complete workflow

```python
# 1. Generate or load id_effects, ext_effects, and wirings.

# 2. Generate the three component distributions.
distributions = np.stack([P_eta, P_alpha, P_remainder])

# 3. Supply candidate CHSH protocols as rows [A0,A1,B0,B1].
candidate_sets = np.array([
    [A0_1, A1_1, B0_1, B1_1],
    [A0_2, A1_2, B0_2, B1_2],
])

# 4. Run the one-round scan once.
one_round = scan_one_round_regions(
    distributions,
    candidate_sets,
    n_copies=n_copies,
    wirings_library=wirings,
    wiring_set_names=["protocol 1", "protocol 2"],
    resolution=101,
)

# 5. Produce both one-round plots from the same data.
plot_distillable_outer_bound(
    scan_data=one_round,
    save_path="distillable_region.png",
)

plot_best_wiring_regions(
    scan_data=one_round,
    save_path="best_protocol_region.png",
)

# 6. Run the separate iterative CC scan.
cc_scan = scan_communication_complexity_region(
    distributions,
    candidate_sets,
    n_copies=n_copies,
    wirings_library=wirings,
    wiring_set_names=["protocol 1", "protocol 2"],
    resolution=101,
    iteration_mode="all_distilled",
    max_iterations=100,
)

# 7. Plot and export the CC region.
plot_communication_complexity_region(
    scan_data=cc_scan,
    save_path="cc_region.png",
)
```

---

# 17. Run the sanity checks

Use the updated test file:

```bash
python test_file_updated.py
```

The test:

1. generates actual effects and wirings;
2. locates copy-selection wirings;
3. confirms that those wirings reproduce the original Bell value;
4. confirms that the optimized Bell value is not smaller than the original one.

Keep the test scenarios small because the pairwise correlator matrices scale quadratically with the number of wirings.
