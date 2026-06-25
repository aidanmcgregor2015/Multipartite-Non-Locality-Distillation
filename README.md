## Generating effects and wirings

The generation process is divided into two stages:

1. `effects_generation.py` generates the identity effects and extremal binary effects for the chosen scenario.
2. `wirings_generation.py` combines compatible effects into complete wirings.

The main parameters are:

- `n_I`: number of inputs of each copy of the original distribution;
- `n_O`: number of outputs of each copy of the original distribution;
- `n_copies`: number of copies used by the wiring;
- `n_O_wir`: number of outputs of the final wiring.

Each generated library element represents one individual wiring. Global inputs are not included at this stage.

For example, in a later CHSH search, different elements of the library are selected for Alice's two inputs and Bob's two inputs.

### Additional requirement: MOSEK Fusion

Effect generation uses the MOSEK Fusion API. A working MOSEK installation and licence are therefore required.

```bash
pip install Mosek
```

MOSEK installation and licence instructions are available in the official MOSEK documentation.

---

## 1. Configure the effect-generation problem

Import the configuration and generator classes:

```python
from effects_generation import EffectsConfig, EffectsGenerator
```

Create an `EffectsConfig` object:

```python
effects_cfg = EffectsConfig(
    n_I=2,
    n_O=2,
    n_copies=3,
    verbose=True,
)
```

The parameters are:

- `n_I`: number of inputs of each original box;
- `n_O`: number of outputs of each original box;
- `n_copies`: number of copies combined by the wiring;
- `verbose`: whether to display detailed generation progress.

Create the generator with:

```python
effects_generator = EffectsGenerator(effects_cfg)
```

---

## 2. Generate the identity effects

Identity effects are generated with:

```python
id_effects = effects_generator.get_id_effects()
```

Every call performs a fresh enumeration. During the enumeration, the number of identities found is displayed on a single updating terminal line.

Typical terminal output has the form:

```text
[get_id_effects] freshly generating identity effects...
[identity effects] found: 12
[get_id_effects] identity effects: 12
```

The exact number depends on the selected scenario.

### Returned array

The returned object is a NumPy array with shape

```text
(N_identities, d)
```

where

```python
d = (n_I * n_O) ** n_copies
```

Each row is a binary flattened identity effect.

The flattened index follows the interleaved ordering

```text
(x1, a1, x2, a2, ..., xK, aK)
```

where `K = n_copies`.

### Save the identity effects

An explicit save path can be provided:

```python
id_effects = effects_generator.get_id_effects(
    save_to="generated/id_effects_2_2_3.pkl",
)
```

This both saves and returns the array.

It is also possible to generate the filename from a directory and prefix:

```python
id_effects = effects_generator.get_id_effects(
    save_dir="generated",
    prefix="2_2_3",
)
```

This produces:

```text
generated/id_eff_2_2_3.pkl
```

---

## 3. Generate the extremal effects

Once the identity effects are available, generate the extremal effects with:

```python
extremal_effects = effects_generator.get_extremal_effects(
    id_effects=id_effects,
    which="wiring",
)
```

The `which` argument selects the effect pool:

- `"all"`: generates the complete set of extremal effects;
- `"wiring"`: generates only the extremal effects that admit a wiring representation;
- `"nonwiring"`: generates only the extremal effects that do not admit a wiring representation.

### Accepted identity-effect inputs

The `id_effects` argument can be supplied in three forms.

#### Use an existing NumPy array

```python
extremal_effects = effects_generator.get_extremal_effects(
    id_effects=id_effects,
    which="wiring",
)
```

#### Load identity effects from a pickle file

```python
extremal_effects = effects_generator.get_extremal_effects(
    id_effects="generated/id_effects_2_2_3.pkl",
    which="wiring",
)
```

#### Recompute the identity effects

```python
extremal_effects = effects_generator.get_extremal_effects(
    which="wiring",
)
```

When `id_effects` is omitted, the identity effects are freshly generated before the extremal effects are constructed.

### Returned array

The output is a binary NumPy array with shape

```text
(N_effects, d)
```

with the same flattened dimension

```python
d = (n_I * n_O) ** n_copies
```

and the same interleaved index ordering as the identity effects.

Typical output is:

```text
[effects_generation] Known effect total for (...): 26838
[get_extremal_effects:wiring] extremal effects: 26838
```

### Save the extremal effects

```python
extremal_effects = effects_generator.get_extremal_effects(
    id_effects=id_effects,
    which="wiring",
    save_to="generated/wiring_effects_2_2_3.pkl",
)
```

---

## 4. Configure the wiring-generation problem

Import the wiring classes:

```python
from wirings_generation import WiringConfig, WiringGenerator
```

Create a `WiringConfig` object:

```python
wiring_cfg = WiringConfig(
    n_I_effects=2,
    n_O_effects=2,
    n_copies=3,
    n_O_wir=2,
    effects_which="wiring",
    save_to="generated/wirings_2_2_3.pkl",
)
```

The parameters are:

- `n_I_effects`: number of inputs of the original boxes;
- `n_O_effects`: number of outputs of the original boxes;
- `n_copies`: number of copies used by each wiring;
- `n_O_wir`: number of outputs of the generated wiring;
- `effects_which`: type of effect pool supplied to the generator;
- `save_to`: optional path at which the complete wiring library is saved.

The value of `effects_which` should match the value used when generating `extremal_effects`.

For example:

```python
extremal_effects = effects_generator.get_extremal_effects(
    id_effects=id_effects,
    which="wiring",
)

wiring_cfg = WiringConfig(
    n_I_effects=2,
    n_O_effects=2,
    n_copies=3,
    n_O_wir=2,
    effects_which="wiring",
)
```

---

## 5. Generate the complete wiring library

Create the wiring generator:

```python
wiring_generator = WiringGenerator(wiring_cfg)
```

Then generate all wirings:

```python
wirings = wiring_generator.run(
    id_effects,
    extremal_effects,
)
```

The `run` method performs two steps:

1. it determines all compatible collections of effects;
2. it materializes these collections as complete wiring tensors.

The final output effect is constructed as the remainder

```text
identity - sum(other output effects)
```

For more than two wiring outputs, all distinct orderings of the explicitly selected output effects are included.

The first identity containing a given wiring is used internally to avoid generating the same wiring repeatedly from different identity representations.

### Returned wiring tensor

The returned array has shape

```text
(
    N_wirings,
    n_O_wir,
    n_I_effects, ..., n_I_effects,
    n_O_effects, ..., n_O_effects,
)
```

There are:

- `n_copies` internal-input axes;
- followed by `n_copies` internal-output axes.

Equivalently, one wiring is indexed as

```text
W[
    output,
    x1, ..., xK,
    a1, ..., aK
]
```

and the complete library is indexed as

```text
wirings[
    wiring_index,
    output,
    x1, ..., xK,
    a1, ..., aK
]
```

For example, for

```python
n_I_effects = 2
n_O_effects = 2
n_copies = 3
n_O_wir = 2
```

the returned shape is

```text
(N_wirings, 2, 2, 2, 2, 2, 2, 2)
```

The axes are

```text
(wiring, output, x1, x2, x3, a1, a2, a3)
```

Typical terminal output is:

```text
[generate_wiring_indices] Known wiring total for (...): 26838
[generate_wiring_indices] wirings: 26838/26838 (100.00%) (n_O_wir=2)
[materialize_wirings] tensor shape: (26838, 2, 2, 2, 2, 2, 2, 2)
[run] saved to: generated/wirings_2_2_3.pkl
```

If `save_to=None`, the wiring tensor is returned without being saved.

---

## 6. Complete wiring-generation example

The following example generates all binary-output wirings for three copies of a two-input, two-output box:

```python
from effects_generation import EffectsConfig, EffectsGenerator
from wirings_generation import WiringConfig, WiringGenerator


# Original-box scenario
n_I = 2
n_O = 2
n_copies = 3

# Number of outputs of the final wiring
n_O_wir = 2


# ------------------------------------------------------------
# Generate identity and extremal effects
# ------------------------------------------------------------

effects_cfg = EffectsConfig(
    n_I=n_I,
    n_O=n_O,
    n_copies=n_copies,
    verbose=True,
)

effects_generator = EffectsGenerator(effects_cfg)

id_effects = effects_generator.get_id_effects(
    save_to="generated/id_effects_2_2_3.pkl",
)

extremal_effects = effects_generator.get_extremal_effects(
    id_effects=id_effects,
    which="wiring",
    save_to="generated/wiring_effects_2_2_3.pkl",
)


# ------------------------------------------------------------
# Generate complete wirings
# ------------------------------------------------------------

wiring_cfg = WiringConfig(
    n_I_effects=n_I,
    n_O_effects=n_O,
    n_copies=n_copies,
    n_O_wir=n_O_wir,
    effects_which="wiring",
    save_to="generated/wirings_2_2_3.pkl",
)

wiring_generator = WiringGenerator(wiring_cfg)

wirings = wiring_generator.run(
    id_effects,
    extremal_effects,
)

print("Identity effects shape:", id_effects.shape)
print("Extremal effects shape:", extremal_effects.shape)
print("Wiring library shape:", wirings.shape)
```

---

## 7. One-call wiring generation

The two generation stages can also be run with the high-level helper:

```python
from effects_generation import EffectsConfig
from wirings_generation import (
    WiringConfig,
    generate_wirings_via_effects_generation,
)


effects_cfg = EffectsConfig(
    n_I=2,
    n_O=2,
    n_copies=3,
    verbose=True,
)

wiring_cfg = WiringConfig(
    n_I_effects=2,
    n_O_effects=2,
    n_copies=3,
    n_O_wir=2,
    effects_which="wiring",
)

wirings = generate_wirings_via_effects_generation(
    effects_cfg=effects_cfg,
    wiring_cfg=wiring_cfg,
    id_save_to="generated/id_effects_2_2_3.pkl",
    ext_save_to="generated/wiring_effects_2_2_3.pkl",
    wirings_save_to="generated/wirings_2_2_3.pkl",
)
```

This helper:

1. generates the identity effects;
2. generates the selected extremal-effect pool;
3. generates all compatible wirings;
4. saves the requested intermediate arrays;
5. returns the final wiring library.

---

## 8. Loading a generated wiring library

The generated files use Python's pickle format.

```python
import pickle

with open("generated/wirings_2_2_3.pkl", "rb") as file:
    wirings = pickle.load(file)

print(wirings.shape)
```

Only load pickle files from trusted sources, since pickle files can execute arbitrary Python code during loading.

---

# Generating input distributions

The functions in `distribution_generation.py` return conditional probability distributions in the ordering

```text
P[a, b, x, y] = P(a,b|x,y)
```

Each returned distribution is normalized separately for every input pair `(x,y)`.

---

## 9. Two-input, multi-output distributions

Import the main functions with:

```python
from distribution_generation import (
    pr_box_2in_dout,
    white_noise_2in_dout,
    correlated_noise_2in_dout,
)
```

### Generalized PR box

Generate a generalized PR box with:

```python
P_pr = pr_box_2in_dout(
    d=3,
    alpha=0,
    beta=0,
    gamma=0,
)
```

The distribution satisfies

```text
(a + b) mod d
=
x*y + alpha*x + beta*y + gamma mod d
```

and has shape

```text
(d, d, 2, 2)
```

The parameters `alpha`, `beta`, and `gamma` select different locally equivalent generalized PR boxes.

### White noise

```python
P_white = white_noise_2in_dout(d=3)
```

The returned distribution satisfies

```text
P(a,b|x,y) = 1 / d^2
```

for every value of `a`, `b`, `x`, and `y`.

### Correlated noise

```python
P_correlated = correlated_noise_2in_dout(d=3)
```

This distribution satisfies

```text
P(a,b|x,y) = 1/d if a=b
```

and is zero otherwise.

### Noisy generalized PR box

A noisy generalized PR box can be constructed as:

```python
visibility = 0.8

P = (
    visibility * P_pr
    + (1.0 - visibility) * P_white
)
```

For numerical searches, the result can be converted to a contiguous `float32` array:

```python
import numpy as np

P = np.ascontiguousarray(P.astype(np.float32))
```

---

## 10. Multi-input, binary-output distributions

Import the binary-output functions with:

```python
from distribution_generation import (
    pr_box_din_2out,
    white_noise_din_2out,
    correlated_noise_din_2out,
)
```

### Functional PR-like box

Generate a functional XOR box with:

```python
P_pr = pr_box_din_2out(
    d_inputs=3,
    f="xy_mod2",
)
```

It satisfies

```text
a xor b = f(x,y)
```

and has shape

```text
(2, 2, d_inputs, d_inputs)
```

The function `f` can be supplied in three forms:

- `"xy_mod2"`, which uses `f(x,y) = (x*y) mod 2`;
- a Python callable returning `0` or `1`;
- a binary NumPy array with shape `(d_inputs,d_inputs)`.

For example:

```python
import numpy as np

relation = np.zeros((3, 3), dtype=int)
relation[0, 2] = 1

P_chain = pr_box_din_2out(
    d_inputs=3,
    f=relation,
)
```

### White noise

```python
P_white = white_noise_din_2out(
    d_inputs=3,
)
```

### Correlated noise

```python
P_correlated = correlated_noise_din_2out(
    d_inputs=3,
)
```

---

# Building and applying multi-copy distributions

## 11. Build the grouped multi-copy distribution

The function `build_multi_copy_Q_grouped` in `Distribution_distillation.py` constructs the product of the distributions used by a multi-copy wiring.

Import it with:

```python
from Distribution_distillation import build_multi_copy_Q_grouped
```

For `K` identical copies of one distribution `P`, use:

```python
K = 2

Q = build_multi_copy_Q_grouped(
    n_copies=K,
    base=P,
    identical=True,
)
```

The returned tensor uses the grouped ordering

```text
Q[
    a1, ..., aK,
    b1, ..., bK,
    x1, ..., xK,
    y1, ..., yK
]
```

If

```text
P.shape = (n_O, n_O, n_I, n_I)
```

then `Q` contains:

- `K` Alice-output axes;
- `K` Bob-output axes;
- `K` Alice-input axes;
- `K` Bob-input axes.

Different distributions can be used for the different copies:

```python
Q = build_multi_copy_Q_grouped(
    n_copies=2,
    base=[P_first, P_second],
    identical=False,
)
```

All supplied distributions must have the same shape.

---

## 12. Pack selected wirings

A generated library contains individual wirings. It does not directly contain complete Bell-test strategies.

Different wiring-library elements must therefore be selected for each global input of Alice and Bob.

For two global inputs per party, use:

```python
from Distribution_distillation import pack_wirings_vector
```

Then select the four required wirings:

```python
wiring_bundle = pack_wirings_vector(
    wirings,
    alice_indices=[alice_x0, alice_x1],
    bob_indices=[bob_y0, bob_y1],
)
```

The resulting array is ordered as

```text
[
    Alice wiring for x=0,
    Alice wiring for x=1,
    Bob wiring for y=0,
    Bob wiring for y=1
]
```

This helper assumes that Alice and Bob each have exactly two global inputs.

---

## 13. Construct an explicit distilled distribution

Import the direct distillation function with:

```python
from Distribution_distillation import distill_to_P_grouped
```

Apply the selected wirings to the grouped multi-copy distribution:

```python
P_distilled = distill_to_P_grouped(
    Q,
    wiring_bundle,
    normalize=True,
)
```

The returned distribution has shape

```text
(n_O_wir, n_O_wir, 2, 2)
```

and is indexed as

```text
P_distilled[a, b, x, y]
```

When `normalize=True`, each input slice is divided by its total mass.

A zero-mass input slice raises an error.

### Complete direct-distillation example

```python
from Distribution_distillation import (
    build_multi_copy_Q_grouped,
    pack_wirings_vector,
    distill_to_P_grouped,
)


Q = build_multi_copy_Q_grouped(
    n_copies=n_copies,
    base=P,
    identical=True,
)

wiring_bundle = pack_wirings_vector(
    wirings,
    alice_indices=[alice_x0, alice_x1],
    bob_indices=[bob_y0, bob_y1],
)

P_distilled = distill_to_P_grouped(
    Q,
    wiring_bundle,
    normalize=True,
)

print("Distilled distribution shape:", P_distilled.shape)
```

---

# Searching over the complete wiring library

## 14. Construct the correlator matrices

The main search function in `Nonlocality_distillation.py` is:

```python
from Nonlocality_distillation import get_correlator_matrices
```

Call it with the grouped multi-copy distribution and the complete wiring library:

```python
corr = get_correlator_matrices(
    Q,
    wirings,
)
```

The function evaluates every ordered pair of wirings:

- one wiring is used by Alice;
- one wiring is used by Bob.

### Binary-output wirings

If `n_O_wir == 2`, the function returns one matrix:

```python
E = get_correlator_matrices(
    Q,
    wirings,
)
```

Its shape is

```text
(N_wirings, N_wirings)
```

and its entries are binary correlators:

```text
E[i,j]
=
sum_{a,b} (-1)^(a+b) P_{i,j}(a,b)
```

where wiring `i` is used by Alice and wiring `j` is used by Bob.

### Multi-output wirings

If `n_O_wir > 2`, the function returns two matrices:

```python
S_plus, S_minus = get_correlator_matrices(
    Q,
    wirings,
)
```

Both matrices have shape

```text
(N_wirings, N_wirings)
```

They contain the weighted output relations used in the CGLMP expression.

The standard CGLMP weights are

```text
w_k = 1 - 2k/(d-1)
```

with

```text
k = 0, ..., floor(d/2)-1
```

The contractions are normalized separately for every pair of wirings.

If a wiring pair produces zero total mass, its correlator value is set to zero.

### Memory requirement

The correlator matrices contain

```text
N_wirings^2
```

entries.

The wiring count should therefore remain small enough that one or two square matrices of this size fit in memory.

---

## 15. Optimize the CHSH value

Import the CHSH optimization functions with:

```python
from Nonlocality_distillation import (
    chsh_max_value,
    chsh_all_maximizers,
)
```

First construct the correlator matrix:

```python
E = get_correlator_matrices(
    Q,
    wirings,
)
```

Return only the maximal CHSH value with:

```python
best_value = chsh_max_value(
    E,
    tol=0.0,
)
```

Return the maximal value and every maximizing wiring combination with:

```python
best_value, combinations = chsh_all_maximizers(
    E,
    tol=0.0,
)
```

Each row of `combinations` is ordered as

```text
[A0, A1, B0, B1]
```

where each entry is an index in the generated wiring library.

The optimized expression is

```text
E(A0,B0)
+ E(A0,B1)
+ E(A1,B0)
- E(A1,B1)
```

Example:

```python
E = get_correlator_matrices(
    Q,
    wirings,
)

best_value, combinations = chsh_all_maximizers(
    E,
    tol=0.0,
)

print("Maximal CHSH value:", float(best_value))
print("Number of maximizers:", combinations.shape[0])

if combinations.shape[0] > 0:
    print(
        "First strategy [A0,A1,B0,B1]:",
        combinations[0],
    )
```

---

## 16. Optimize the CGLMP value

Import the CGLMP optimization functions with:

```python
from Nonlocality_distillation import (
    cglmp_max_value,
    cglmp_all_maximizers,
)
```

First construct the two CGLMP matrices:

```python
S_plus, S_minus = get_correlator_matrices(
    Q,
    wirings,
)
```

Return only the maximal value with:

```python
best_value = cglmp_max_value(
    S_plus,
    S_minus,
    tol=0.0,
)
```

Return the maximal value and every maximizing wiring combination with:

```python
best_value, combinations = cglmp_all_maximizers(
    S_plus,
    S_minus,
    tol=0.0,
)
```

Each row of `combinations` is ordered as

```text
[X1, X2, Y1, Y2]
```

where:

- `X1` selects Alice's wiring for her first input;
- `X2` selects Alice's wiring for her second input;
- `Y1` selects Bob's wiring for his first input;
- `Y2` selects Bob's wiring for his second input.

The optimized standard CGLMP split is

```text
max_X1 [
    S_plus(X1,Y1)
    + S_minus(X1,Y2)
]
+
max_X2 [
    -S_plus(X2,Y1)
    + S_plus(X2,Y2)
]
```

Example:

```python
S_plus, S_minus = get_correlator_matrices(
    Q,
    wirings,
)

best_value, combinations = cglmp_all_maximizers(
    S_plus,
    S_minus,
    tol=0.0,
)

print("Maximal CGLMP value:", float(best_value))
print("Number of maximizers:", combinations.shape[0])

if combinations.shape[0] > 0:
    print(
        "First strategy [X1,X2,Y1,Y2]:",
        combinations[0],
    )
```

---

## 17. Use the automatic Bell-search dispatcher

The function `all_best_wirings` selects the appropriate optimization routine from the number of outputs of the generated wirings.

Import it with:

```python
from Nonlocality_distillation import all_best_wirings
```

Then call:

```python
best_value, combinations = all_best_wirings(
    corr,
    wirings,
    tol=0.0,
)
```

The dispatcher uses:

- CHSH when `wirings.shape[1] == 2`;
- CGLMP when `wirings.shape[1] > 2`.

For binary-output wirings, `corr` must be the matrix `E`.

For multi-output wirings, `corr` must be the tuple

```python
(S_plus, S_minus)
```

returned by `get_correlator_matrices`.

---

# Evaluating Bell inequalities

## 18. Evaluate a Bell expression on an explicit distribution

The function `bell_value` evaluates a Bell inequality directly from a normalized distribution.

Import it with:

```python
from Nonlocality_distillation import bell_value
```

Its input must have shape

```text
P.shape = (d_A, d_B, m_A, m_B)
```

where:

- `d_A` and `d_B` are the output dimensions;
- `m_A` and `m_B` are the numbers of inputs.

The supported inequality names are:

- `"chsh"`;
- `"chain"`;
- `"cglmp"`;
- `"auto"`.

Using an explicit inequality name is recommended.

### CHSH

```python
result = bell_value(
    P,
    which="chsh",
)
```

CHSH expects

```text
P.shape = (2, 2, 2, 2)
```

### Chained Bell inequality

```python
result = bell_value(
    P,
    which="chain",
)
```

The chained inequality requires binary outputs and the same number of inputs for Alice and Bob.

### CGLMP

```python
result = bell_value(
    P,
    which="cglmp",
)
```

CGLMP requires two inputs per party and equal output dimensions.

### Returned dictionary

The function returns a dictionary containing:

```python
{
    "type": "chsh",
    "value": 3.2,
    "bounds": {
        "local_bound": 2.0,
        "quantum_bound": 2.828427...,
        "nonsignaling_bound": 4.0,
    },
    "violates_local": True,
}
```

Example:

```python
result = bell_value(
    P_distilled,
    which="chsh",
)

print("Bell value:", result["value"])
print(
    "Local bound:",
    result["bounds"]["local_bound"],
)
print(
    "Violates local bound:",
    result["violates_local"],
)
```

For CGLMP, the general dimension-dependent quantum maximum is not inserted automatically.

---

# Complete examples

## 19. Complete CHSH distillation search

The following example starts from a noisy PR box, constructs the multi-copy distribution, and searches over the complete generated wiring library.

The variable `wirings` must contain a library generated for the same values of `n_I`, `n_O`, `n_copies`, and `n_O_wir`.

```python
import numpy as np

from distribution_generation import (
    pr_box_2in_dout,
    white_noise_2in_dout,
)
from Distribution_distillation import (
    build_multi_copy_Q_grouped,
)
from Nonlocality_distillation import (
    bell_value,
    get_correlator_matrices,
    chsh_all_maximizers,
)


# ------------------------------------------------------------
# Initial distribution
# ------------------------------------------------------------

visibility = 0.8

P_pr = pr_box_2in_dout(2)
P_white = white_noise_2in_dout(2)

P = np.ascontiguousarray(
    (
        visibility * P_pr
        + (1.0 - visibility) * P_white
    ).astype(np.float32)
)

original = bell_value(
    P,
    which="chsh",
)

print(
    "Original CHSH value:",
    original["value"],
)


# ------------------------------------------------------------
# Multi-copy distribution
# ------------------------------------------------------------

Q = build_multi_copy_Q_grouped(
    n_copies=n_copies,
    base=P,
    identical=True,
)


# ------------------------------------------------------------
# Search over all generated wirings
# ------------------------------------------------------------

E = get_correlator_matrices(
    Q,
    wirings,
)

best_value, combinations = chsh_all_maximizers(
    E,
    tol=0.0,
)

print(
    "Best distilled CHSH:",
    float(best_value),
)
print(
    "Number of optimal strategies:",
    combinations.shape[0],
)

if combinations.shape[0] > 0:
    print(
        "First optimal strategy:",
        combinations[0],
    )
```

---

## 20. Complete CGLMP distillation search

The following example searches over three-output wirings.

```python
import numpy as np

from distribution_generation import (
    pr_box_2in_dout,
    white_noise_2in_dout,
)
from Distribution_distillation import (
    build_multi_copy_Q_grouped,
)
from Nonlocality_distillation import (
    bell_value,
    get_correlator_matrices,
    cglmp_all_maximizers,
)


# ------------------------------------------------------------
# Initial distribution
# ------------------------------------------------------------

d = 3
visibility = 0.8

P_pr = pr_box_2in_dout(d)
P_white = white_noise_2in_dout(d)

P = np.ascontiguousarray(
    (
        visibility * P_pr
        + (1.0 - visibility) * P_white
    ).astype(np.float32)
)

original = bell_value(
    P,
    which="cglmp",
)

print(
    "Original CGLMP value:",
    original["value"],
)


# ------------------------------------------------------------
# Multi-copy distribution
# ------------------------------------------------------------

Q = build_multi_copy_Q_grouped(
    n_copies=n_copies,
    base=P,
    identical=True,
)


# ------------------------------------------------------------
# Search over all generated wirings
# ------------------------------------------------------------

S_plus, S_minus = get_correlator_matrices(
    Q,
    wirings,
)

best_value, combinations = cglmp_all_maximizers(
    S_plus,
    S_minus,
    tol=0.0,
)

print(
    "Best distilled CGLMP value:",
    float(best_value),
)
print(
    "Number of optimal strategies:",
    combinations.shape[0],
)

if combinations.shape[0] > 0:
    print(
        "First optimal strategy:",
        combinations[0],
    )
```

---

# Sanity checks

## 21. Run the Bell-value sanity checks

The file `test_file.py` checks that the generated wiring library contains copy-selection identity wirings and that the optimized Bell value is never below the original value.

Run it with:

```bash
python test_file.py
```

The default low-complexity checks are:

- CHSH with one and two copies;
- CGLMP with three outputs and one copy;
- the three-input chained Bell inequality with one copy.

For every scenario, the script:

1. generates the identity effects;
2. generates the extremal wiring effects;
3. generates the complete wiring library;
4. locates one copy-selection wiring for each global input;
5. constructs the multi-copy distribution;
6. evaluates the original Bell value;
7. evaluates the value obtained with the identity wirings;
8. searches for the best value over the complete wiring library;
9. raises an error if the identity or optimized value is below the original value.

A successful summary has the form:

```text
inequality           K    wirings         original         identity             best     status
CHSH                 1          6        3.1999999       3.19999981       3.19999981       PASS
CHSH                 2         82        3.1999999       3.20000005       3.20000005       PASS
CGLMP d=3            1         50        3.2000001       3.20000005       3.20000005       PASS
Chained N=3          1          8        4.7999998       4.79999971       4.79999971       PASS
```

Small differences in the final digits come from the use of `float32` in the correlator matrices.

The tested scenarios should remain small because `get_correlator_matrices` constructs arrays whose size scales as

```text
N_wirings^2
```

---

# Workflow summary

The complete workflow is:

```text
single-copy distribution P
        |
        v
build_multi_copy_Q_grouped
        |
        v
multi-copy distribution Q
        |
        +--------------------------------+
        |                                |
        v                                v
select specific wirings          use complete wiring library
        |                                |
        v                                v
pack_wirings_vector              get_correlator_matrices
        |                                |
        v                                v
distill_to_P_grouped        CHSH or CGLMP optimization
        |                                |
        v                                v
explicit distilled P          maximal Bell value
        |
        v
bell_value
```

The direct contraction path is useful when a specific protocol is already known.

The correlator-matrix path is useful when searching over the complete generated wiring library.

---

## Generation and search notes

- Effect and wiring counts grow rapidly with `n_O` and `n_copies`.
- Identity effects are freshly recomputed whenever `get_id_effects()` is called.
- Save the identity effects to avoid repeating their generation.
- Each element of the generated library represents one individual wiring.
- Global Bell-test inputs are assigned later by selecting different elements of the wiring library.
- For `n_O_wir=2`, the search uses the CHSH correlator matrix.
- For `n_O_wir>2`, the search uses the weighted CGLMP coefficient matrices.
- The identity wiring should always allow the optimized Bell value to be at least as large as the original value.
- Small numerical differences around the identity value can occur because the correlator matrices use `float32`.
- Restart the Python process after modifying Numba-compiled functions to ensure that the new implementation is loaded.





# Generating and distilling nonlocal boxes

The code is split into six stages:

1. generate identity and extremal effects;
2. combine them into individual wirings;
3. generate a single-copy distribution;
4. build and distil a multi-copy distribution;
5. search or iterate over wiring sets;
6. scan and plot distillation and communication-complexity regions.

> Effect generation requires MOSEK Fusion and a valid MOSEK licence.

## 1. Generate identity effects, extremal effects, and wirings

```python
from effects_generation import EffectsConfig, EffectsGenerator
from wirings_generation import WiringConfig, WiringGenerator

n_I = 2
n_O = 2
n_copies = 3
n_O_wir = 2

# Identity and extremal effects
eg = EffectsGenerator(
    EffectsConfig(
        n_I=n_I,
        n_O=n_O,
        n_copies=n_copies,
        verbose=True,
    )
)

id_effects = eg.get_id_effects(
    save_to="generated/id_effects.pkl",
)

ext_effects = eg.get_extremal_effects(
    id_effects=id_effects,       # array, pickle path, or omit to recompute
    which="wiring",              # "all", "wiring", or "nonwiring"
    save_to="generated/ext_effects.pkl",
)

# Complete wiring library
wg = WiringGenerator(
    WiringConfig(
        n_I_effects=n_I,
        n_O_effects=n_O,
        n_copies=n_copies,
        n_O_wir=n_O_wir,
        effects_which="wiring",
        save_to="generated/wirings.pkl",
    )
)

wirings = wg.run(id_effects, ext_effects)
```

Each library element is one wiring,

```text
W[output, x1, ..., xK, a1, ..., aK],
```

not a complete Bell strategy. For CHSH, four library elements are later selected as `[A0, A1, B0, B1]`.

## 2. Generate a distribution

All functions in `distribution_generation.py` return

```text
P[a,b,x,y] = P(a,b|x,y).
```

Example: noisy binary PR box.

```python
import numpy as np
from distribution_generation import pr_box_2in_dout, white_noise_2in_dout

v = 0.8
P = v * pr_box_2in_dout(2) + (1.0 - v) * white_noise_2in_dout(2)
P = np.ascontiguousarray(P.astype(np.float32))
```

The file also contains generalized PR, white-noise, and correlated-noise distributions for multi-output or multi-input scenarios.

## 3. Apply a known wiring set

```python
from Distribution_distillation import (
    build_multi_copy_Q_grouped,
    pack_wirings_vector,
    distill_to_P_grouped,
)
from Nonlocality_distillation import bell_value

Q = build_multi_copy_Q_grouped(
    n_copies=n_copies,
    base=P,
    identical=True,
)

bundle = pack_wirings_vector(
    wirings,
    alice_indices=[A0, A1],
    bob_indices=[B0, B1],
)

P_out = distill_to_P_grouped(Q, bundle, normalize=True)

print("Initial:", bell_value(P, which="chsh")["value"])
print("Distilled:", bell_value(P_out, which="chsh")["value"])
```

For different boxes in the copies, use:

```python
Q = build_multi_copy_Q_grouped(
    n_copies=3,
    base=[P1, P2, P3],
    identical=False,
)
```

## 4. Search over the complete wiring library

```python
from Nonlocality_distillation import (
    get_correlator_matrices,
    chsh_all_maximizers,
    cglmp_all_maximizers,
)

corr = get_correlator_matrices(Q, wirings)

if wirings.shape[1] == 2:
    best_value, wiring_sets = chsh_all_maximizers(corr, tol=0.0)
else:
    S_plus, S_minus = corr
    best_value, wiring_sets = cglmp_all_maximizers(
        S_plus,
        S_minus,
        tol=0.0,
    )
```

For CHSH, every returned row is `[A0, A1, B0, B1]`.

The correlator matrices scale as `N_wirings**2`, so exhaustive searches can require substantial memory.

## 5. Iterate several candidate wiring sets

```python
from Nonlocality_distillation import iterate_best_binary_distillation

candidate_sets = [
    [A0_1, A1_1, B0_1, B1_1],
    [A0_2, A1_2, B0_2, B1_2],
]

result = iterate_best_binary_distillation(
    P,
    candidate_sets,
    n_copies=3,
    wirings_library=wirings,
    wiring_set_names=["protocol 1", "protocol 2"],
    iteration_mode="all_distilled",   # or "one_distilled"
    max_iterations=100,
    improvement_tol=0.0,
)

print(result["final_value"])
print(result["chosen_set_names"])
print(result["value_history"])
```

At every round, the function evaluates all candidate sets and accepts only the one giving the largest strict CHSH increase.

- `"all_distilled"` uses \(P_r^{\otimes K}\).
- `"one_distilled"` uses one evolving box and \(K-1\) copies of the original box.

## 6. Scan and plot a three-distribution family

`Nonlocality_distillation_plots.py` scans

```text
P(eta,alpha)
= eta*distributions[0]
+ alpha*distributions[1]
+ (1-eta-alpha)*distributions[2]
```

over `eta >= 0`, `alpha >= 0`, and `eta + alpha <= 1`.

```python
import numpy as np
from Nonlocality_distillation_plots import (
    scan_one_round_regions,
    scan_communication_complexity_region,
    plot_distillable_outer_bound,
    plot_best_wiring_regions,
    plot_communication_complexity_region,
)

distributions = np.stack([P_eta, P_alpha, P_remainder])

one_round = scan_one_round_regions(
    distributions,
    candidate_sets,
    n_copies=3,
    wirings_library=wirings,
    wiring_set_names=["protocol 1", "protocol 2"],
    resolution=101,
    improvement_tol=0.0,
)

plot_distillable_outer_bound(
    scan_data=one_round,
    save_path="distillable_region.png",
)

plot_best_wiring_regions(
    scan_data=one_round,
    save_path="best_wiring_region.png",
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
)

plot_communication_complexity_region(
    scan_data=cc_scan,
    save_path="cc_region.png",
)
```

The plots show:

- `plot_distillable_outer_bound`: points where at least one set increases CHSH;
- `plot_best_wiring_regions`: the best set among those that strictly improve CHSH;
- `plot_communication_complexity_region`: points that initially or after iteration exceed
  \(4\sqrt{2/3}\).

Extract the points that cross the CC bound only after distillation with:

```python
mask = cc_scan["crosses_after_distillation"]

cc_points = np.column_stack(
    (
        cc_scan["ETA"][mask],
        cc_scan["ALPHA"][mask],
    )
)
```

`resolution` controls the grid density. A larger value gives smoother, more accurate boundaries but increases runtime.

## 7. Sanity check

Run:

```bash
python test_file.py
```

It verifies that copy-selection wirings reproduce the original Bell value and that the optimized value is not smaller than it.

