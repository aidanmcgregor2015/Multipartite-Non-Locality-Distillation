## Generating effects and wirings

The generation process is divided into two stages:

1. `effects_generation.py` generates the identity effects and extremal binary effects for the chosen scenario.
2. `wirings_generation.py` combines compatible effects into complete wirings.

The main parameters are:

* `n_I`: number of inputs of each copy of the original distribution;
* `n_O`: number of outputs of each copy of the original distribution;
* `n_copies`: number of copies used by the wiring;
* `n_O_wir`: number of outputs of the final wiring.

Each generated library element represents one individual wiring. Global inputs are not included at this stage. For example, in a later CHSH search, different elements of the library are selected for Alice's two inputs and Bob's two inputs.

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

* `n_I`: number of inputs of each original box;
* `n_O`: number of outputs of each original box;
* `n_copies`: number of copies combined by the wiring;
* `verbose`: whether to display detailed generation progress.

The number of nonzero entries in every identity effect is fixed internally to

```python
n_O ** n_copies
```

and does not need to be specified by the user.

The generator also automatically:

* orders constant-input identities first;
* prefers constant-input representatives of equivalent effects;
* prints the final numbers of identities and effects;
* prints the path whenever an array is saved.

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

The result is always returned, including when it is also saved to a file.

### Save the identity effects

An explicit save path can be provided:

```python
id_effects = effects_generator.get_id_effects(
    save_to="generated/id_effects_2_2_3.pkl"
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

* `"all"`: one representative for every operationally distinct effect;
* `"wiring"`: only effects admitting a valid wiring representation;
* `"nonwiring"`: only effects that do not admit a wiring representation.

For wiring generation, the usual choice is:

```python
which="wiring"
```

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

When no identity effects are supplied, the program informs the user that a fresh identity-effect enumeration will be performed.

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

The array is both saved and returned.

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

* `n_I_effects`: number of inputs of the original boxes;
* `n_O_effects`: number of outputs of the original boxes;
* `n_copies`: number of copies used by each wiring;
* `n_O_wir`: number of outputs of the generated wiring;
* `effects_which`: type of effect pool supplied to the generator;
* `save_to`: optional path at which the complete wiring library is saved.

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
identity - sum(other output effects).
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

* `n_copies` internal-input axes;
* followed by `n_copies` internal-output axes.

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
(wiring, output, x1, x2, x3, a1, a2, a3).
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

## 6. Complete step-by-step example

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

## 7. One-call generation

The two stages can also be run with the high-level helper:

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

## 8. Loading a previously generated wiring library

The generated files use Python's pickle format.

```python
import pickle

with open("generated/wirings_2_2_3.pkl", "rb") as file:
    wirings = pickle.load(file)

print(wirings.shape)
```

Only load pickle files from trusted sources, since pickle files can execute arbitrary Python code during loading.

---

## Generation notes

* Effect and wiring counts grow very rapidly with `n_O` and `n_copies`.
* Identity effects are freshly recomputed whenever `get_id_effects()` is called.
* To avoid repeating identity generation, save the identity array and pass its path to `get_extremal_effects()`.
* For `n_O_wir = 2`, each selected extremal effect produces one binary-output wiring.
* For `n_O_wir > 2`, several compatible effects are combined, and all distinct output-label orderings are retained.
* Each returned library element is one wiring and has no global-input axis.
* Global input settings are assigned later by selecting different wiring-library elements for the different inputs of Alice and Bob.
