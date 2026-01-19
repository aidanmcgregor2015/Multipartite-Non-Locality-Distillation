# Multipartite Non-Locality Distillation

This repository contains code for **bipartite non-locality distillation**. It provides a small library to **generate and apply wirings** for distillation procedures defined by:

- `n_I`: number of inputs  
- `n_O`: number of outputs  
- `n`: number of copies of a given bipartite distribution

The goal is to generate the relevant wiring sets for a chosen scenario and use them to test distillation protocols on target distributions.

---

## Requirements

Install the following Python packages:

- **Numba** — [see documentation](https://numba.readthedocs.io/en/stable/user/installing.html)  
- **NumPy** — [see documentation](https://numpy.org/install/)

---

## Precomputed wiring sets (pickle files)

You can either:

1. **Run the code** to generate the wiring sets for your scenario (saved as `.pkl` files), or  
2. **Use precomputed pickle files** provided in this repository (when available).

Planned / included scenarios:
- **2 inputs, 2 outputs, 3 copies**
- **2 inputs, 3 outputs, 2 copies → distilled to 2 inputs, 2 outputs**
- **2 inputs, 3 outputs, 2 copies**

> TODO: Add the corresponding `.pkl` files to the repository and link them here.

---

## Wiring generation

### 1) Generate extremal effects

To construct the wiring sets, you must first generate the **extremal effects** using `gen_wirings`.

Our extremal-effect generation follows the approach of:  
[G. Eftaxias, M. Weilenmann, and R. Colbeck, *Multi-system measurements in generalized probabilistic theories and their role in information processing* (arXiv:2209.04474)](https://arxiv.org/pdf/2209.04474)

#### Scaling note
The number of effects grows very rapidly with the number of copies `n` and the number of outputs `n_O`. As a result, generating the full set can be **time- and memory-intensive**. For this reason, this repository provides **selected effect sets** rather than the full set for all parameter choices.

#### Effects vs. wirings (important distinction)
It is important to distinguish between **effects** and **wirings**:

- Extremal effects \(e_i\) describe possible measurement outcomes \(\{a_i, b_j\}\) that can arise from a protocol.
- The number of **wirings** is **equal** to the number of extremal effects when `n_O = 2`, but is typically **larger** when `n_O > 2` (since multiple distinct wirings can correspond to the same underlying effect structure).
- Not every extremal effect corresponds to a valid wiring. For completeness, our generation step outputs **both wirings and non-wirings**, and the subsequent processing step selects the valid wirings.

#### Required input: extremal points of the non-signalling polytope

To run `gen_wirings`, you must provide the **extremal points of the non-signalling polytope** for the scenario of interest.

This repository currently includes implementations of the PR-box (non-local) extremal points for the following parameter families:

- `n_I = 2`, `n_O ∈ ℕ`
- `n_I ∈ ℕ`, `n_O = 2`
- `n_I = n_O = 3`

If your target scenario is **not** covered by one of the cases above, you will need to compute the corresponding extremal non-signalling points (e.g., the appropriate generalized PR boxes) and provide them as input to `gen_wirings`.


---

## Usage

After installing the requirements and obtaining (or generating) the pickle files, you can run the distillation scripts to:

- load the wiring sets,
- apply them to the chosen distribution,
- evaluate the resulting distilled behavior.

> TODO: Add a minimal working example (exact command(s) to run and a short Python snippet showing how to load and apply the generated wirings).

---

## Notes

- The current implementation focuses on the **bipartite** setting.
- The generator is designed to scale across different values of `n_I`, `n_O`, and `n`, but runtime and memory usage can grow rapidly for larger scenarios.

