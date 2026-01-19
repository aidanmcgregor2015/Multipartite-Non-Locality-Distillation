# Multipartite Non-Locality Distillation

This repository contains code for **bipartite non-locality distillation**. It provides a small library to **generate and apply wirings** for distillation procedures defined by:

- `n_I`: number of inputs  
- `n_O`: number of outputs  
- `n`: number of copies of a given bipartite distribution

The goal is to generate the relevant wiring sets for a chosen scenario and use them to test distillation protocols on target distributions.

---

## Requirements

Install the following Python packages:

- **Numba** — see documentation: [numba.readthedocs.io](https://numba.readthedocs.io/en/stable/user/installing.html)  
- **NumPy** — see documentation: [numpy.org](https://numpy.org/install/)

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
To generate the wirings, you must first generate the extremal effects using `gen_wirings`.

For extremal effect generation, this implementation follows the methods described in:  
G. Eftaxias, M. Weilenmann, and R. Colbeck, *Multi-system measurements in generalized probabilistic theories and their role in information processing* (arXiv:2209.04474).  
Direct link: [arXiv:2209.04474 (PDF)](https://arxiv.org/pdf/2209.04474)

**Scaling note:** the number of effects grows **exponentially** with the number of copies and (especially) the number of outputs. Because of this, generating the full set can be both **time- and memory-intensive**.

For this reason, we only provide selected effect sets (as used in the paper) rather than the full set for all parameter choices.

### 2) Compute optimal wirings
After effects are generated, the optimization step used to search for optimal wirings is **\(O(N^3)\)** in the bipartite case, where `N` is the number of candidate wirings.

As a reference point:
- For the **3-copy** case, `N = 26,838` wirings  
- Typical runtime is **~1 day** (hardware dependent)

If you are interested in larger scenarios (with many more wirings), you will likely need to:
- **filter** the wiring set before optimization, or
- restrict attention to a subset of effects/wirings relevant to your task.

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

