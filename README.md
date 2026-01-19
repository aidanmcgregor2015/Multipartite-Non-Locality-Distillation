# Multipartite Non-Locality Distillation

This repository provides code for **bipartite non-locality distillation**. It includes a small library to **generate and use wirings** for distillation procedures with:

- `n_I` inputs
- `n_O` outputs
- `n` copies of a given bipartite distribution

You can generate the required wiring sets for the scenarios above and use them in your own distillation workflows.

## Requirements

Install the following Python packages:

- **Numba**: https://numba.readthedocs.io/en/stable/user/installing.html  
- **NumPy**: https://numpy.org/install/

## Precomputed wiring sets (pickle files)

You can either:
1. **Run the code** to generate the wiring sets for your scenario (saved as `.pkl` files), or  
2. **Download precomputed pickles** (when available) from this repository.

Planned / included scenarios:
- **2 inputs, 2 outputs, 3 copies**
- **2 inputs, 3 outputs, 2 copies → distilled to 2 inputs, 2 outputs**
- **2 inputs, 3 outputs, 2 copies**

> TODO: Add the corresponding `.pkl` files to the repository and link them here.

## Usage

After installing the requirements and obtaining (or generating) the pickle files, you can run the distillation scripts to:
- load the wiring sets,
- apply them to the chosen distribution,
- and evaluate the resulting distilled behavior.

> TODO: Add a short example showing the exact command(s) to run and a minimal Python snippet demonstrating loading and using the generated wirings.

## Notes

- The current implementation focuses on the **bipartite** setting.
- The generator is designed to scale across different values of `n_I`, `n_O`, and `n`, but runtime and memory usage may grow quickly for larger scenarios.



