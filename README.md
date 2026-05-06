# RiemannTheta

A high-performance Python library for the pointwise evaluation of the **Riemann theta function** with rigorous error bounds. The code doesn't require sagemath; it only depends on numpy and scipy, with numba optional for faster evaluation.

This implementation follows the methodology described in:
> **Computing Riemann Theta Functions**  
> *Bernard Deconinck, Matthias Heil, Alexander Bobenko, Mark van Hoeij, and Marcus Schmies*

## Features

*   **Fast Pointwise Evaluation:** Efficiently handles high-dimensional lattices ($g > 10$).
*   **Rigorous Error Bounds:** Implements the Deconinck-Heil-Bobenko-van Hoeij-Schmies pointwise truncation strategy.
*   **Numba Accelerated:** Direct Fincke-Pohst ellipsoid enumeration using JIT-compiled kernels (optional).
*   **Batch Evaluation:** Vectorized evaluation of theta terms to minimize Python overhead.
*   **Pre-computation:** Use the `RiemannThetaEvaluator` class to cache Cholesky factors and radii for multiple evaluations on the same Riemann matrix.

---

## Installation
```bash
# Basic installation (NumPy & SciPy)
pip install .

# Recommended: Installation with Numba acceleration
pip install ".[accelerated]"
```

---

## Mathematical Context

The Riemann theta function is defined as:

$$\theta(z, \Omega) = \sum_{n \in \mathbb{Z}^g} e^{\pi i n^T \Omega n + 2\pi i n^T z}$$

where $z \in \mathbb{C}^g$ and $\Omega \in \mathbb{H}_g$ (the Siegel upper half-space of symmetric matrices with positive-definite imaginary part).

This module factors out the exponential growth, chooses an ellipsoid radius $R$ based on the incomplete-gamma tail estimate, and enumerates the integer points $n$ within the shifted ellipsoid.

---

## API

### `riemann_theta(z, Omega, epsilon=1e-12, ...)`
The high-level convenience function for a single evaluation.
*   **`z`**: (ArrayLike) Complex vector of length $g$.
*   **`Omega`**: (ArrayLike) $g \times g$ Riemann matrix.
*   **`epsilon`**: Requested absolute precision.
*   **`error_mode`**: `"rigorous"` (strictly follows the paper's bound) or `"fill"` (uses an ellipsoid fill-factor estimate, often fewer terms).

### `RiemannThetaEvaluator(Omega, epsilon, ...)`
A class for high-performance reuse. If you are evaluating $\theta(z, \Omega)$ for many different $z$ values but the same $\Omega$, this class caches the Cholesky decomposition of $Im(\Omega)$.

### `ThetaInfo`
A dataclass returned when `return_info=True`. It contains diagnostic data:
*   `terms`: Number of points enumerated in the lattice.
*   `radius_R`: The radius of the ellipsoid calculated to satisfy $\epsilon$.
*   `growth_exponent`: The factor used to scale the result to avoid numerical overflow.

---

## Examples

### 1. Basic Evaluation
```python
import numpy as np
from riemanntheta import riemann_theta

# Define a genus-2 Riemann matrix and argument vector
Omega = np.array([[1.5j, 0.2j], [0.2j, 1.2j]])
z = np.array([0.5, 0.1])

val = riemann_theta(z, Omega, epsilon=1e-10)
print(f"Theta value: {val}")
```

### 2. Efficient Re-use (The Evaluator)
If you are sweeping over a parameter space of $z$:
```python
from riemanntheta import RiemannThetaEvaluator

evaluator = RiemannThetaEvaluator(Omega, epsilon=1e-12)

results = []
for x in np.linspace(0, 1, 100):
    z = np.array([x, 0.0])
    val = evaluator.theta(z)
    results.append(val)
```

### 3. Inspecting Convergence
```python
val, info = riemann_theta(z, Omega, return_info=True)
print(f"Computed using {info.terms} terms.")
print(f"Ellipsoid radius: {info.radius_R:.4f}")
```

---

## Development

### Running Tests
This project uses `pytest` for validation against naive implementations and paper benchmarks:
```bash
pytest tests/
```

### Benchmarking
To compare the vectorized NumPy implementation against the Numba-accelerated version:
```bash
python benchmarks/benchmark_theta.py
```
