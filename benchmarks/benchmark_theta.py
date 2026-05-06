"""Small benchmark for riemann_theta_fast.py.
"""
import time
import numpy as np
from typing import Optional
from riemanntheta import riemann_theta, riemann_theta_naive

def make_riemann_matrix(g, seed=0, min_imag=0.9):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(g, g))
    Y = A @ A.T / g + min_imag * np.eye(g)
    B = rng.normal(scale=0.15, size=(g, g))
    X = 0.5 * (B + B.T)
    z = rng.normal(scale=0.25, size=g) + 1j * rng.normal(scale=0.2, size=g)
    return z, X + 1j * Y

def timed(label, fn, ref_value=None):
    """Times a function and optionally compares it against a reference value."""
    t0 = time.perf_counter()
    result = fn()
    dt = time.perf_counter() - t0
    
    # Unpack based on return type (Fast returns (val, info), Naive returns val)
    if isinstance(result, tuple):
        value, info = result
        terms = info.terms
    else:
        value = result
        terms = -1  # Not tracked for naive unless instrumented

    # Calculate error if reference is provided
    err_str = ""
    if ref_value is not None:
        error = abs(value - ref_value)
        err_str = f" err={error:.2e}"

    term_str = f"{terms:10d}" if terms >= 0 else "       N/A"
    print(f"{label:24s} {dt:9.4f}s  terms={term_str}  value={value.real:+.8e}{value.imag:+.8e}j{err_str}")
    return value

if __name__ == "__main__":
    # Benchmark parameters
    NAIVE_MAX_TERMS = 50_000 
    NAIVE_SQ_NORM = 40
    
    # Trigger numba compilation
    z, Omega = make_riemann_matrix(4, seed=999)
    try:
        riemann_theta(z, Omega, epsilon=1e-4, use_numba=True, return_info=True)
    except Exception:
        pass

    for g in (4, 8, 12):
        z, Omega = make_riemann_matrix(g, seed=0)
        print(f"\n--- Dimension g={g} ---")
        
        # 1. Establish reference (Gold Standard)
        ref_val = timed(
            "fill, auto (Ref)",
            lambda: riemann_theta(z, Omega, epsilon=1e-11, error_mode="fill", return_info=True)
        )

        # 2. Benchmark Numba
        timed(
            "fill, numba",
            lambda: riemann_theta(z, Omega, epsilon=1e-11, error_mode="fill", return_info=True, use_numba=True),
            ref_value=ref_val
        )

        # 3. Benchmark Rigorous (for smaller g)
        if g <= 8:
            timed(
                "rigorous, auto",
                lambda: riemann_theta(z, Omega, epsilon=1e-11, error_mode="rigorous", return_info=True),
                ref_value=ref_val
            )

        # 4. Benchmark Naive Comparison
        # We cap the naive method so it doesn't hang the benchmark on higher dimensions
        timed(
            f"naive (max_n={NAIVE_MAX_TERMS})",
            lambda: riemann_theta_naive(z, Omega, max_sq_norm=NAIVE_SQ_NORM, max_n_terms=NAIVE_MAX_TERMS),
            ref_value=ref_val
        )

