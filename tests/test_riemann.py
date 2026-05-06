
import pytest
import numpy as np
from riemanntheta import RiemannThetaEvaluator, riemann_theta, riemann_theta_naive

def make_riemann_matrix(rng, g, min_imag=0.9):
    A = rng.normal(size=(g, g))
    Y = A @ A.T / g + min_imag * np.eye(g)
    B = rng.normal(scale=0.15, size=(g, g))
    X = 0.5 * (B + B.T)
    return X + 1j * Y

def test_prompt_example():
    Omega = np.array([[1.0j, 0.2 + 0.1j], [0.2 + 0.1j, 1.5j]])
    z = np.array([0.5, 0.25j])
    fast, info = riemann_theta(z, Omega, epsilon=1e-12, return_info=True)
    naive = riemann_theta_naive(z, Omega, max_sq_norm=60)
    np.testing.assert_allclose(fast, naive, atol=1e-13)
    assert info.terms < 100


def test_paper_g2_count_and_value():
    g = 2
    Omega = 1j * np.eye(g) - 0.5 * (np.ones((g, g)) - np.eye(g))
    ev = RiemannThetaEvaluator(Omega, epsilon=1e-10, error_mode="rigorous")
    value, info = ev.theta(np.zeros(g), return_info=True)
    
    # Use numpy's testing for cleaner assertions
    np.testing.assert_allclose(value, 1.1654010571620699 + 0j, atol=1e-13)
    assert info.terms == 37

@pytest.mark.parametrize("g", [1, 2, 3])
def test_random_fast_vs_naive(g):
    rng = np.random.default_rng(1234)
    for k in range(3):
        Omega = make_riemann_matrix(rng, g, min_imag=1.1)
        z = rng.normal(scale=0.25, size=g) + 1j * rng.normal(scale=0.2, size=g)
        fast = riemann_theta(z, Omega, epsilon=1e-12)
        naive = riemann_theta_naive(z, Omega, max_sq_norm=45)
        np.testing.assert_allclose(fast, naive, atol=5e-12)

@pytest.mark.parametrize("y", [8.0, 10.0, -10.5])
def test_large_imaginary_argument_rewrite(y):
    # Direct summation ordered by ||n|| is intentionally bad here; it must
    # march out to n near -Im(z), while the rewritten method immediately centers
    # the ellipsoid at the dominant terms.
    Omega = np.array([[1j]])
    z = np.array([1j * y])
    fast, info = riemann_theta(z, Omega, epsilon=1e-13, return_info=True)
    naive = riemann_theta_naive(z, Omega, max_sq_norm=200)
    np.testing.assert_allclose(fast, naive, atol=2e-13)
    assert info.terms <= 9


def test_half_integer_shift_boundary():
    Omega = np.array([[1j]])
    z = np.array([0.25 + 0.5j])  # Y^{-1} Im(z) is exactly half-integer.
    fast = riemann_theta(z, Omega, epsilon=1e-13)
    naive = riemann_theta_naive(z, Omega, max_sq_norm=80)
    np.testing.assert_allclose(fast, naive, atol=1e-13)


def test_correlated_ill_conditioned_imaginary_part():
    Y = np.array([[1.0, 0.92, 0.65], [0.92, 1.3, 0.7], [0.65, 0.7, 1.1]])
    # Make Y safely positive definite but highly correlated.
    eigmin = np.min(np.linalg.eigvalsh(Y))
    if eigmin <= 0:
        Y += (abs(eigmin) + 0.1) * np.eye(3)
    X = np.array([[0.0, 0.17, -0.11], [0.17, 0.03, 0.07], [-0.11, 0.07, -0.02]])
    Omega = X + 1j * Y
    z = np.array([0.1 + 0.2j, -0.3 + 0.15j, 0.2 - 0.1j])
    fast = riemann_theta(z, Omega, epsilon=1e-11)
    naive = riemann_theta_naive(z, Omega, max_sq_norm=70)
    np.testing.assert_allclose(fast, naive, atol=2e-10)


def test_fill_factor_mode_is_consistent():
    Omega = np.array(
        [[1.0j, 0.2 + 0.1j], [0.2 + 0.1j, 1.5j]], dtype=complex
    )
    z = np.array([0.5, 0.25j])
    rigorous, rinfo = riemann_theta(z, Omega, epsilon=1e-10, error_mode="rigorous", return_info=True)
    fill, finfo = riemann_theta(z, Omega, epsilon=1e-10, error_mode="fill", return_info=True)
    naive = riemann_theta_naive(z, Omega, max_sq_norm=60)
    np.testing.assert_allclose(rigorous, naive, atol=1e-12)
    # Fill mode is an estimate, not the rigorous bound, but should agree here.
    np.testing.assert_allclose(fill, naive, atol=1e-10)
    assert finfo.terms <= rinfo.terms


def test_numba_matches_vectorized_if_available():
    import riemanntheta.core as rt
    if not rt._NUMBA_AVAILABLE:
        return
    rng = np.random.default_rng(2025)
    g = 8
    Omega = make_riemann_matrix(rng, g, min_imag=1.0)
    z = rng.normal(scale=0.2, size=g) + 1j * rng.normal(scale=0.15, size=g)
    v_vec, info_vec = riemann_theta(
        z, Omega, epsilon=1e-7, error_mode="fill", return_info=True, use_numba=False
    )
    v_nb, info_nb = riemann_theta(
        z, Omega, epsilon=1e-7, error_mode="fill", return_info=True, use_numba=True
    )
    assert info_vec.terms == info_nb.terms
    np.testing.assert_allclose(v_nb, v_vec, atol=1e-12)