import numpy as np
import ghfmp
import pytest


def random_hermitian(n, rng):
    A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    return (A + A.conj().T) / 2


@pytest.mark.parametrize("n", [2, 5, 15, 30])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_eighe_random(n, seed):
    rng = np.random.default_rng(seed)
    A = random_hermitian(n, rng)

    W, V = ghfmp.eighe(A)
    W = W.real

    # V^H A V = diag(W)
    reconstructed = V.conj().T @ A @ V
    assert np.allclose(reconstructed, np.diag(W), atol=1e-10), \
        f"V^H A V != diag(W), max err {np.max(np.abs(reconstructed - np.diag(W)))}"

    # V^H V = I  (unitarity)
    assert np.allclose(V.conj().T @ V, np.eye(n), atol=1e-10), \
        f"V not unitary, max err {np.max(np.abs(V.conj().T @ V - np.eye(n)))}"

    # eigenvalues match numpy
    W_ref = np.linalg.eigvalsh(A)
    assert np.allclose(np.sort(W), np.sort(W_ref), atol=1e-10), \
        f"eigenvalues differ, max err {np.max(np.abs(np.sort(W) - np.sort(W_ref)))}"
