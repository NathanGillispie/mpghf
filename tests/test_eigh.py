#!/usr/bin/env python
"""
Tests implementation of eigh by passing in a bunch of random matrices
"""

import numpy as np, scipy.linalg, pyscf
np.set_printoptions(suppress=True, precision=10, linewidth=200)
import ghfmp
import pytest

@pytest.mark.parametrize("atom", ['O 0 0 0; O 0 0 1.2', 'H 0 0 0; H 0 0 .1'])
@pytest.mark.parametrize("basis", ['sto-3g', '6-31g*'])
def test_eigh(atom, basis):
    mol = pyscf.gto.M(atom=atom, basis=basis, verbose=0)
    ovlp = mol.intor('int1e_ovlp')
    h1e = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
    eri = mol.intor('int2e')
    nelec = mol.nelec[0] + mol.nelec[1]

    solver = ghfmp.Solver(nelec, ovlp, h1e, eri)
    X = solver.get_X().real

    X_ref = scipy.linalg.fractional_matrix_power(ovlp, -0.5)

    # eigenvectors may differ in sign, so compare X @ X vs X_ref @ X_ref
    # S^{-1/2} @ S^{-1/2} = S^{-1}
    sinv_ours = X @ X
    sinv_ref  = X_ref @ X_ref


    # max |X X - Xref Xref|
    assert np.max(np.abs(sinv_ours - sinv_ref)) < 5e-10
    # max |X^T S X - I|
    assert np.max(np.abs(X.T @ ovlp @ X - np.eye(mol.nao))) < 5e-10

