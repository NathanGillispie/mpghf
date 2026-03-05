#!/usr/bin/env python
"""
Tests implementation of compute_JK
"""

import pyscf, pyscf.scf
import numpy as np
np.set_printoptions(suppress=True, precision=10, linewidth=200)
import ghfmp
import pytest

from scipy.linalg import block_diag

@pytest.mark.parametrize("atom", ['O 0 0 0; O 0 0 1.2', 'H 0 0 0; H 0 0 .1'])
@pytest.mark.parametrize("basis", ['sto-3g', '6-31g*'])
def test_jk(atom, basis):
    mol= pyscf.gto.M(atom=atom, basis=basis, verbose=0)
    mf = pyscf.scf.GHF(mol).run()
    dm = mf.make_rdm1()

    jk = mf.get_veff(mol, dm)

    nelec = mol.nelec[0] + mol.nelec[1]
    ovlp = mol.intor('int1e_ovlp')
    h1e = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
    eri = mol.intor('int2e')

    solver = ghfmp.Solver(nelec, ovlp, h1e, eri)
    solver.set_density(np.asarray(dm, dtype=np.complex128))
    solver.compute_JK()
    solver.compute_F()

    F_ = block_diag(h1e, h1e) + jk
    X_ = solver.get_X()
    X_ = block_diag(X_, X_)

    F_ = X_.T @ F_ @ X_

    F_cpp = solver.get_F()

    assert np.allclose(F_, F_cpp)

