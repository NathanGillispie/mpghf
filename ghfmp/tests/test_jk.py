#!/usr/bin/env python
"""
Tests implementation of compute_JK
"""

import pyscf, pyscf.scf
import numpy as np
np.set_printoptions(suppress=True, precision=10, linewidth=200)
import ghfmp
import pytest

@pytest.mark.parametrize("atom", ['O 0 0 0; O 0 0 1.2', 'H 0 0 0; H 0 0 .1'])
@pytest.mark.parametrize("basis", ['sto-3g', '6-31g*'])
def test_jk(atom, basis):
    mol = pyscf.gto.M(atom=atom, basis=basis, verbose=0)
    ovlp = mol.intor('int1e_ovlp')
    h1e = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
    eri = mol.intor('int2e')
    nelec = mol.nelec[0] + mol.nelec[1]

    nao = mol.nao

    guess_dm = pyscf.scf.GHF(mol).get_init_guess(key='1e')
    # pert = np.random.random(guess_dm.shape)*.05
    # guess_dm += (pert+pert.T)

    daa = guess_dm[:nao, :nao]
    dbb = guess_dm[nao:, nao:]
    dab = guess_dm[:nao, nao:]
    jk = np.zeros(guess_dm.shape, dtype=float)
    jk[:nao,:nao] += np.einsum('ls,mnls->mn',daa+dbb,eri) - np.einsum('ls,msln->mn',daa,eri)
    jk[nao:,nao:] += np.einsum('ls,mnls->mn',dbb+daa,eri) - np.einsum('ls,msln->mn',dbb,eri)
    jk[:nao,nao:] += -np.einsum('ls,msln->mn',dab,eri)
    jk[nao:,:nao] += jk[:nao,nao:].conj().T

    solver = ghfmp.Solver(nelec, ovlp, h1e, eri)
    solver.set_density(np.asarray(guess_dm, dtype=np.complex128))
    solver.compute_JK()
    jk_cpp = solver.get_JK().real

    assert np.allclose(jk, jk_cpp)
