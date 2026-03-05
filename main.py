#!/usr/bin/env python

import pyscf, pyscf.scf
import numpy as np
np.set_printoptions(suppress=True, precision=4, linewidth=250)
import ghfmp
from scipy.linalg import block_diag

mol = pyscf.gto.M(
    atom="O 0 0 0; O 0 0 1.2",
    basis="cc-pvdz",
    symmetry=True,
    verbose=0
)

ovlp = mol.intor('int1e_ovlp')
h1e = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
eri = mol.intor('int2e')

hcore = block_diag(h1e,h1e)

mf = pyscf.scf.GHF(mol).run(init_guess='atom')
dm = mf.make_rdm1()

e_core = np.einsum('ij,ji->',hcore,dm)
e_core, e_2el = mf.energy_elec()
print(f'pyscf Etot= {e_core:.15f}   Ejk= {e_2el:.15f}', flush=True)

nao = mol.nao
nelec = mol.nelec[0] + mol.nelec[1]

solver = ghfmp.Solver(nelec, ovlp, h1e, eri, conv_tol=1e-20)
solver.set_density(np.asarray(dm, dtype=np.complex128))

energy = solver.run_scf(100)

print("Energy:", energy)
