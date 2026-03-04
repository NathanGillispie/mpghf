#!/usr/bin/env python

import pyscf, pyscf.scf
import numpy as np
np.set_printoptions(suppress=True, precision=4, linewidth=250)
import ghfmp

mol = pyscf.gto.M(
    atom="O 0 0 0; O 0 0 1.2",
    basis="sto-3g",
    symmetry=True,
    verbose=0
)

mf = pyscf.scf.GHF(mol).run(init_guess='atom')
print(f'pyscf E= {mf.e_tot:.15f}', flush=True)

guess_dm = mf.make_rdm1()
nao = mol.nao

ovlp = mol.intor('int1e_ovlp')
h1e = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
eri = mol.intor('int2e')

solver = ghfmp.Solver(ovlp, h1e, eri)
solver.set_density(np.asarray(guess_dm, dtype=np.complex128))
dm = solver.get_density()
energy = solver.run_scf(50)

dm = solver.get_density()

print("Energy:", energy)
