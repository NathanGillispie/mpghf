#!/usr/bin/env python

import pyscf, pyscf.scf
import numpy as np
np.set_printoptions(suppress=True, precision=4, linewidth=250)
import ghfmp

mol = pyscf.gto.M(
    atom="O 0 0 0; O 0 0 1.2",
    basis="cc-pvdz",
    symmetry=True,
    verbose=0
)

mf = pyscf.scf.GHF(mol).run(init_guess='atom')
print(f'pyscf E= {mf.energy_elec()[0]:.15f}', flush=True)

guess_dm = mf.make_rdm1()
nao = mol.nao
nelec = mol.nelec[0] + mol.nelec[1]

ovlp = mol.intor('int1e_ovlp')
h1e = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
eri = mol.intor('int2e')

solver = ghfmp.Solver(nelec, ovlp, h1e, eri)
solver.set_density(np.asarray(guess_dm, dtype=np.complex128))

energy = solver.run_scf(10)

print("Energy:", energy)
