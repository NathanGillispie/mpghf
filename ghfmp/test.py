#!/usr/bin/env python

import pyscf, pyscf.scf
import numpy as np
np.set_printoptions(suppress=True, precision=5, linewidth=210)
import ghfmp

# Construct the PySCF Mole object for ints
mol = pyscf.gto.M(
    atom="O 0 0 0; O 0 0 1.2",
    basis="sto-3g",
    symmetry=True,
    verbose=0
)

# Then compute the SAD-like guess density matrix
mf = pyscf.scf.GHF(mol).run(init_guess='atom')
print(f'pyscf E= {mf.e_tot:.15f}', flush=True)

guess_dm = mf.make_rdm1()
nao = guess_dm.shape[0] // 2
assert nao == mol.nao

ovlp = mol.intor('int1e_ovlp')
h1e = mf.get_hcore(mol)
eri = mol.intor('int2e')

solver = ghfmp.Solver(ovlp, h1e, eri)
solver.set_density(guess_dm[:nao,:nao])
dm = solver.get_density()
print("Density:\n", dm)
energy = solver.run_scf(50)

# get density
dm = solver.get_density()

print("Energy:", energy)
print("Density:\n", dm)
