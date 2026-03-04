#!/usr/bin/env python
"""
Script to perform GHF from PySCF guesses/ints in **Arbitrary Precision**
"""

import pyscf, pyscf.scf
import sympy
from sympy import Rational, I

from sympy.matrices import Matrix, eye, zeros, diag
import numpy as np
np.set_printoptions(suppress=True, precision=5, linewidth=210)

# Construct the PySCF Mole object for ints
mol = pyscf.gto.M(
    atom="O 0 0 0; O 0 0 1.2",
    basis="sto-3g",
    symmetry=True,
    verbose=0
)

# Then compute the SAD-like guess density matrix
mf = pyscf.scf.GHF(mol).run(init_guess='atom')

# guess_dm = mf.get_init_guess(mol, '1e', s1e=mf.get_ovlp()).astype(complex)
# mf.kernel(guess_dm)

# stable = False
# while not stable:
#     mo_coeff, stable = mf.stability(return_status=True, tol=1e-8)
#     dm = mf.make_rdm1(mo_coeff=mo_coeff)
#     mf.kernel(dm)

guess_dm = mf.make_rdm1()
nmo = guess_dm.shape[0] // 2

# Compute PySCF energy
h1e = mf.get_hcore(mol)
vhf = mf.get_veff(mol, guess_dm)
pyscf_e_tot = mf.energy_tot(guess_dm, h1e, vhf)
print(f'pyscf E= {pyscf_e_tot:.15f}', flush=True)

"""
NOTE: we will mostly be taking advantage of Numpy syntax, therefore most data
types will be Numpy arrays with dtype=mp.mpc. Ocassionally (e.g. eigenvalue problem,
computing orthogonalization matrix), we will need to convert to mp.matrix types
then back to Numpy.

mp.matrix will deduce type (float vs. complex) from magnitude of imag.
"""

# Utility functions for mp.matrix types
def complex2mpc(nparray):
    """Converts a Numpy tensor to type mp.mpc (assuming a conversion exists)"""
    return np.frompyfunc(Rational, 1, 1)(nparray)

def mpc2complex(nparray):
    """Converts a Numpy tensor of type mp.mpc to Complex"""
    return np.asarray(nparray, dtype=complex)

def np2matrix(nparray):
    """Converts Numpy matrix to mpc matrix"""
    assert len(nparray.shape) == 2
    return Matrix(nparray.tolist())

def matrix2np(mpmatrix, complex=True):
    """Converts mpc matrix to Numpy matrix"""
    assert type(mpmatrix)==Matrix
    tmp = np.array(mpmatrix.tolist())
    if complex:
        tmp = complex2mpc(tmp)
    return tmp

def print_mpmatrix(mpmatrix, n=5, **kwargs):
    assert type(mpmatrix) == Matrix
    s = ""
    for i in range(mpmatrix.rows):
        p = "["
        for j in range(mpmatrix.cols):
            p += f"{mpmatrix[i,j].evalf()}, "
        s += p + "\b\b]\n"
    print(s)


def compute_orthogonalization(mf):
    """S^{-1/2} as np.array((nmo, nmo), dtype=mp.mpf)"""
    s1e = complex2mpc(mf.get_ovlp())
    smat = np2matrix(s1e)
    shalf = smat**(Rational('-1/2'))
    return matrix2np(shalf, complex=False)

def make_rdm1(mol, mo_coeff):
    nocc = mol.nelec[0] + mol.nelec[1] # Alpha + Beta electrons
    cocc = mo_coeff[:,:nocc]
    return cocc@(cocc.conj().T)

def get_jk(dm):
    daa = dm[:nmo, :nmo]
    dbb = dm[nmo:, nmo:]
    dab = dm[:nmo, nmo:]
    #dba == dab.conj().T

    jk = np.zeros(dm.shape, dtype=object)
    jk[:nmo,:nmo] += np.einsum('ls,mnls->mn',daa+dbb,eri) - np.einsum('ls,msln->mn',daa,eri)
    jk[nmo:,nmo:] += np.einsum('ls,mnls->mn',dbb+daa,eri) - np.einsum('ls,msln->mn',dbb,eri)
    jk[:nmo,nmo:] += -np.einsum('ls,msln->mn',dab,eri)
    jk[nmo:,:nmo] += jk[:nmo,nmo:].conj().T
    return jk

def get_fock(jk_):
    """ H + J - K """
    return h1e + jk_

def energy_tot(dm, h1e, jk_):
    e_nuc  = mf.energy_nuc()
    e_elec = np.einsum('ij,ji->',h1e+Rational('1/2')*jk_,dm)
    e_elec = getattr(e_elec, 'real', e_elec)
    return e_nuc + e_elec

# def ansi_e(last_e, e, d=mp.dps):
#     if (mp.sign(last_e) != mp.sign(e)):
#         return str(e)
#     lef = mp.frac(last_e)
#     ef = mp.frac(e)
#     num_same_decimals = int(mp.floor(-mp.log10(mp.fabs(lef - ef))))
#
#     integer, frac = str(e).split('.')
#     frac = frac[:d] # limit to d digits
#     if (num_same_decimals >= len(frac)):
#         num_same_decimals = len(frac)
#
#     return integer + '.\033[42m' + frac[:num_same_decimals] + '\033[0m' + frac[num_same_decimals:]


# Get core Hamiltonian, overlap, ERI
h1e = complex2mpc(mf.get_hcore())
eri  = complex2mpc(mol.intor('int2e'))
dm = complex2mpc(guess_dm)


# Compute my energy
jk_ = get_jk(dm)
assert np.allclose(jk_, vhf)
e_tot = energy_tot(dm, h1e, jk_)
print(f'   my E= {e_tot.evalf()}')
assert np.allclose(e_tot, pyscf_e_tot)

nocc = mol.nelec[0] + mol.nelec[1] # Alpha + Beta electrons
iter = 0
converged = False
while (not converged) and (iter < 10000):
    iter += 1

    jk_ = get_jk(dm)
    fock_ = get_fock(jk_)
    breakpoint()
    shalf = compute_orthogonalization(mf)
    f_orth = shalf.T @ fock_ @ shalf
    breakpoint()
    mo_energy, mo_coeff = mp.eighe(np2matrix(f_orth))
    mo_energy = matrix2np(mo_energy, complex=False).transpose()[0]
    mo_coeff = shalf@matrix2np(mo_coeff)

    dm = make_rdm1(mol, mo_coeff)

    last_e = e_tot
    e_tot = energy_tot(dm, h1e, jk_)
    converged = (mp.fabs(last_e - e_tot) < mp.power(10,3-mp.dps))

    s2, s = pyscf.scf.ghf.spin_square(mpc2complex(mo_coeff)[:,:nocc], s=mf.get_ovlp())

    # e_str = ansi_e(last_e, e_tot)
    print(f' iter {iter:3g}  S^2 = {s2:.7f}, 2S+1 = {s:.7f}   E: {e_tot.evalf()}')

