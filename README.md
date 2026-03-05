# Multiple-Precision GHF

This project provides a way to run multiple precision calculations (default is 256bit)
for the generalized Hartree-Fock procedure.

The main interface is the SCFSolver class written in CPython (C++). See `main.py`
for how it is used. In it you will find an example calculation. You pass in the integrals
and some more info and they are converted to GMP versions and used in the SCF procedure.

## Requirements
 - PySCF
 - C++ compiler with c++17 support
 - OpenMP
 - GMP
 - pytest (optional)

## Building + Testing

Build the project by running `make` in the root directory.

Tests can be run with `pytest`. They include tests for the custom eigenvalue solver,
building of the fock matrix, eri tensor contractions, etc.

## TODO
 - [ ] DIIS
 - [ ] Add nuclear repulsion to energy

