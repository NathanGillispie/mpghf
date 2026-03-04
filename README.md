# Arbitrary-Precision GHF

This project should provide a wrapper to PySCF (to get the initial guess and integrals)
then run an arbitrary precision calculation to determine the SCF solution at any number of
digits accuracy.

The main interface should be the mole object. This project will take it and convert
all necessary integrals to MPMath versions. It will then run the SCF itself performing
all diagonalizations here.

**TODO:**
 - [ ] Converge the energy to arbitrary precision.
