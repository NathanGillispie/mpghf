# Multiple-Precision GHF

This project provides a way to run multiple precision calculations (default is 256bit)
for the generalized Hartree-Fock procedure.

The main interface is the SCFSolver class written in CPython (C++). See `main.py`
for how it is used. In it you will find an example calculation. You pass in the integrals
and some more info and they are converted to GMP versions and used in the SCF procedure.

## Requirements

### Python dependencies

- Python 3.9 or newer
- NumPy
- SciPy
- PySCF
- pytest (optional)

### Native dependencies

Building the extension also requires:

- A C++ compiler with C++17 support
- OpenMP
- GMP development headers and libraries
- `make`

On Ubuntu or Debian, install the native dependencies with:

```bash
sudo apt-get install g++ libgmp-dev make
```

Alternatively, GMP can be installed with conda:

```bash
conda install -c conda-forge gmp
```

The GMP development files are required when compiling the C++ extension; they
cannot be installed by pip through `pyproject.toml`.

## Building + Testing

Install the Python dependencies from the repository root:

```bash
python -m pip install .
```

Build the native extension by running `make` in the root directory:

```bash
make
```

Tests can be run with:

```bash
python -m pytest
```

They include tests for the custom eigenvalue solver,
building of the fock matrix, ERI tensor contractions, etc.

## TODO
 - [ ] DIIS
 - [ ] Add nuclear repulsion to energy

