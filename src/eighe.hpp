#ifndef EIGHE_HPP
#define EIGHE_HPP

#include "types.hpp"

// Hermitian eigenvalue decomposition via cyclic Jacobi rotations.
// A (n×n Hermitian) is destroyed. W[0..n-1] receives eigenvalues in
// ascending order. V[n×n] receives the corresponding eigenvectors as columns.
void eighe(int n, Complex* A, Complex* W, Complex* V);

#endif
