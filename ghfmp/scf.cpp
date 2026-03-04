#include "scf.hpp"
#include <cstring>

SCFSolver::SCFSolver(int nao,
                     const double* S,
                     const double* Hcore,
                     const double* eri)
    : nao_(nao),
      S_(S, S + nao*nao),
      Hcore_(Hcore, Hcore + nao*nao),
      eri_(eri, eri + nao*nao*nao*nao),
      D_(nao * nao)
{
}

SCFSolver::~SCFSolver() = default;

void SCFSolver::set_density(const double* D_init) {
    for (int i = 0; i < nao_*nao_; i++) {
        mpf_set_d(D_[i].get(), D_init[i]);
    }
}

void SCFSolver::run_scf(int maxiter) {
    // Placeholder: accumulate trace(Hcore * D)
    mpf_set_d(energy_.get(), 0.0);

    for (int i = 0; i < nao_; i++) {
        mpf_t tmp;
        mpf_init(tmp);

        mpf_set_d(tmp, Hcore_[i*nao_ + i]);
        mpf_mul(tmp, tmp, D_[i*nao_ + i].get());
        mpf_add(energy_.get(), energy_.get(), tmp);

        mpf_clear(tmp);
    }
}

double SCFSolver::get_energy() const {
    return mpf_get_d(energy_.get());
}

void SCFSolver::get_density(double* D_out) const {
    for (int i = 0; i < nao_*nao_; i++) {
        D_out[i] = mpf_get_d(D_[i].get());
    }
}
