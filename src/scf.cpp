#include "scf.hpp"
#include "eighe.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

volatile sig_atomic_t g_interrupt = 0;

SCFSolver::SCFSolver(int nao, int nelec,
                     const double* S,
                     const double* Hcore,
                     const double* eri,
                     double conv_tol)
    : nao_(nao),
      nelec_(nelec),
      conv_tol_(conv_tol),
      S_(nao * nao),
      Hcore_(4 * nao * nao),
      eri_(nao * nao * nao * nao),
      D_(4 * nao * nao),
      F_(4 * nao * nao),
      X_(nao * nao),
      X2_(4 * nao * nao)
{
    for (int i = 0; i < nao * nao; i++)
        S_[i].set_d(S[i]);
    for (int i = 0; i < nao; i++) {
        for (int j = 0; j < nao; j++) {
            Hcore_[i*2*nao+j].set_d(Hcore[i*nao+j]);
            Hcore_[nao*nao*2 + nao + i*2*nao+j].set_d(Hcore[i*nao+j]);
        }
    }
    for (int i = 0; i < nao * nao * nao * nao; i++)
        eri_[i].set_d(eri[i]);

    compute_X();
}

SCFSolver::~SCFSolver() = default;

void SCFSolver::compute_F() {
    const int dim = 2*nao_;

    std::vector<Complex> F_tmp(dim * dim);

    for (int i = 0; i < dim*dim; i++) {
        F_[i].copy_from(JK_[i]);
        F_[i] += Hcore_[i];
    }

    for (int i = 0; i < dim; i++) {
        for (int nu = 0; nu < dim; nu++) {
            for (int mu = 0; mu < dim; mu++) {
                F_tmp[i*dim+nu] += X2_[mu*dim+i]*F_[mu*dim+nu];
            }
        }
    }

    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            F_[i*dim+j].set_d(0.0);
            for (int nu = 0; nu < dim; nu++) {
                F_[i*dim+j] += X2_[nu*dim+j]*F_tmp[i*dim+nu];
            }
        }
    }
}

void SCFSolver::compute_energy() {
    energy_.set_d(0.0);

    const int dim = 2*nao_;

    Complex half;
    half.set_d(0.5);

    for (int mu = 0; mu < dim; mu++) {
        for (int nu = 0; nu < dim; nu++) {
            energy_ += half * (JK_[nu*dim+mu]*D_[mu*dim+nu]);
        }
    }

    for (int mu = 0; mu < dim; mu++) {
        for (int nu = 0; nu < dim; nu++) {
            Complex h = Hcore_[nu*dim + mu].conj();
            energy_ += h * D_[mu*dim + nu];
        }
    }
}

static void print_ansi_energy(const mpf_t last_e, const mpf_t cur_e) {
    int digits = (int)(mpf_get_default_prec() * 0.30103);

    char *cur_buf = nullptr, *last_buf = nullptr;
    gmp_asprintf(&cur_buf, "%.*Ff", digits, cur_e);
    gmp_asprintf(&last_buf, "%.*Ff", digits, last_e);
    std::string cur(cur_buf), last(last_buf);
    free(cur_buf);
    free(last_buf);

    auto dot = cur.find('.');
    if (dot == std::string::npos || mpf_sgn(last_e) != mpf_sgn(cur_e)) {
        printf("    Etot: %s\n", cur.c_str());
        return;
    }

    size_t match_end = 0;
    for (size_t i = 0; i < std::min(cur.size(), last.size()); i++) {
        if (cur[i] != last[i]) break;
        match_end = i + 1;
    }

    size_t frac_start = dot + 1;
    size_t num_same = (match_end > frac_start) ? match_end - frac_start : 0;
    size_t frac_len = cur.size() - frac_start;
    if (num_same > frac_len) num_same = frac_len;

    printf("    Etot: %s.\033[42m%.*s\033[0m%s\n",
           cur.substr(0, dot).c_str(),
           (int)num_same, cur.c_str() + frac_start,
           cur.c_str() + frac_start + num_same);
}

void SCFSolver::run_scf(int maxiter) {
    Real energy_last;

    const int dim = 2*nao_;
    std::vector<Complex> evals(dim);
    std::vector<Complex> evecs(dim*dim);
    std::vector<Complex> C_(dim*dim);

    int iter = 0;
    while (++iter) {
        if (g_interrupt)
            throw std::runtime_error("Interrupted");
        if (iter >= maxiter) {
            throw std::runtime_error("SCF did not converge");
            return;
        }

        compute_JK();
        compute_F();

        eighe(dim, F_.data(), evals.data(), evecs.data());

        for (int mu = 0; mu < dim; mu++) {
            for (int j = 0; j < dim; j++) {
                C_[mu*dim+j].set_d(0.0);
                for (int i = 0; i < dim; i++) {
                    C_[mu*dim+j] += X2_[mu*dim+i]*evecs[i*dim+j];
                }
            }
        }

        for (int mu = 0; mu < dim; mu++) {
            for (int nu = 0; nu < dim; nu++) {
                D_[mu*dim+nu].set_d(0.0);
                for (int i = 0; i < nelec_; i++) {
                    D_[mu*dim+nu] += C_[mu*dim+i]*C_[nu*dim+i].conj();
                }
            }
        }

        energy_last.copy_from(energy_.real());
        compute_energy();
        print_ansi_energy(energy_last.get(), energy_.real());
        Real e_diff;
        e_diff.copy_from(energy_.real());
        e_diff -= energy_last;
        e_diff = e_diff.abs();

        if (e_diff < conv_tol_) break;
    }
}

double SCFSolver::get_energy() const {
    return energy_.get_real_d();
}

void SCFSolver::compute_X() {
    int n = nao_;
    std::vector<Complex> Scopy(n * n);
    for (int i = 0; i < n * n; i++)
        Scopy[i].copy_from(S_[i]);

    std::vector<Complex> W(n);
    std::vector<Complex> U(n * n);
    eighe(n, Scopy.data(), W.data(), U.data());

    std::vector<Complex> inv_sqrt_lam(n);
    mpf_t tmp;
    mpf_init(tmp);
    for (int k = 0; k < n; k++) {
        mpf_sqrt(tmp, W[k].real());
        mpf_ui_div(tmp, 1, tmp);
        inv_sqrt_lam[k].set_d(0.0);
        mpf_set(inv_sqrt_lam[k].real(), tmp);
    }
    mpf_clear(tmp);

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            X_[i*n+j].set_d(0.0);
            for (int k = 0; k < n; k++) {
                Complex term = U[i*n+k] * inv_sqrt_lam[k] * U[j*n+k].conj();
                X_[i*n+j] += term;
            }
        }
    }

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            X2_[2*n*i+j].copy_from(X_[i*n+j]);
            X2_[2*n*n+n+2*n*i+j].copy_from(X_[i*n+j]);
        }
    }
}

void SCFSolver::compute_JK() {
    const int nao = nao_;
    const int dim = 2 * nao;
    const int nao2 = nao * nao;
    const int nao3 = nao * nao2;

    JK_.resize(dim * dim);

    const int AA = 0;
    const int AB = nao;
    const int BA = dim * nao;
    const int BB = nao + dim * nao;

    const Complex* __restrict Daa = D_.data() + AA;
    const Complex* __restrict Dab = D_.data() + AB;
    const Complex* __restrict Dbb = D_.data() + BB;

    std::vector<Complex> Dsum(nao2);
    for (int l = 0; l < nao; l++) {
        for (int s = 0; s < nao; s++) {
            Dsum[l * nao + s].copy_from(Daa[l * dim + s]);
            Dsum[l * nao + s] += Dbb[l * dim + s];
        }
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int m = 0; m < nao; m++) {
        for (int n = 0; n < nao; n++) {
            const Real* __restrict eri_exch = eri_.data() + m * nao3 + n;

            Complex tmp_aa, tmp_ab, tmp_bb;
            for (int l = 0; l < nao; l++) {
                for (int s = 0; s < nao; s++) {
                    const Real& g = eri_exch[nao * (nao * s + l)];
                    tmp_aa -= g * Daa[l * dim + s];
                    tmp_ab -= g * Dab[l * dim + s];
                    tmp_bb -= g * Dbb[l * dim + s];
                }
            }

            JK_[AA + m * dim + n].copy_from(tmp_aa);
            JK_[AB + m * dim + n].copy_from(tmp_ab);
            JK_[BB + m * dim + n].copy_from(tmp_bb);
            JK_[BA + n * dim + m].copy_from(tmp_ab.conj());

            const Real* __restrict eri_coul = eri_.data() + (m * nao + n) * nao2;

            Complex tmp_j;
            for (int l = 0; l < nao; l++) {
                for (int s = 0; s < nao; s++) {
                    tmp_j += eri_coul[l * nao + s] * Dsum[l * nao + s];
                }
            }

            JK_[AA + m * dim + n] += tmp_j;
            JK_[BB + m * dim + n] += tmp_j;
        }
    }
}

void SCFSolver::set_density(const double* D_init) {
    int dim = 2 * nao_;
    for (int i = 0; i < dim * dim; i++) {
        D_[i].set_d(D_init[2 * i], D_init[2 * i + 1]);
    }
}

void SCFSolver::get_density(double* D_out) const {
    int dim = 2 * nao_;
    for (int i = 0; i < dim * dim; i++) {
        D_out[2 * i]     = D_[i].get_real_d();
        D_out[2 * i + 1] = D_[i].get_imag_d();
    }
}

void SCFSolver::get_JK(double* JK_out) const {
    int dim = 2 * nao_;
    for (int i = 0; i < dim * dim; i++) {
        JK_out[2 * i]     = JK_[i].get_real_d();
        JK_out[2 * i + 1] = JK_[i].get_imag_d();
    }
}

void SCFSolver::get_X(double* X_out) const {
    int n2 = nao_ * nao_;
    for (int i = 0; i < n2; i++) {
        X_out[2 * i]     = X_[i].get_real_d();
        X_out[2 * i + 1] = X_[i].get_imag_d();
    }
}

void SCFSolver::get_F(double* F_out) const {
    int n2 = 4 * nao_ * nao_;
    for (int i = 0; i < n2; i++) {
        F_out[2 * i]     = F_[i].get_real_d();
        F_out[2 * i + 1] = F_[i].get_imag_d();
    }
}
