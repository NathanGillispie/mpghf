#include "scf.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>

SCFSolver::SCFSolver(int nao, int nelec,
                     const double* S,
                     const double* Hcore,
                     const double* eri)
    : nao_(nao),
      nelec_(nelec),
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
        eri_[i].set_d(eri[i]);  // Real, not Complex — no imaginary part allocated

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

    // Orthogonalize F

    // (XT)iμ F_μν -> F_tmp iν
    for (int i = 0; i < dim; i++) {
        for (int nu = 0; nu < dim; nu++) {
            for (int mu = 0; mu < dim; mu++) {
                F_tmp[i*dim+nu] += X2_[mu*dim+i]*F_[mu*dim+nu];
            }
        }
    }

    // F_tmp iν Xνj -> F_ij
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

    // 2e jk energy
    for (int mu = 0; mu < dim; mu++) {
        for (int nu = 0; nu < dim; nu++) {
            energy_ += half * (JK_[nu*dim+mu]*D_[mu*dim+nu]);
        }
    }

    // 1e core energy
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
    Real energy_last; // set to 0

    const int dim = 2*nao_;
    std::vector<Complex> evals(dim);
    std::vector<Complex> evecs(dim*dim);
    std::vector<Complex> C_(dim*dim);

    int iter = 0;
    while (++iter) {
        if (iter >= maxiter) {
            throw std::runtime_error("SCF did not converge");
            return;
        }

        compute_JK();
        compute_F();

        // Don't forget that F_ gets destroyed during this operation.
        eighe(dim, F_.data(), evals.data(), evecs.data());

        // Back transform: Xμi evecsij -> C_μj
        for (int mu = 0; mu < dim; mu++) {
            for (int j = 0; j < dim; j++) {
                C_[mu*dim+j].set_d(0.0);
                for (int i = 0; i < dim; i++) {
                    C_[mu*dim+j] += X2_[mu*dim+i]*evecs[i*dim+j];
                }
            }
        }

        // Compute density: Cμi (C.H)iν --> D_μν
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

        if (e_diff < Real(1e-12)) break;
    }


}

double SCFSolver::get_energy() const {
    return energy_.get_real_d();
}

// X_ = S^{-1/2} = U diag(1/sqrt(lambda)) U^H
void SCFSolver::compute_X() {
    int n = nao_;
    std::vector<Complex> Scopy(n * n);
    for (int i = 0; i < n * n; i++)
        Scopy[i].copy_from(S_[i]);

    std::vector<Complex> W(n);
    std::vector<Complex> U(n * n);
    eighe(n, Scopy.data(), W.data(), U.data());

    // inv_sqrt_lam[k] = 1/sqrt(W[k])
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

    // X[i][j] = sum_k  U[i][k] * inv_sqrt_lam[k] * conj(U[j][k])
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

    // Precompute Daa + Dbb into contiguous nao × nao buffer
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
            // --- Exchange: contract eri(m,s,l,n) with D(l,s) ---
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

            // --- Coulomb: contract eri(m,n,l,s) with (Daa+Dbb)(l,s) ---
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

/*** GETTERS AND SETTERS ***/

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

/*** HERMITIAN EIGENVALUE SOLVER ***/

void eighe(int n, Complex* A, Complex* W, Complex* V) {
    for (int i = 0; i < n * n; i++)
        V[i].set_d(0.0);
    for (int i = 0; i < n; i++)
        V[i * n + i].set_d(1.0);

    mpf_t mag2, mag, tau, t_val, c_val, s_val, tmp1, tmp2, off_norm, threshold;
    mpf_init(mag2); mpf_init(mag); mpf_init(tau); mpf_init(t_val);
    mpf_init(c_val); mpf_init(s_val); mpf_init(tmp1); mpf_init(tmp2);
    mpf_init(off_norm); mpf_init(threshold);

    mp_bitcnt_t prec = mpf_get_default_prec();
    mpf_set_ui(threshold, 1);
    mpf_div_2exp(threshold, threshold, prec - 16);

    for (int sweep = 0; sweep < 100; sweep++) {
        mpf_set_ui(off_norm, 0);
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                mpf_mul(tmp1, A[i*n+j].real(), A[i*n+j].real());
                mpf_mul(tmp2, A[i*n+j].imag(), A[i*n+j].imag());
                mpf_add(tmp1, tmp1, tmp2);
                mpf_add(off_norm, off_norm, tmp1);
            }
        }
        mpf_sqrt(off_norm, off_norm);
        if (mpf_cmp(off_norm, threshold) < 0)
            break;

        for (int p = 0; p < n - 1; p++) {
            for (int q = p + 1; q < n; q++) {
                mpf_mul(tmp1, A[p*n+q].real(), A[p*n+q].real());
                mpf_mul(tmp2, A[p*n+q].imag(), A[p*n+q].imag());
                mpf_add(mag2, tmp1, tmp2);
                if (mpf_sgn(mag2) == 0)
                    continue;

                mpf_sqrt(mag, mag2);

                // phase = A[p][q] / |A[p][q]|
                Complex phase;
                mpf_div(phase.real(), A[p*n+q].real(), mag);
                mpf_div(phase.imag(), A[p*n+q].imag(), mag);

                // tau = (A[p][p] - A[q][q]) / (2|A[p][q]|)
                mpf_sub(tau, A[p*n+p].real(), A[q*n+q].real());
                mpf_mul_ui(tmp1, mag, 2);
                mpf_div(tau, tau, tmp1);

                // t = tau -/+ sqrt(tau^2+1), picking the root with smaller |t|
                mpf_mul(tmp1, tau, tau);
                mpf_add_ui(tmp1, tmp1, 1);
                mpf_sqrt(tmp1, tmp1);
                if (mpf_sgn(tau) >= 0) {
                    mpf_sub(t_val, tau, tmp1);   // tau - sqrt(tau^2+1)
                } else {
                    mpf_add(t_val, tau, tmp1);   // tau + sqrt(tau^2+1)
                }

                // c = 1/sqrt(1+t^2), s = t*c
                mpf_mul(tmp1, t_val, t_val);
                mpf_add_ui(tmp1, tmp1, 1);
                mpf_sqrt(tmp1, tmp1);
                mpf_ui_div(c_val, 1, tmp1);
                mpf_mul(s_val, t_val, c_val);

                Complex s_phase      = scale_real(s_val, phase);
                Complex neg_s_phase  = -s_phase;
                Complex conj_phase   = phase.conj();
                Complex s_cphase     = scale_real(s_val, conj_phase);
                Complex neg_s_cphase = -s_cphase;

                // G^H rows: [c, -s*phase], [s*conj(phase), c]
                for (int j = 0; j < n; j++) {
                    Complex ap = scale_real(c_val, A[p*n+j]) + neg_s_phase * A[q*n+j];
                    Complex aq = s_cphase * A[p*n+j] + scale_real(c_val, A[q*n+j]);
                    A[p*n+j] = std::move(ap);
                    A[q*n+j] = std::move(aq);
                }

                // G cols: [c, -s*conj(phase)]^T  and  [s*phase, c]^T
                for (int i = 0; i < n; i++) {
                    Complex aip = scale_real(c_val, A[i*n+p]) + neg_s_cphase * A[i*n+q];
                    Complex aiq = s_phase * A[i*n+p] + scale_real(c_val, A[i*n+q]);
                    A[i*n+p] = std::move(aip);
                    A[i*n+q] = std::move(aiq);
                }

                // V = V * G
                for (int i = 0; i < n; i++) {
                    Complex vp = scale_real(c_val, V[i*n+p]) + neg_s_cphase * V[i*n+q];
                    Complex vq = s_phase * V[i*n+p] + scale_real(c_val, V[i*n+q]);
                    V[i*n+p] = std::move(vp);
                    V[i*n+q] = std::move(vq);
                }
            }
        }
    }

    for (int i = 0; i < n; i++)
        W[i].copy_from(A[i*n+i]);

    // Sort eigenvalues ascending, permute eigenvector columns
    for (int i = 0; i < n - 1; i++) {
        int mi = i;
        for (int j = i + 1; j < n; j++)
            if (mpf_cmp(W[j].real(), W[mi].real()) < 0)
                mi = j;
        if (mi != i) {
            std::swap(W[i], W[mi]);
            for (int k = 0; k < n; k++)
                std::swap(V[k*n+i], V[k*n+mi]);
        }
    }

    mpf_clear(mag2); mpf_clear(mag); mpf_clear(tau); mpf_clear(t_val);
    mpf_clear(c_val); mpf_clear(s_val); mpf_clear(tmp1); mpf_clear(tmp2);
    mpf_clear(off_norm); mpf_clear(threshold);
}

