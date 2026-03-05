#include "scf.hpp"

volatile sig_atomic_t g_interrupt = 0;
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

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
        if (g_interrupt)
            throw std::runtime_error("Interrupted");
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

        if (e_diff < conv_tol_) break;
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

// Apply a 2x2 unitary rotation to a pair of complex values in-place:
//   Z1' = c * Z1 + b1 * Z2
//   Z2' = b2 * Z1 + c * Z2
// w1/w2/t1/t2 are pre-allocated work mpf_t's (no allocations).
static inline void apply_rotation_inplace(
    const mpf_t c_val,
    const mpf_t b1_re, const mpf_t b1_im,
    const mpf_t b2_re, const mpf_t b2_im,
    mpf_t z1_re, mpf_t z1_im,
    mpf_t z2_re, mpf_t z2_im,
    mpf_t w1_re, mpf_t w1_im, mpf_t w2_re, mpf_t w2_im,
    mpf_t t1, mpf_t t2)
{
    mpf_mul(w1_re, c_val, z1_re);
    mpf_mul(t1, b1_re, z2_re);
    mpf_mul(t2, b1_im, z2_im);
    mpf_sub(t1, t1, t2);
    mpf_add(w1_re, w1_re, t1);

    mpf_mul(w1_im, c_val, z1_im);
    mpf_mul(t1, b1_re, z2_im);
    mpf_mul(t2, b1_im, z2_re);
    mpf_add(t1, t1, t2);
    mpf_add(w1_im, w1_im, t1);

    mpf_mul(w2_re, c_val, z2_re);
    mpf_mul(t1, b2_re, z1_re);
    mpf_mul(t2, b2_im, z1_im);
    mpf_sub(t1, t1, t2);
    mpf_add(w2_re, w2_re, t1);

    mpf_mul(w2_im, c_val, z2_im);
    mpf_mul(t1, b2_re, z1_im);
    mpf_mul(t2, b2_im, z1_re);
    mpf_add(t1, t1, t2);
    mpf_add(w2_im, w2_im, t1);

    mpf_set(z1_re, w1_re);
    mpf_set(z1_im, w1_im);
    mpf_set(z2_re, w2_re);
    mpf_set(z2_im, w2_im);
}

void eighe(int n, Complex* A, Complex* W, Complex* V) {
    for (int i = 0; i < n * n; i++)
        V[i].set_d(0.0);
    for (int i = 0; i < n; i++)
        V[i * n + i].set_d(1.0);

    if (n <= 1) {
        if (n == 1) W[0].copy_from(A[0]);
        return;
    }

    mp_bitcnt_t prec = mpf_get_default_prec();
    mpf_t threshold, off_norm;
    mpf_init(threshold);
    mpf_init(off_norm);
    mpf_set_ui(threshold, 1);
    mpf_div_2exp(threshold, threshold, prec - 16);

    // Round-robin tournament: n-1 rounds of n/2 disjoint pairs per sweep.
    // Disjoint pairs can be rotated in parallel (no shared rows/cols).
    int nn = (n % 2 == 0) ? n : n + 1;
    int nrounds = nn - 1;
    int npairs  = nn / 2;
    std::vector<std::pair<int,int>> schedule(nrounds * npairs);
    {
        std::vector<int> idx(nn);
        for (int i = 0; i < nn; i++) idx[i] = i;
        for (int r = 0; r < nrounds; r++) {
            for (int k = 0; k < npairs; k++) {
                int a = idx[k], b = idx[nn - 1 - k];
                if (a > b) std::swap(a, b);
                schedule[r * npairs + k] = {a, b};
            }
            int last = idx[nn - 1];
            for (int i = nn - 1; i > 1; i--) idx[i] = idx[i - 1];
            idx[1] = last;
        }
    }

    // Per-pair storage for rotation params across the row/col barrier
    struct PairParams {
        mpf_t c, sp_re, sp_im;
        bool skip;
        void init() { mpf_init(c); mpf_init(sp_re); mpf_init(sp_im); skip = true; }
        void clear() { mpf_clear(c); mpf_clear(sp_re); mpf_clear(sp_im); }
    };
    std::vector<PairParams> pp(npairs);
    for (auto& p : pp) p.init();

    int nthreads = 1;
    #ifdef _OPENMP
    nthreads = omp_get_max_threads();
    #endif

    // Pre-allocated per-thread work buffers — zero mpf_init/clear in inner loops
    struct ThreadWork {
        mpf_t mag2, mag, tau, t_val, c_val, s_val;
        mpf_t phase_re, phase_im;
        mpf_t b1_re, b1_im, b2_re, b2_im;
        mpf_t w1_re, w1_im, w2_re, w2_im;
        mpf_t t1, t2;
        void init() {
            mpf_init(mag2); mpf_init(mag); mpf_init(tau); mpf_init(t_val);
            mpf_init(c_val); mpf_init(s_val);
            mpf_init(phase_re); mpf_init(phase_im);
            mpf_init(b1_re); mpf_init(b1_im); mpf_init(b2_re); mpf_init(b2_im);
            mpf_init(w1_re); mpf_init(w1_im); mpf_init(w2_re); mpf_init(w2_im);
            mpf_init(t1); mpf_init(t2);
        }
        void clear() {
            mpf_clear(mag2); mpf_clear(mag); mpf_clear(tau); mpf_clear(t_val);
            mpf_clear(c_val); mpf_clear(s_val);
            mpf_clear(phase_re); mpf_clear(phase_im);
            mpf_clear(b1_re); mpf_clear(b1_im); mpf_clear(b2_re); mpf_clear(b2_im);
            mpf_clear(w1_re); mpf_clear(w1_im); mpf_clear(w2_re); mpf_clear(w2_im);
            mpf_clear(t1); mpf_clear(t2);
        }
    };
    std::vector<ThreadWork> tw(nthreads);
    for (auto& w : tw) w.init();

    bool converged = false;
    bool interrupted = false;

    #pragma omp parallel
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        auto& w = tw[tid];

        for (int sweep = 0; sweep < 100; sweep++) {
            #pragma omp single
            {
                if (g_interrupt) {
                    interrupted = true;
                    converged = true;
                } else {
                    mpf_set_ui(off_norm, 0);
                    for (int i = 0; i < n; i++) {
                        for (int j = i + 1; j < n; j++) {
                            mpf_mul(w.t1, A[i*n+j].real(), A[i*n+j].real());
                            mpf_mul(w.t2, A[i*n+j].imag(), A[i*n+j].imag());
                            mpf_add(w.t1, w.t1, w.t2);
                            mpf_add(off_norm, off_norm, w.t1);
                        }
                    }
                    mpf_sqrt(off_norm, off_norm);
                    converged = (mpf_cmp(off_norm, threshold) < 0);
                }
            }

            if (converged) break;

            for (int r = 0; r < nrounds; r++) {
                // Phase 1: compute rotation params + row update (G^H on left)
                // Disjoint pairs touch disjoint rows — safe to parallelize.
                #pragma omp for schedule(static)
                for (int k = 0; k < npairs; k++) {
                    if (g_interrupt) { pp[k].skip = true; continue; }
                    auto [p, q] = schedule[r * npairs + k];
                    if (p >= n || q >= n) { pp[k].skip = true; continue; }

                    mpf_mul(w.t1, A[p*n+q].real(), A[p*n+q].real());
                    mpf_mul(w.t2, A[p*n+q].imag(), A[p*n+q].imag());
                    mpf_add(w.mag2, w.t1, w.t2);
                    if (mpf_sgn(w.mag2) == 0) { pp[k].skip = true; continue; }
                    pp[k].skip = false;

                    mpf_sqrt(w.mag, w.mag2);
                    mpf_div(w.phase_re, A[p*n+q].real(), w.mag);
                    mpf_div(w.phase_im, A[p*n+q].imag(), w.mag);

                    mpf_sub(w.tau, A[p*n+p].real(), A[q*n+q].real());
                    mpf_mul_ui(w.t1, w.mag, 2);
                    mpf_div(w.tau, w.tau, w.t1);

                    mpf_mul(w.t1, w.tau, w.tau);
                    mpf_add_ui(w.t1, w.t1, 1);
                    mpf_sqrt(w.t1, w.t1);
                    if (mpf_sgn(w.tau) >= 0)
                        mpf_sub(w.t_val, w.tau, w.t1);
                    else
                        mpf_add(w.t_val, w.tau, w.t1);

                    mpf_mul(w.t1, w.t_val, w.t_val);
                    mpf_add_ui(w.t1, w.t1, 1);
                    mpf_sqrt(w.t1, w.t1);
                    mpf_ui_div(w.c_val, 1, w.t1);
                    mpf_mul(w.s_val, w.t_val, w.c_val);

                    // sp = s * phase — store for Phase 2
                    mpf_mul(pp[k].sp_re, w.s_val, w.phase_re);
                    mpf_mul(pp[k].sp_im, w.s_val, w.phase_im);
                    mpf_set(pp[k].c, w.c_val);

                    // Row update coefficients:
                    //   b1 = neg_s_phase  = (-sp_re, -sp_im)
                    //   b2 = s_conj_phase = ( sp_re, -sp_im)
                    mpf_neg(w.b1_re, pp[k].sp_re);
                    mpf_neg(w.b1_im, pp[k].sp_im);
                    mpf_set(w.b2_re, pp[k].sp_re);
                    mpf_neg(w.b2_im, pp[k].sp_im);

                    for (int j = 0; j < n; j++) {
                        apply_rotation_inplace(
                            pp[k].c, w.b1_re, w.b1_im, w.b2_re, w.b2_im,
                            A[p*n+j].real(), A[p*n+j].imag(),
                            A[q*n+j].real(), A[q*n+j].imag(),
                            w.w1_re, w.w1_im, w.w2_re, w.w2_im,
                            w.t1, w.t2);
                    }
                }
                // implicit barrier — all row updates done

                // Phase 2: column update + V update (G on right)
                // Disjoint pairs touch disjoint columns — safe to parallelize.
                #pragma omp for schedule(static)
                for (int k = 0; k < npairs; k++) {
                    if (pp[k].skip || g_interrupt) continue;
                    auto [p, q] = schedule[r * npairs + k];

                    // Column/V coefficients:
                    //   b1 = neg_s_conj_phase = (-sp_re,  sp_im)
                    //   b2 = s_phase           = ( sp_re,  sp_im)
                    mpf_neg(w.b1_re, pp[k].sp_re);
                    mpf_set(w.b1_im, pp[k].sp_im);
                    mpf_set(w.b2_re, pp[k].sp_re);
                    mpf_set(w.b2_im, pp[k].sp_im);

                    for (int i = 0; i < n; i++) {
                        apply_rotation_inplace(
                            pp[k].c, w.b1_re, w.b1_im, w.b2_re, w.b2_im,
                            A[i*n+p].real(), A[i*n+p].imag(),
                            A[i*n+q].real(), A[i*n+q].imag(),
                            w.w1_re, w.w1_im, w.w2_re, w.w2_im,
                            w.t1, w.t2);
                    }

                    for (int i = 0; i < n; i++) {
                        apply_rotation_inplace(
                            pp[k].c, w.b1_re, w.b1_im, w.b2_re, w.b2_im,
                            V[i*n+p].real(), V[i*n+p].imag(),
                            V[i*n+q].real(), V[i*n+q].imag(),
                            w.w1_re, w.w1_im, w.w2_re, w.w2_im,
                            w.t1, w.t2);
                    }
                }
                // implicit barrier — all column/V updates done
            }
        }
    }

    if (!interrupted) {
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
    }

    for (auto& w : tw) w.clear();
    for (auto& p : pp) p.clear();
    mpf_clear(threshold);
    mpf_clear(off_norm);

    if (interrupted)
        throw std::runtime_error("Interrupted");
}

