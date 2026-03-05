#include "eighe.hpp"

#include <algorithm>
#include <csignal>
#include <stdexcept>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern volatile sig_atomic_t g_interrupt;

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

                    mpf_mul(pp[k].sp_re, w.s_val, w.phase_re);
                    mpf_mul(pp[k].sp_im, w.s_val, w.phase_im);
                    mpf_set(pp[k].c, w.c_val);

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

                #pragma omp for schedule(static)
                for (int k = 0; k < npairs; k++) {
                    if (pp[k].skip || g_interrupt) continue;
                    auto [p, q] = schedule[r * npairs + k];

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
            }
        }
    }

    if (!interrupted) {
        for (int i = 0; i < n; i++)
            W[i].copy_from(A[i*n+i]);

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
