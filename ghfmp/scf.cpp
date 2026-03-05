#include "scf.hpp"
#include <algorithm>
#include <iostream>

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
      F_(4 * nao * nao)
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
    int dim = 2*nao_;

    std::vector<Complex> F_tmp(dim * dim);
    F_.resize(dim*dim);

    for (int i = 0; i < dim*dim; i++) {
        F_[i].copy_from(JK_[i]);
    }

    for (int mu = 0; mu < nao_; mu++) {
        for (int nu = 0; nu < nao_; nu++) {
            F_[mu*dim + nu] += Hcore_[mu*nao_ + nu];
            F_[dim*nao_ + nao_ + mu*dim + nu] += Hcore_[mu*nao_ + nu];
        }
    }

    // Orthogonalize F
    const int AA = 0;
    const int AB = nao_;
    const int BA = dim*nao_;
    const int BB = nao_ + dim*nao_;

    Complex* __restrict Faa = F_.data() + AA;
    Complex* __restrict Fab = F_.data() + AB;
    Complex* __restrict Fba = F_.data() + BA;
    Complex* __restrict Fbb = F_.data() + BB;

    Complex* __restrict Ftaa = F_tmp.data() + AA;
    Complex* __restrict Ftab = F_tmp.data() + AB;
    Complex* __restrict Ftba = F_tmp.data() + BA;
    Complex* __restrict Ftbb = F_tmp.data() + BB;


    // (XT)iμ F_μν -> F_tmp iν
    for (int i = 0; i < nao_; i++) {
        for (int nu = 0; nu < nao_; nu++) {
            for (int mu = 0; mu < nao_; mu++) {
                // F_tmp[i*dim+nu] += X2_[mu*dim_+i]*F_[mu*dim+nu];
                Ftaa[i*dim+nu] += X_[mu*nao_+i]*Faa[mu*dim+nu];
                Ftab[i*dim+nu] += X_[mu*nao_+i]*Fab[mu*dim+nu];
                Ftba[i*dim+nu] += X_[mu*nao_+i]*Fba[mu*dim+nu];
                Ftbb[i*dim+nu] += X_[mu*nao_+i]*Fbb[mu*dim+nu];
            }
        }
    }

    // F_tmp iν Xνj -> F_ij
    for (int i = 0; i < nao_; i++) {
        for (int j = 0; j < nao_; j++) {
            Faa[i*dim+j].set_d(0.0);
            Fab[i*dim+j].set_d(0.0);
            Fba[i*dim+j].set_d(0.0);
            Fbb[i*dim+j].set_d(0.0);
            for (int nu = 0; nu < nao_; nu++) {
                Faa[i*dim+j] += X_[nu*nao_+j]*Ftaa[i*dim+nu];
                Fab[i*dim+j] += X_[nu*nao_+j]*Ftab[i*dim+nu];
                Fba[i*dim+j] += X_[nu*nao_+j]*Ftba[i*dim+nu];
                Fbb[i*dim+j] += X_[nu*nao_+j]*Ftbb[i*dim+nu];
            }
        }
    }
}

void SCFSolver::compute_energy() {
    energy_.set_d(0.0);
    const int dim = 2*nao_;

    const int AA = 0;
    const int BB = nao_ + dim*nao_;

    Complex* __restrict Daa = D_.data() + AA;
    Complex* __restrict Dbb = D_.data() + BB;

    Real half(.5);

    // 1e core energy
    for (int mu = 0; mu < nao_; mu++) {
        for (int nu = 0; nu < nao_; nu++) {
            Complex h = Hcore_[nu*nao_ + mu].conj();
            energy_ += h * (Daa[mu*dim + nu] + Dbb[mu*dim + nu]);
        }
    }

    for (int mu = 0; mu < dim; mu++) {
        for (int nu = 0; nu < dim; nu++) {
            energy_ += half * (JK_[nu*dim+mu]*D_[mu*dim+nu]);
        }
    }

    gmp_printf("Computed energy as %.*Ff\n",
               (int)(mpf_get_default_prec() * 0.30103), energy_.real());
}

void SCFSolver::run_scf(int maxiter) {
    Real energy_last; // set to 0

    const int dim = 2*nao_;
    std::vector<Complex> evals(dim);
    std::vector<Complex> evecs(dim*dim);
    std::vector<Complex> C_(dim*dim);

    const int AA = 0;
    const int AB = nao_;
    const int BA = dim*nao_;
    const int BB = nao_ + dim*nao_;

    Complex* __restrict Caa = C_.data() + AA;
    Complex* __restrict Cab = C_.data() + AB;
    Complex* __restrict Cba = C_.data() + BA;
    Complex* __restrict Cbb = C_.data() + BB;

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
        for (int mu = 0; mu < nao_; mu++) {
            for (int j = 0; j < nao_; j++) {
                Caa[mu*dim+j].set_d(0.0);
                Cab[mu*dim+j].set_d(0.0);
                Cba[mu*dim+j].set_d(0.0);
                Cbb[mu*dim+j].set_d(0.0);
                for (int i = 0; i < nao_; i++) {
                    Caa[mu*dim+j] += X_[mu*nao_+i]*evecs[AA + i*dim+j];
                    Cab[mu*dim+j] += X_[mu*nao_+i]*evecs[AB + i*dim+j];
                    Cba[mu*dim+j] += X_[mu*nao_+i]*evecs[BA + i*dim+j];
                    Cbb[mu*dim+j] += X_[mu*nao_+i]*evecs[BB + i*dim+j];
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
    X_.resize(n * n);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            X_[i*n+j].set_d(0.0);
            for (int k = 0; k < n; k++) {
                Complex term = U[i*n+k] * inv_sqrt_lam[k] * U[j*n+k].conj();
                X_[i*n+j] += term;
            }
        }
    }

    X2_.resize(4*n*n);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            X2_[2*n*i+j].copy_from(X_[i*n+j]);
            X2_[2*n*n+n+2*n*i+j].copy_from(X_[i*n+j]);
        }
    }
}

void SCFSolver::compute_JK() {
    int dim = 2*nao_;

    JK_.resize(dim*dim);

    const int AA = 0;
    const int AB = nao_;
    const int BA = dim*nao_;
    const int BB = nao_ + dim*nao_;

    Complex* __restrict Daa = D_.data() + AA;
    Complex* __restrict Dab = D_.data() + AB;
    Complex* __restrict Dba = D_.data() + BA;
    Complex* __restrict Dbb = D_.data() + BB;

    // Exchange
    for (int m = 0; m < nao_; m++) {
        for (int n = 0; n < nao_; n++) {
            Real* __restrict eri_mn = eri_.data() + m * nao_*nao_*nao_ + n;

            Complex tmp_aa;
            Complex tmp_ab;
            Complex tmp_bb;
            for (int l = 0; l < nao_; l++) {
                for (int s = 0; s < nao_; s++) {
                    tmp_aa -= eri_mn[nao_*(nao_*s+l)]*Daa[l*dim+s];
                    tmp_ab -= eri_mn[nao_*(nao_*s+l)]*Dab[l*dim+s];
                    tmp_bb -= eri_mn[nao_*(nao_*s+l)]*Dbb[l*dim+s];
                }
            }

            // JKxx -= np.einsum('ls,msln->mn',Dxx,eri)
            JK_[AA + m*dim + n].copy_from(tmp_aa);
            JK_[AB + m*dim + n].copy_from(tmp_ab);
            JK_[BB + m*dim + n].copy_from(tmp_bb);

            // JKba -= np.einsum('ls,msln->mn',Dab,eri).conj().T
            JK_[BA + n*dim + m].copy_from(tmp_ab.conj());
        }
    }

    // Coulomb
    for (int m = 0; m < nao_; m++) {
        for (int n = 0; n < nao_; n++) {
            // get pointer to eri_ block offset by mu and nu.
            Real* __restrict eri_mn = eri_.data() + (m * nao_ + n)*nao_*nao_;

            Complex tmp;
            for (int l = 0; l < nao_; l++) {
                for (int s = 0; s < nao_; s++) {
                    // Dsum = D_[:nao,:nao] + D_[nao:, nao:]
                    tmp += eri_mn[l*nao_+s] * (Daa[l*dim+s] + Dbb[l*dim+s]);
                }
            }

            // JKaa/JKbb += np.einsum('ls,mnls->mn',Daa+Dbb,eri)
            JK_[AA + m*dim + n] += tmp;
            JK_[BB + m*dim + n] += tmp;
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

