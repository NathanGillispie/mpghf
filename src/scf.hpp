#ifndef SCF_HPP
#define SCF_HPP

#include "types.hpp"
#include <vector>
#include <csignal>

extern volatile sig_atomic_t g_interrupt;

class SCFSolver {
public:
    SCFSolver(int nao, int nelec,
              const double* S,
              const double* Hcore,
              const double* eri,
              double conv_tol = 1e-12);

    ~SCFSolver();

    void set_density(const double* D_init);
    void run_scf(int maxiter);
    double get_energy() const;
    void get_density(double* D_out) const;
    void get_JK(double* D_out) const;
    void get_X(double* X_out) const;
    void get_F(double* F_out) const;
    int get_nao() const { return nao_; }
    void compute_JK();
    void compute_F();

private:
    const int nao_;
    const int nelec_;
    Real conv_tol_;
    Complex energy_;

    void compute_X();
    void compute_energy();

    std::vector<Complex> S_;
    std::vector<Complex> Hcore_;
    std::vector<Real> eri_;

    std::vector<Complex> X_;
    std::vector<Complex> X2_;
    std::vector<Complex> JK_;
    std::vector<Complex> F_;
    std::vector<Complex> D_;
};

#endif
