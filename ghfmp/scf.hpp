#ifndef SCF_HPP
#define SCF_HPP

#include <vector>
#include <gmp.h>

class MPFloat {
public:
    MPFloat() {
        mpf_init(value_);
    }

    MPFloat(const MPFloat&) = delete;
    MPFloat& operator=(const MPFloat&) = delete;

    MPFloat(MPFloat&& other) noexcept {
        mpf_init(value_);
        mpf_swap(value_, other.value_);
    }

    MPFloat& operator=(MPFloat&& other) noexcept {
        if (this != &other) {
            mpf_swap(value_, other.value_);
        }
        return *this;
    }

    ~MPFloat() {
        mpf_clear(value_);
    }

    mpf_t& get() { return value_; }
    const mpf_t& get() const { return value_; }

private:
    mpf_t value_;
};

class SCFSolver {
public:
    SCFSolver(int nao,
              const double* S,
              const double* Hcore,
              const double* eri);

    ~SCFSolver();

    void set_density(const double* D_init);
    void run_scf(int maxiter);
    double get_energy() const;
    void get_density(double* D_out) const;
    int get_nao() const { return nao_; }

private:
    int nao_;

    std::vector<double> S_;
    std::vector<double> Hcore_;
    std::vector<double> eri_;

    std::vector<MPFloat> D_;
    MPFloat energy_;
};

#endif
