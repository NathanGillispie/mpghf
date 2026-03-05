#ifndef SCF_HPP
#define SCF_HPP

#include <vector>
#include <stdexcept>
#include <csignal>
#include <gmp.h>

extern volatile sig_atomic_t g_interrupt;

class Complex;

class Real {
public:
    Real() { mpf_init(val_); }
    explicit Real(double v) { mpf_init(val_); mpf_set_d(val_, v); }
    ~Real() { mpf_clear(val_); }

    Real(const Real&) = delete;
    Real& operator=(const Real&) = delete;

    Real(Real&& o) noexcept { mpf_init(val_); mpf_swap(val_, o.val_); }
    Real& operator=(Real&& o) noexcept { mpf_swap(val_, o.val_); return *this; }

    void copy_from(const Real& o) { mpf_set(val_, o.val_); }
    void copy_from(const mpf_t& v) { mpf_set(val_, v); }
    void set_d(double v) { mpf_set_d(val_, v); }
    double get_d() const { return mpf_get_d(val_); }

    mpf_t& get() { return val_; }
    const mpf_t& get() const { return val_; }

    Real& operator+=(const Real& o) { mpf_add(val_, val_, o.val_); return *this; }
    Real& operator-=(const Real& o) { mpf_sub(val_, val_, o.val_); return *this; }
    Real& operator*=(const Real& o) { mpf_mul(val_, val_, o.val_); return *this; }
    Real& operator/=(const Real& o) { mpf_div(val_, val_, o.val_); return *this; }

    friend Real operator+(const Real& a, const Real& b) {
        Real r; mpf_add(r.val_, a.val_, b.val_); return r;
    }
    friend Real operator-(const Real& a, const Real& b) {
        Real r; mpf_sub(r.val_, a.val_, b.val_); return r;
    }
    friend Real operator*(const Real& a, const Real& b) {
        Real r; mpf_mul(r.val_, a.val_, b.val_); return r;
    }
    friend Real operator/(const Real& a, const Real& b) {
        Real r; mpf_div(r.val_, a.val_, b.val_); return r;
    }

    Real operator-() const { Real r; mpf_neg(r.val_, val_); return r; }
    Real abs() const { Real r; mpf_abs(r.val_, val_); return r; }

    friend bool operator<(const Real& a, const Real& b)  { return mpf_cmp(a.val_, b.val_) < 0; }
    friend bool operator>(const Real& a, const Real& b)  { return mpf_cmp(a.val_, b.val_) > 0; }
    friend bool operator<=(const Real& a, const Real& b) { return mpf_cmp(a.val_, b.val_) <= 0; }
    friend bool operator>=(const Real& a, const Real& b) { return mpf_cmp(a.val_, b.val_) >= 0; }
    friend bool operator==(const Real& a, const Real& b) { return mpf_cmp(a.val_, b.val_) == 0; }
    friend bool operator!=(const Real& a, const Real& b) { return mpf_cmp(a.val_, b.val_) != 0; }

private:
    mpf_t val_;
};

class Complex {
public:
    Complex() {
        mpf_init(re_);
        mpf_init(im_);
    }

    ~Complex() {
        mpf_clear(re_);
        mpf_clear(im_);
    }

    Complex(const Complex&) = delete;
    Complex& operator=(const Complex&) = delete;

    Complex(Complex&& other) noexcept {
        mpf_init(re_);
        mpf_init(im_);
        mpf_swap(re_, other.re_);
        mpf_swap(im_, other.im_);
    }

    Complex& operator=(Complex&& other) noexcept {
        mpf_swap(re_, other.re_);
        mpf_swap(im_, other.im_);
        return *this;
    }

    void copy_from(const Complex& o) {
        mpf_set(re_, o.re_);
        mpf_set(im_, o.im_);
    }

    void set_d(double re, double im = 0.0) {
        mpf_set_d(re_, re);
        mpf_set_d(im_, im);
    }

    double get_real_d() const { return mpf_get_d(re_); }
    double get_imag_d() const { return mpf_get_d(im_); }

    mpf_t& real() { return re_; }
    const mpf_t& real() const { return re_; }
    mpf_t& imag() { return im_; }
    const mpf_t& imag() const { return im_; }

    Complex& operator+=(const Complex& o) {
        mpf_add(re_, re_, o.re_);
        mpf_add(im_, im_, o.im_);
        return *this;
    }

    Complex& operator-=(const Complex& o) {
        mpf_sub(re_, re_, o.re_);
        mpf_sub(im_, im_, o.im_);
        return *this;
    }

    Complex& operator*=(const Complex& o) {
        mpf_t ac, bd, ad, bc;
        mpf_init(ac); mpf_init(bd); mpf_init(ad); mpf_init(bc);
        mpf_mul(ac, re_, o.re_);
        mpf_mul(bd, im_, o.im_);
        mpf_mul(ad, re_, o.im_);
        mpf_mul(bc, im_, o.re_);
        mpf_sub(re_, ac, bd);
        mpf_add(im_, ad, bc);
        mpf_clear(ac); mpf_clear(bd); mpf_clear(ad); mpf_clear(bc);
        return *this;
    }

    Complex& operator*=(const Real& o) {
        mpf_mul(re_, re_, o.get());
        mpf_mul(im_, im_, o.get());
        return *this;
    }

    Complex& operator/=(const Complex& o) {
        mpf_t ac, bd, bc, ad, c2, d2, den;
        mpf_init(ac); mpf_init(bd); mpf_init(bc); mpf_init(ad);
        mpf_init(c2); mpf_init(d2); mpf_init(den);
        mpf_mul(ac, re_, o.re_);
        mpf_mul(bd, im_, o.im_);
        mpf_mul(bc, im_, o.re_);
        mpf_mul(ad, re_, o.im_);
        mpf_mul(c2, o.re_, o.re_);
        mpf_mul(d2, o.im_, o.im_);
        mpf_add(den, c2, d2);
        mpf_add(re_, ac, bd);
        mpf_div(re_, re_, den);
        mpf_sub(im_, bc, ad);
        mpf_div(im_, im_, den);
        mpf_clear(ac); mpf_clear(bd); mpf_clear(bc); mpf_clear(ad);
        mpf_clear(c2); mpf_clear(d2); mpf_clear(den);
        return *this;
    }

    friend Complex operator+(const Complex& a, const Complex& b) {
        Complex r;
        mpf_add(r.re_, a.re_, b.re_);
        mpf_add(r.im_, a.im_, b.im_);
        return r;
    }

    friend Complex operator-(const Complex& a, const Complex& b) {
        Complex r;
        mpf_sub(r.re_, a.re_, b.re_);
        mpf_sub(r.im_, a.im_, b.im_);
        return r;
    }

    friend Complex operator*(const Complex& a, const Complex& b) {
        Complex r;
        mpf_t ac, bd, ad, bc;
        mpf_init(ac); mpf_init(bd); mpf_init(ad); mpf_init(bc);
        mpf_mul(ac, a.re_, b.re_);
        mpf_mul(bd, a.im_, b.im_);
        mpf_mul(ad, a.re_, b.im_);
        mpf_mul(bc, a.im_, b.re_);
        mpf_sub(r.re_, ac, bd);
        mpf_add(r.im_, ad, bc);
        mpf_clear(ac); mpf_clear(bd); mpf_clear(ad); mpf_clear(bc);
        return r;
    }

    friend Complex operator/(const Complex& a, const Complex& b) {
        Complex r;
        mpf_t ac, bd, bc, ad, c2, d2, den;
        mpf_init(ac); mpf_init(bd); mpf_init(bc); mpf_init(ad);
        mpf_init(c2); mpf_init(d2); mpf_init(den);
        mpf_mul(ac, a.re_, b.re_);
        mpf_mul(bd, a.im_, b.im_);
        mpf_mul(bc, a.im_, b.re_);
        mpf_mul(ad, a.re_, b.im_);
        mpf_mul(c2, b.re_, b.re_);
        mpf_mul(d2, b.im_, b.im_);
        mpf_add(den, c2, d2);
        mpf_add(r.re_, ac, bd);
        mpf_div(r.re_, r.re_, den);
        mpf_sub(r.im_, bc, ad);
        mpf_div(r.im_, r.im_, den);
        mpf_clear(ac); mpf_clear(bd); mpf_clear(bc); mpf_clear(ad);
        mpf_clear(c2); mpf_clear(d2); mpf_clear(den);
        return r;
    }

    Complex operator-() const {
        Complex r;
        mpf_neg(r.re_, re_);
        mpf_neg(r.im_, im_);
        return r;
    }

    Complex conj() const {
        Complex r;
        mpf_set(r.re_, re_);
        mpf_neg(r.im_, im_);
        return r;
    }

private:
    mpf_t re_;
    mpf_t im_;
};

// Real * Complex and Complex * Real — 2 mpf_mul instead of 4
inline Complex operator*(const Real& a, const Complex& b) {
    Complex r;
    mpf_mul(r.real(), a.get(), b.real());
    mpf_mul(r.imag(), a.get(), b.imag());
    return r;
}

inline Complex operator*(const Complex& a, const Real& b) {
    return b * a;
}

inline Complex operator+(const Real& a, const Complex& b) {
    Complex r;
    mpf_add(r.real(), a.get(), b.real());
    mpf_set(r.imag(), b.imag());
    return r;
}

inline Complex operator+(const Complex& a, const Real& b) {
    return b + a;
}

inline Complex operator-(const Real& a, const Complex& b) {
    Complex r;
    mpf_sub(r.real(), a.get(), b.real());
    mpf_neg(r.imag(), b.imag());
    return r;
}

inline Complex operator-(const Complex& a, const Real& b) {
    Complex r;
    mpf_sub(r.real(), a.real(), b.get());
    mpf_set(r.imag(), a.imag());
    return r;
}

// Multiply a raw mpf scalar by a Complex value (used in eighe)
inline Complex scale_real(const mpf_t r, const Complex& z) {
    Complex out;
    mpf_mul(out.real(), r, z.real());
    mpf_mul(out.imag(), r, z.imag());
    return out;
}

// Hermitian eigenvalue decomposition via cyclic Jacobi rotations.
// A (n×n Hermitian) is destroyed. W[0..n-1] receives eigenvalues in
// ascending order. V[n×n] receives the corresponding eigenvectors as columns.
void eighe(int n, Complex* A, Complex* W, Complex* V);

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
