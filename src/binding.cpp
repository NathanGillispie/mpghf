#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <numpy/arrayobject.h>
#include "scf.hpp"
#include "eighe.hpp"
#include <csignal>
#include <stdexcept>

#define MPF_PRECISION 256

static void sigint_handler(int) { g_interrupt = 1; }

struct InterruptGuard {
    void (*old_handler)(int);
    InterruptGuard()  { g_interrupt = 0; old_handler = signal(SIGINT, sigint_handler); }
    ~InterruptGuard() { signal(SIGINT, old_handler); }
};

typedef struct {
    PyObject_HEAD
    SCFSolver* solver;
} PySCFObject;

static int PySCF_init(PySCFObject* self, PyObject* args, PyObject* kwds) {
    int nelec;
    PyObject *S_obj, *H_obj, *eri_obj;
    double conv_tol = 1e-12;
    static const char* kwlist[] = {"nelec", "S", "Hcore", "eri", "conv_tol", NULL};

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "iOOO|d",
                                     const_cast<char**>(kwlist),
                                     &nelec, &S_obj, &H_obj, &eri_obj, &conv_tol))
        return -1;

    delete self->solver;
    self->solver = nullptr;

    PyArrayObject* S_arr =
        (PyArrayObject*) PyArray_FROM_OTF(S_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    if (!S_arr) return -1;

    PyArrayObject* H_arr =
        (PyArrayObject*) PyArray_FROM_OTF(H_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    if (!H_arr) { Py_DECREF(S_arr); return -1; }

    PyArrayObject* eri_arr =
        (PyArrayObject*) PyArray_FROM_OTF(eri_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    if (!eri_arr) { Py_DECREF(S_arr); Py_DECREF(H_arr); return -1; }

    int nao = PyArray_DIM(S_arr, 0);

    mpf_set_default_prec(MPF_PRECISION);
    self->solver = new SCFSolver(
        nao, nelec,
        (double*) PyArray_DATA(S_arr),
        (double*) PyArray_DATA(H_arr),
        (double*) PyArray_DATA(eri_arr),
        conv_tol
    );

    Py_DECREF(S_arr);
    Py_DECREF(H_arr);
    Py_DECREF(eri_arr);

    return 0;
}

static PyObject* PySCF_set_density(PySCFObject* self, PyObject* args) {
    PyObject* D_obj;

    if (!PyArg_ParseTuple(args, "O", &D_obj))
        return NULL;

    PyArrayObject* D_arr =
        (PyArrayObject*) PyArray_FROM_OTF(D_obj, NPY_COMPLEX128, NPY_ARRAY_IN_ARRAY);
    if (!D_arr) return NULL;

    self->solver->set_density((double*) PyArray_DATA(D_arr));

    Py_DECREF(D_arr);
    Py_RETURN_NONE;
}

static PyObject* PySCF_run(PySCFObject* self, PyObject* args) {
    int maxiter = 50;
    PyArg_ParseTuple(args, "|i", &maxiter);

    try {
        InterruptGuard guard;
        self->solver->run_scf(maxiter);
    } catch (const std::runtime_error& e) {
        if (g_interrupt) {
            PyErr_SetNone(PyExc_KeyboardInterrupt);
        } else {
            PyErr_SetString(PyExc_RuntimeError, e.what());
        }
        return NULL;
    }

    return PyFloat_FromDouble(self->solver->get_energy());
}

static PyObject* PySCF_get_density(PySCFObject* self, PyObject* Py_UNUSED(ignored)) {
    if (!self->solver) {
        PyErr_SetString(PyExc_RuntimeError, "Solver not initialized.");
        return NULL;
    }

    int nao = self->solver->get_nao();
    npy_intp dim = 2 * nao;
    npy_intp dims[2] = {dim, dim};

    PyObject* array_obj = PyArray_SimpleNew(2, dims, NPY_COMPLEX128);
    if (!array_obj)
        return NULL;

    PyArrayObject* array = (PyArrayObject*)array_obj;
    double* data = (double*)PyArray_DATA(array);

    self->solver->get_density(data);

    return array_obj;
}

static PyObject* PySCF_get_X(PySCFObject* self, PyObject* Py_UNUSED(ignored)) {
    if (!self->solver) {
        PyErr_SetString(PyExc_RuntimeError, "Solver not initialized.");
        return NULL;
    }

    int nao = self->solver->get_nao();
    npy_intp dims[2] = {nao, nao};

    PyObject* array_obj = PyArray_SimpleNew(2, dims, NPY_COMPLEX128);
    if (!array_obj) return NULL;

    self->solver->get_X((double*)PyArray_DATA((PyArrayObject*)array_obj));
    return array_obj;
}

static PyObject* PySCF_get_JK(PySCFObject* self, PyObject* Py_UNUSED(ignored)) {
    if (!self->solver) {
        PyErr_SetString(PyExc_RuntimeError, "Solver not initialized.");
        return NULL;
    }

    int nao = self->solver->get_nao();
    npy_intp dim = 2 * nao;
    npy_intp dims[2] = {dim, dim};

    PyObject* array_obj = PyArray_SimpleNew(2, dims, NPY_COMPLEX128);
    if (!array_obj)
        return NULL;

    PyArrayObject* array = (PyArrayObject*)array_obj;
    double* data = (double*)PyArray_DATA(array);

    self->solver->get_JK(data);

    return array_obj;
}

static PyObject* PySCF_get_F(PySCFObject* self, PyObject* Py_UNUSED(ignored)) {
    if (!self->solver) {
        PyErr_SetString(PyExc_RuntimeError, "Solver not initialized.");
        return NULL;
    }

    int nao = self->solver->get_nao();
    npy_intp dim = 2 * nao;
    npy_intp dims[2] = {dim, dim};

    PyObject* array_obj = PyArray_SimpleNew(2, dims, NPY_COMPLEX128);
    if (!array_obj)
        return NULL;

    PyArrayObject* array = (PyArrayObject*)array_obj;
    double* data = (double*)PyArray_DATA(array);

    self->solver->get_F(data);

    return array_obj;
}


static PyObject* PySCF_compute_JK(PySCFObject* self, PyObject* Py_UNUSED(ignored)) {
    if (!self->solver) {
        PyErr_SetString(PyExc_RuntimeError, "Solver not initialized.");
        return NULL;
    }
    self->solver->compute_JK();
    Py_RETURN_NONE;
}

static PyObject* PySCF_compute_F(PySCFObject* self, PyObject* Py_UNUSED(ignored)) {
    if (!self->solver) {
        PyErr_SetString(PyExc_RuntimeError, "Solver not initialized.");
        return NULL;
    }
    self->solver->compute_F();
    Py_RETURN_NONE;
}


static PyMethodDef PySCF_methods[] = {
    {"set_density",  (PyCFunction)PySCF_set_density, METH_VARARGS, NULL},
    {"get_density",  (PyCFunction)PySCF_get_density, METH_NOARGS,  NULL},
    {"get_X",        (PyCFunction)PySCF_get_X,       METH_NOARGS,  NULL},
    {"get_JK",       (PyCFunction)PySCF_get_JK,      METH_NOARGS,  NULL},
    {"get_F",        (PyCFunction)PySCF_get_F,       METH_NOARGS,  NULL},
    {"compute_JK",   (PyCFunction)PySCF_compute_JK,  METH_NOARGS,  NULL},
    {"compute_F",    (PyCFunction)PySCF_compute_F,   METH_NOARGS,  NULL},
    {"run_scf",      (PyCFunction)PySCF_run,         METH_VARARGS, NULL},
    {NULL}
};

static void PySCF_dealloc(PySCFObject* self) {
    if (self->solver) {
        delete self->solver;
        self->solver = nullptr;
    }
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static PyTypeObject PySCFType = {
    PyVarObject_HEAD_INIT(NULL, 0)
};

static PyObject* py_eighe(PyObject* self, PyObject* args, PyObject* kwds) {
    PyObject* A_obj;
    int precision = 256;
    static const char* kwlist[] = {"A", "precision", NULL};

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|i",
                                     const_cast<char**>(kwlist),
                                     &A_obj, &precision))
        return NULL;

    PyArrayObject* A_arr = (PyArrayObject*)PyArray_FROM_OTF(
        A_obj, NPY_COMPLEX128, NPY_ARRAY_IN_ARRAY);
    if (!A_arr) return NULL;

    if (PyArray_NDIM(A_arr) != 2 ||
        PyArray_DIM(A_arr, 0) != PyArray_DIM(A_arr, 1)) {
        Py_DECREF(A_arr);
        PyErr_SetString(PyExc_ValueError, "A must be a square 2-D array");
        return NULL;
    }

    int n = (int)PyArray_DIM(A_arr, 0);
    const double* data = (const double*)PyArray_DATA(A_arr);

    mpf_set_default_prec(precision);

    std::vector<Complex> Am(n * n);
    for (int i = 0; i < n * n; i++)
        Am[i].set_d(data[2 * i], data[2 * i + 1]);

    std::vector<Complex> W(n);
    std::vector<Complex> V(n * n);

    try {
        InterruptGuard guard;
        eighe(n, Am.data(), W.data(), V.data());
    } catch (const std::runtime_error&) {
        Py_DECREF(A_arr);
        if (g_interrupt)
            PyErr_SetNone(PyExc_KeyboardInterrupt);
        else
            PyErr_SetString(PyExc_RuntimeError, "eighe failed");
        return NULL;
    }

    Py_DECREF(A_arr);

    npy_intp wdim = n;
    PyObject* W_obj = PyArray_SimpleNew(1, &wdim, NPY_COMPLEX128);
    if (!W_obj) return NULL;
    double* wout = (double*)PyArray_DATA((PyArrayObject*)W_obj);
    for (int i = 0; i < n; i++) {
        wout[2 * i]     = W[i].get_real_d();
        wout[2 * i + 1] = W[i].get_imag_d();
    }

    npy_intp vdims[2] = {n, n};
    PyObject* V_obj = PyArray_SimpleNew(2, vdims, NPY_COMPLEX128);
    if (!V_obj) { Py_DECREF(W_obj); return NULL; }
    double* vout = (double*)PyArray_DATA((PyArrayObject*)V_obj);
    for (int i = 0; i < n * n; i++) {
        vout[2 * i]     = V[i].get_real_d();
        vout[2 * i + 1] = V[i].get_imag_d();
    }

    return Py_BuildValue("(NN)", W_obj, V_obj);
}

static PyMethodDef module_methods[] = {
    {"eighe", (PyCFunction)py_eighe, METH_VARARGS | METH_KEYWORDS,
     "Hermitian eigendecomposition via arbitrary-precision Jacobi.\n\n"
     "Parameters\n"
     "----------\n"
     "A : ndarray (n, n), complex128 — Hermitian matrix\n"
     "precision : int, optional — GMP bit precision (default 128)\n\n"
     "Returns (eigenvalues, eigenvectors) sorted ascending."},
    {NULL}
};

static PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "ghfmp",
    NULL,
    -1,
    module_methods
};

PyMODINIT_FUNC PyInit_ghfmp(void) {
    import_array();

    PySCFType.tp_name = "ghfmp.Solver";
    PySCFType.tp_basicsize = sizeof(PySCFObject);
    PySCFType.tp_itemsize = 0;
    PySCFType.tp_flags = Py_TPFLAGS_DEFAULT;
    PySCFType.tp_new = PyType_GenericNew;
    PySCFType.tp_init = (initproc)PySCF_init;
    PySCFType.tp_dealloc = (destructor)PySCF_dealloc;
    PySCFType.tp_methods = PySCF_methods;

    if (PyType_Ready(&PySCFType) < 0)
        return NULL;

    PyObject* m = PyModule_Create(&module);
    if (!m)
        return NULL;

    Py_INCREF(&PySCFType);
    PyModule_AddObject(m, "Solver", (PyObject*)&PySCFType);

    return m;
}
