PYTHON_CONFIG = python3-config
CXX = g++
CXXFLAGS = -O2 -fPIC -std=c++17 -fopenmp -I/dnfs/nwgllspe/miniconda3/envs/bohr/include
GMP_LIB = -lgmp -lgomp

INCLUDES = $(shell $(PYTHON_CONFIG) --includes)
LDFLAGS = $(shell $(PYTHON_CONFIG) --ldflags)

NUMPY_INCLUDE = $(shell python3 -c "import numpy; print(numpy.get_include())")

SRCDIR = src
SOURCES = $(SRCDIR)/binding.cpp $(SRCDIR)/scf.cpp $(SRCDIR)/eighe.cpp

all:
	$(CXX) $(CXXFLAGS) \
	    -I$(SRCDIR) \
	    -I$(NUMPY_INCLUDE) \
	    $(INCLUDES) \
	    -shared $(SOURCES) \
	    -o ghfmp$(shell $(PYTHON_CONFIG) --extension-suffix) \
	    $(LDFLAGS) $(GMP_LIB)

clean:
	rm -f *.so
