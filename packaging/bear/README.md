# sothis-bear

Builds [BeAR](https://github.com/NewStrangeWorlds/BeAR), the Bern Atmospheric
Retrieval code (Kitzmann et al.), as a Python module for `sothis retrieve`:

```bash
pip install ./packaging/bear        # from the SOTHIS folder, a few minutes
```

BeAR itself is not changed and not copied here: `CMakeLists.txt` downloads a
fixed version of it and of the libraries it needs. BeAR's own build expects an
installed CUDA toolkit and a Fortran compiler; this one takes NVIDIA's compiler
from pip packages (only while building) and leaves MultiNest out, because SOTHIS
does the sampling in Python.

- Linux only. Needs a C++17 compiler (`g++`), and a connection to pypi.org, github.com and gitlab.com.
- No GPU is needed, neither to build nor to run. With an NVIDIA GPU (Turing or newer)
  the driver has to be version 580 or newer.
- `SOTHIS_NVCC=/path/to/nvcc` uses an installed CUDA 13 toolkit instead.
- The adding-doubling scheme works on the CPU only (on a GPU it would need the
  500 MB cuBLAS library). SOTHIS uses short characteristics.

BeAR is published under the GPL v3; its licence is installed with the module.
