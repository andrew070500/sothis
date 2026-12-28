// Stands in for BeAR's adding_doubling_kernels.cu, which needs cuBLAS (500 MB).
// The adding-doubling scheme then runs on the CPU only.
#include "radiative_transfer/adding_doubling/adding_doubling.h"
#include "additional/exceptions.h"

#include <string>

namespace bear {

AddingDoubling::~AddingDoubling() {}

void AddingDoubling::calcSpectrumGPU(
  const Atmosphere&, float*, float*, float*, float*, float*, const double, float*)
{
  throw InvalidInput(
    std::string("AddingDoubling::calcSpectrumGPU"),
    "The adding-doubling scheme is not available on the GPU in the BeAR build of SOTHIS. "
    "Use scm, toon or dda, or run on the CPU.\n");
}

}
