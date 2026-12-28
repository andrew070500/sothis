"""Print the path of the nvcc that NVIDIA's pip package installed (nothing if there is none)."""

import sys
from pathlib import Path

for folder in sys.path:
    found = sorted(Path(folder or ".").glob("nvidia/cu*/bin/nvcc"))
    if found:
        print(found[-1])
        break
