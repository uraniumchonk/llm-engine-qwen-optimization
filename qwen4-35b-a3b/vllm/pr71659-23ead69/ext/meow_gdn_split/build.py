# E105f: build meow_gdn_split.cu into <vllm>/model_executor/layers/mamba/gdn/_meow_gdn_split.so, the file
# meow_gdn_split.py loads when VLLM_MEOW_GDN_SPLIT=1. CPU only: no GPU is needed to build.
#
# Usage: CUDA_HOME=<toolkit root with bin/nvcc> <engine venv>/bin/python build.py <vllm package dir> [--build DIR] [-v]
#   <vllm package dir> is the patched `vllm/` folder the engine imports (a source checkout's vllm/, or
#   site-packages/vllm). Use the engine's own python: the library links against its torch.
#   Flags: the GDN decode kernel's own (-O3, --use_fast_math), SM86 only (TORCH_CUDA_ARCH_LIST=8.6).
#   Ours: torch 2.14.0+cu132 with CUDA_HOME = <venv>/lib/python3.12/site-packages/nvidia/cu13 (the CUDA 13.2 pip
#   packages). Other GPUs need the arch list changed; the kernel was written and checked for SM86 only.
import argparse
import os
import shutil
import tempfile

ap = argparse.ArgumentParser()
ap.add_argument("vllm_dir")
ap.add_argument("--build", default=None, help="build directory (default: a new temporary one)")
ap.add_argument("-v", action="store_true")
a = ap.parse_args()
if not os.environ.get("CUDA_HOME"):
    raise SystemExit("set CUDA_HOME to the CUDA toolkit root (bin/nvcc)")
dst_dir = os.path.join(os.path.abspath(a.vllm_dir), "model_executor", "layers", "mamba", "gdn")
if not os.path.exists(os.path.join(dst_dir, "meow_gdn_split.py")):
    raise SystemExit(f"{dst_dir} has no meow_gdn_split.py: apply the series (E105f) first")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")
os.environ.setdefault("MAX_JOBS", "4")

from torch.utils import cpp_extension  # noqa: E402

src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "meow_gdn_split.cu")
build = a.build or tempfile.mkdtemp(prefix="meow_gdn_split_")
os.makedirs(build, exist_ok=True)
cpp_extension.load(
    name="_meow_gdn_split",
    sources=[src],
    extra_cflags=["-O3", "-std=c++20"],
    extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++20", "--expt-relaxed-constexpr", "-lineinfo"],
    build_directory=build,
    is_python_module=False,
    verbose=a.v,
)
dst = os.path.join(dst_dir, "_meow_gdn_split.so")
shutil.copy2(os.path.join(build, "_meow_gdn_split.so"), dst)
print("built", dst, os.path.getsize(dst), "bytes")
