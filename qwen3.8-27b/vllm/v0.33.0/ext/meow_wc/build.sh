#!/usr/bin/env bash
# E053: build the whole-column Marlin extension -> $OUT/meow_wc.so (op torch.ops.meow_wc.gemm)
# Sources: $SRC = upstream v0.33.0 files (fetch_sources.sh) + the three files written by make_wc.py.
# Flags follow upstream v0.33.0's CMake for Marlin; SASS sm_80 like the wheel (the wheel has no sm_86 Marlin
# cubin, the 3090 runs sm_80 SASS). Compiles one file after the other at nice 10 (about 40 s on our machine).
# usage: CUDA_HOME=<CUDA toolkit root with bin/nvcc> TORCH=<site-packages/torch> [SRC=./src] [OUT=./build] ./build.sh
#   Ours: CUDA_HOME = <venv>/lib/python3.12/site-packages/nvidia/cu13 (the CUDA 13.2 pip packages), torch 2.14.0+cu132.
#   The -I$CUDA_HOME/include/cccl flag below belongs to that layout; drop it for a toolkit that has no such folder.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${CUDA_HOME:?set CUDA_HOME to the CUDA toolkit root (bin/nvcc, lib, include)}"
: "${TORCH:?set TORCH to the torch package folder (include/, lib/)}"
SRC=${SRC:-$HERE/src}; OUT=${OUT:-$HERE/build}
export CUDA_HOME LIBRARY_PATH="$CUDA_HOME/lib" LD_LIBRARY_PATH="$CUDA_HOME/lib"
export PATH="$CUDA_HOME/bin:$PATH"
export NVCC_PREPEND_FLAGS="-I$CUDA_HOME/include/cccl -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"
OBJ=$OUT/obj; mkdir -p "$OBJ"; rm -f "$OUT/BUILD_DONE"
FLAGS=(-O3 -DNDEBUG -std=c++17 --expt-relaxed-constexpr -DENABLE_FP8 -static-global-template-stub=false
       -DUSE_CUDA -DTORCH_TARGET_VERSION=0x020B000000000000ULL -Xcompiler -fPIC,-fvisibility=hidden
       -gencode arch=compute_80,code=sm_80
       -DMARLIN_NAMESPACE_NAME=meowk_wc -DMEOW_NS=meow_wc
       -I$SRC -I$SRC/quantization/marlin -I$TORCH/include)
cd "$OBJ"
nice -n 10 nvcc "${FLAGS[@]}" -c "$SRC/kernels_wc.cu" -o kernels.o --resource-usage 2> kernels.ptxas.txt \
  || { tail -30 kernels.ptxas.txt; exit 1; }
nice -n 10 nvcc "${FLAGS[@]}" -c "$SRC/marlin_wc_host.cu" -o host.o 2> host.log || { tail -30 host.log; exit 1; }
nvcc -shared -cudart shared -o "$OUT/meow_wc.so" kernels.o host.o -L"$TORCH/lib" -ltorch -ltorch_cuda \
  -ltorch_cpu -lc10 -Xlinker -rpath -Xlinker "$TORCH/lib:$CUDA_HOME/lib"
sha256sum "$OUT/meow_wc.so" "$SRC/marlin_wc_host.cu" "$SRC/kernels_wc.cu" "$SRC/kernel_selector.h"
echo "built $OUT/meow_wc.so" | tee "$OUT/BUILD_DONE"
