#!/usr/bin/env bash
set -euo pipefail

source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true

MODE="${1:-jit}"

case "$MODE" in
  jit)
    echo "==> Building JIT binary..."
    icpx -fsycl -O3 vrt_demo.cpp -o vrt_demo
    echo "==> Running vrt_demo..."
    ./vrt_demo
    ;;
  aot-bmg)
    echo "==> Building AOT for Battlemage (Xe2: bmg_g21) with IGC verbose stats..."
    icpx -fsycl -O3 -fsycl-targets=intel_gpu_bmg_g21 -Xs "-v" vrt_demo.cpp -o vrt_demo_bmg
    ;;
  aot-ptl)
    echo "==> Building AOT for Panther Lake (Xe3: ptl_h) with IGC verbose stats..."
    icpx -fsycl -O3 -fsycl-targets=intel_gpu_ptl_h -Xs "-v" vrt_demo.cpp -o vrt_demo_ptl
    ;;
  gemm)
    echo "==> Building and running Xe2 GRF joint_matrix GEMM demo..."
    icpx -fsycl -O3 xe2_grf_gemm_demo.cpp -o xe2_grf_gemm_demo
    ./xe2_grf_gemm_demo
    ;;
  *)
    echo "Usage: $0 [jit|aot-bmg|aot-ptl|gemm]"
    exit 1
    ;;
esac
