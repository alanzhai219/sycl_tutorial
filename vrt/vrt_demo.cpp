#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace syclexp = sycl::ext::oneapi::experimental;
namespace intelexp = sycl::ext::intel::experimental;

// A register-heavy ESIMD kernel whose live working set sits around ~160-180 GRFs (10-11.5 KB):
//   - On grf_size<128> (8 KB GRF): overflows 128 GRFs -> triggers register spill to scratch memory.
//   - On grf_size<256> (16 KB GRF): zero spill, but occupancy is halved to 4 threads/XVE.
//   - On grf_size_automatic:
//       * Xe2 (BMG/LNL): IGC picks 128 or 256 GRFs.
//       * Xe3 (Panther Lake, VRT): IGC can pick intermediate GRF sizes (e.g. 160/192 GRF),
//         avoiding spill while keeping more concurrent threads/XVE to hide memory latency.

enum class GrfMode {
    Fixed128,
    Fixed256,
    AutoVRT,
};

template <GrfMode Mode, int ACC_TILES = 4>
struct esimd_vrt_kernel {
    const float * a;
    const float * b;
    float *       c;
    int           n_iters;
    int           stride;

    // Declare compile-time GRF property on the kernel functor
    auto get(syclexp::properties_tag) const {
        if constexpr (Mode == GrfMode::Fixed128) {
            return syclexp::properties{ intelexp::grf_size<128> };
        } else if constexpr (Mode == GrfMode::Fixed256) {
            return syclexp::properties{ intelexp::grf_size<256> };
        } else {
            return syclexp::properties{ intelexp::grf_size_automatic };
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        constexpr int VL = 64; // 64 floats = 256 bytes = 4 x 64B GRFs per tile

        const int gid  = it.get_global_id(0);
        const int base = gid * VL;

        // Live accumulator tiles: ACC_TILES * 4 * 4 = 64 GRFs (4 KB) when ACC_TILES = 4
        simd<float, VL> acc0[ACC_TILES];
        simd<float, VL> acc1[ACC_TILES];
        simd<float, VL> acc2[ACC_TILES];
        simd<float, VL> acc3[ACC_TILES];

#pragma unroll
        for (int t = 0; t < ACC_TILES; ++t) {
            acc0[t] = 0.0f;
            acc1[t] = 0.0f;
            acc2[t] = 0.0f;
            acc3[t] = 0.0f;
        }

        // Prefetch & compute loop that keeps ~150-180 GRFs live simultaneously
        for (int k = 0; k < n_iters; ++k) {
            const int off = k * stride + base;
            simd<float, VL> va[ACC_TILES];
            simd<float, VL> vb[ACC_TILES];

#pragma unroll
            for (int t = 0; t < ACC_TILES; ++t) {
                va[t] = block_load<float, VL>(a + off + t * VL);
                vb[t] = block_load<float, VL>(b + off + t * VL);
            }

#pragma unroll
            for (int t = 0; t < ACC_TILES; ++t) {
                simd<float, VL> v0 = va[t];
                simd<float, VL> v1 = vb[t];
                simd<float, VL> v2 = v0 * 0.5f + 1.0f;
                simd<float, VL> v3 = v1 * 0.25f - 0.5f;
                acc0[t] += v0 * v1;
                acc1[t] += v0 * v3;
                acc2[t] += v2 * v1;
                acc3[t] += v2 * v3;
            }
        }

        simd<float, VL> out = 0.0f;
#pragma unroll
        for (int t = 0; t < ACC_TILES; ++t) {
            out += acc0[t] + acc1[t] + acc2[t] + acc3[t];
        }
        block_store<float, VL>(c + base, out);
    }
};

template <GrfMode Mode>
double bench_mode(sycl::queue & q, const char * name,
                  const float * d_a, const float * d_b, float * d_c,
                  int n_threads, int n_iters, int stride,
                  const std::vector<float> & ref) {
    constexpr int VL     = 64;
    constexpr int WARMUP = 5;
    constexpr int RUNS   = 30;

    const sycl::nd_range<1> range(n_threads, 8);
    esimd_vrt_kernel<Mode> kernel{ d_a, d_b, d_c, n_iters, stride };

    for (int i = 0; i < WARMUP; ++i) {
        q.parallel_for(range, kernel);
    }
    q.wait();

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < RUNS; ++i) {
        q.parallel_for(range, kernel);
    }
    q.wait();
    auto t1 = std::chrono::steady_clock::now();

    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / RUNS;

    // Verify result against reference
    std::vector<float> h_c((size_t) n_threads * VL);
    q.memcpy(h_c.data(), d_c, h_c.size() * sizeof(float)).wait();
    float max_err = 0.0f;
    for (size_t i = 0; i < h_c.size(); ++i) {
        max_err = std::fmax(max_err, std::fabs(h_c[i] - ref[i]));
    }

    // Bytes read per run: n_threads * n_iters * 2 arrays * 4 tiles * 64 floats * 4B
    const double bytes = (double) n_threads * n_iters * 2.0 * 4.0 * VL * sizeof(float);
    const double gbps  = bytes / (ms * 1e6);
    std::printf("%-22s : %8.3f ms | %8.2f GB/s | max_err = %.3e\n", name, ms, gbps, max_err);
    return ms;
}

int main() {
    sycl::queue q{ sycl::gpu_selector_v };
    std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    constexpr int VL        = 64;
    constexpr int ACC_TILES = 4;
    const int     n_threads = 16384; // 16384 ESIMD threads
    const int     n_iters   = 64;
    const int     stride    = (n_threads + ACC_TILES) * VL;
    const size_t  in_elems  = (size_t) n_iters * stride;
    const size_t  out_elems = (size_t) n_threads * VL;

    std::vector<float> h_a(in_elems);
    std::vector<float> h_b(in_elems);
    for (size_t i = 0; i < in_elems; ++i) {
        h_a[i] = 0.001f * (float) ((i % 17) + 1);
        h_b[i] = 0.002f * (float) ((i % 13) + 1);
    }

    // Compute CPU reference for a quick correctness check
    std::vector<float> ref(out_elems, 0.0f);
    for (int gid = 0; gid < n_threads; ++gid) {
        const int base = gid * VL;
        for (int k = 0; k < n_iters; ++k) {
            const int off = k * stride + base;
            for (int t = 0; t < ACC_TILES; ++t) {
                for (int lane = 0; lane < VL; ++lane) {
                    const float v0 = h_a[off + t * VL + lane];
                    const float v1 = h_b[off + t * VL + lane];
                    const float v2 = v0 * 0.5f + 1.0f;
                    const float v3 = v1 * 0.25f - 0.5f;
                    ref[base + lane] += v0 * v1 + v0 * v3 + v2 * v1 + v2 * v3;
                }
            }
        }
    }

    float * d_a = sycl::malloc_device<float>(in_elems, q);
    float * d_b = sycl::malloc_device<float>(in_elems, q);
    float * d_c = sycl::malloc_device<float>(out_elems, q);
    q.memcpy(d_a, h_a.data(), in_elems * sizeof(float));
    q.memcpy(d_b, h_b.data(), in_elems * sizeof(float));
    q.wait();

    std::printf("\nBenchmarking 3 GRF allocation modes (same ESIMD kernel):\n");
    bench_mode<GrfMode::Fixed128>(q, "grf_size<128>",      d_a, d_b, d_c, n_threads, n_iters, stride, ref);
    bench_mode<GrfMode::Fixed256>(q, "grf_size<256>",      d_a, d_b, d_c, n_threads, n_iters, stride, ref);
    bench_mode<GrfMode::AutoVRT> (q, "grf_size_automatic", d_a, d_b, d_c, n_threads, n_iters, stride, ref);

    sycl::free(d_a, q);
    sycl::free(d_b, q);
    sycl::free(d_c, q);
    return 0;
}
