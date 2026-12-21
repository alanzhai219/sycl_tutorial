#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace syclexp  = sycl::ext::oneapi::experimental;
namespace intelexp = sycl::ext::intel::experimental;
using namespace sycl::ext::oneapi::experimental::matrix;

// =============================================================================
// Xe2 GRF Practical Programming Demo (SYCL joint_matrix FP16 -> FP32 GEMM)
//
// Xe2 hardware constants:
//   - 1 GRF = 64 Bytes (512-bit), native SIMD width = 16 (sub_group size = 16)
//   - 1 XVE = 64 KB = 1024 GRFs
//       * 128 GRF mode -> up to 8 threads / XVE (8 KB / thread)
//       * 256 GRF mode -> up to 4 threads / XVE (16 KB / thread)
//
// Single XMX tile GRF cost (m=8, n=16, k=16):
//   - c_matrix (8x16 FP32) = 512 B = 8 GRFs
//   - a_matrix (8x16 FP16) = 256 B = 4 GRFs
//   - b_matrix (16x16 FP16)= 512 B = 8 GRFs
//
// Register blocking budget per SIMD16 sub_group (TM x TN output tiles):
//   Total matrix GRFs = TM*TN*8 (C) + TM*4 (A) + TN*8 (B)
//     - 1x1 (8x16)  :  20 GRFs -> under-utilized, zero A/B reuse
//     - 2x2 (16x32) :  56 GRFs -> safe in 128 GRF (8 threads/XVE), 2x reuse
//     - 4x4 (32x64) : 176 GRFs -> SPILLS in 128 GRF; fits cleanly in 256 GRF
//                                 with ~80 GRFs headroom and 4x A/B reuse!
// =============================================================================

enum class GrfPolicy {
    Fixed128,
    Fixed256,
    Auto,
};

template <std::size_t TM, std::size_t TN, GrfPolicy Policy>
struct Xe2GrfGemmKernel {
    const sycl::half *a;
    const sycl::half *b;
    float            *c;
    std::size_t       M;
    std::size_t       N;
    std::size_t       K;

    static constexpr std::size_t m_tile  = 8;
    static constexpr std::size_t n_tile  = 16;
    static constexpr std::size_t k_tile  = 16;
    static constexpr std::size_t sg_size = 16;

    // Declare compile-time sub-group size and GRF allocation policy on the kernel functor
    auto get(syclexp::properties_tag) const {
        if constexpr (Policy == GrfPolicy::Fixed128) {
            return syclexp::properties{ syclexp::sub_group_size<sg_size>, intelexp::grf_size<128> };
        } else if constexpr (Policy == GrfPolicy::Fixed256) {
            return syclexp::properties{ syclexp::sub_group_size<sg_size>, intelexp::grf_size<256> };
        } else {
            return syclexp::properties{ syclexp::sub_group_size<sg_size>, intelexp::grf_size_automatic };
        }
    }

    void operator()(sycl::nd_item<2> item) const {
        using a_mat = joint_matrix<sycl::sub_group, sycl::half, use::a, m_tile, k_tile, layout::row_major>;
        using b_mat = joint_matrix<sycl::sub_group, sycl::half, use::b, k_tile, n_tile, layout::row_major>;
        using c_mat = joint_matrix<sycl::sub_group, float, use::accumulator, m_tile, n_tile, layout::dynamic>;

        sycl::sub_group sg = item.get_sub_group();

        // Each sub-group owns a (TM * m_tile) x (TN * n_tile) output block of C
        const std::size_t sg_row = item.get_global_id(0);
        const std::size_t sg_col = item.get_global_id(1) / sg_size;
        const std::size_t row0   = sg_row * (TM * m_tile);
        const std::size_t col0   = sg_col * (TN * n_tile);
        if (row0 >= M || col0 >= N) {
            return;
        }

        // 1. Keep C accumulators resident in GRF (TM * TN * 8 GRFs)
        c_mat tile_c[TM][TN];
#pragma unroll
        for (std::size_t m = 0; m < TM; ++m) {
#pragma unroll
            for (std::size_t n = 0; n < TN; ++n) {
                joint_matrix_fill(sg, tile_c[m][n], 0.0f);
            }
        }

        // 2. K-loop: declare tile_a / tile_b inside the loop to minimize live range
        for (std::size_t k = 0; k < K; k += k_tile) {
            a_mat tile_a[TM]; // TM * 4 GRFs
            b_mat tile_b[TN]; // TN * 8 GRFs

#pragma unroll
            for (std::size_t m = 0; m < TM; ++m) {
                const sycl::half *a_ptr = a + (row0 + m * m_tile) * K + k;
                joint_matrix_load(
                    sg, tile_a[m],
                    sycl::address_space_cast<sycl::access::address_space::global_space,
                                             sycl::access::decorated::no>(a_ptr),
                    K);
            }

#pragma unroll
            for (std::size_t n = 0; n < TN; ++n) {
                const sycl::half *b_ptr = b + k * N + (col0 + n * n_tile);
                joint_matrix_load(
                    sg, tile_b[n],
                    sycl::address_space_cast<sycl::access::address_space::global_space,
                                             sycl::access::decorated::no>(b_ptr),
                    N);
            }

            // 3. Outer-product issue order avoids back-to-back RAW stalls on the same tile_c[m][n]
#pragma unroll
            for (std::size_t m = 0; m < TM; ++m) {
#pragma unroll
                for (std::size_t n = 0; n < TN; ++n) {
                    joint_matrix_mad(sg, tile_c[m][n], tile_a[m], tile_b[n], tile_c[m][n]);
                }
            }
        }

        // 4. Store C block back to global memory
#pragma unroll
        for (std::size_t m = 0; m < TM; ++m) {
#pragma unroll
            for (std::size_t n = 0; n < TN; ++n) {
                float *c_ptr = c + (row0 + m * m_tile) * N + (col0 + n * n_tile);
                joint_matrix_store(
                    sg, tile_c[m][n],
                    sycl::address_space_cast<sycl::access::address_space::global_space,
                                             sycl::access::decorated::no>(c_ptr),
                    N, layout::row_major);
            }
        }
    }
};

struct SampleRef {
    std::size_t row;
    std::size_t col;
    float       expected;
};

template <std::size_t TM, std::size_t TN, GrfPolicy Policy, std::size_t WG_SG_M, std::size_t WG_SG_N>
void run_benchmark(sycl::queue &q,
                   const char *label,
                   const sycl::half *d_a,
                   const sycl::half *d_b,
                   float *d_c,
                   std::size_t M,
                   std::size_t N,
                   std::size_t K,
                   const std::vector<SampleRef> &samples) {
    constexpr std::size_t m_tile  = 8;
    constexpr std::size_t n_tile  = 16;
    constexpr std::size_t sg_size = 16;

    const std::size_t sgs_m = (M + TM * m_tile - 1) / (TM * m_tile);
    const std::size_t sgs_n = (N + TN * n_tile - 1) / (TN * n_tile);

    const std::size_t global_m = ((sgs_m + WG_SG_M - 1) / WG_SG_M) * WG_SG_M;
    const std::size_t global_n = ((sgs_n + WG_SG_N - 1) / WG_SG_N) * WG_SG_N * sg_size;

    const sycl::nd_range<2> range({ global_m, global_n }, { WG_SG_M, WG_SG_N * sg_size });
    Xe2GrfGemmKernel<TM, TN, Policy> kernel{ d_a, d_b, d_c, M, N, K };

    constexpr int WARMUP = 5;
    constexpr int RUNS   = 20;

    for (int i = 0; i < WARMUP; ++i) {
        q.parallel_for(range, kernel);
    }
    q.wait_and_throw();

    std::vector<double> times_ms;
    times_ms.reserve(RUNS);
    for (int i = 0; i < RUNS; ++i) {
        sycl::event ev = q.parallel_for(range, kernel);
        ev.wait_and_throw();
        const auto start = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
        const auto end   = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
        times_ms.push_back((end - start) * 1e-6);
    }

    std::sort(times_ms.begin(), times_ms.end());
    const double median_ms = times_ms[times_ms.size() / 2];
    const double tflops    = (2.0 * M * N * K) / (median_ms * 1e-3) / 1e12;

    // Validate sampled outputs across the full matrix
    std::vector<float> h_c(M * N);
    q.memcpy(h_c.data(), d_c, h_c.size() * sizeof(float)).wait_and_throw();
    float max_err = 0.0f;
    for (const auto &s : samples) {
        max_err = std::fmax(max_err, std::fabs(h_c[s.row * N + s.col] - s.expected));
    }

    constexpr std::size_t est_grf = TM * TN * 8 + TM * 4 + TN * 8;
    std::printf("%-36s | est=%3zu GRF | %7.3f ms | %6.2f TFLOPS | max_err=%.2e (%s)\n",
                label, est_grf, median_ms, tflops, max_err, max_err < 1e-2f ? "PASS" : "FAIL");
}

int main(int argc, char **argv) {
    try {
        const std::size_t M = (argc > 1) ? std::stoull(argv[1]) : 2048;
        const std::size_t N = (argc > 2) ? std::stoull(argv[2]) : 2048;
        const std::size_t K = (argc > 3) ? std::stoull(argv[3]) : 2048;

        if ((M % 32) != 0 || (N % 64) != 0 || (K % 16) != 0) {
            throw std::invalid_argument("Require M % 32 == 0, N % 64 == 0, K % 16 == 0");
        }

        sycl::queue q{ sycl::gpu_selector_v, sycl::property::queue::enable_profiling{} };
        std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        std::printf("GEMM  : %zux%zu * %zux%zu (FP16 -> FP32, Xe2 SIMD16 XMX)\n\n", M, K, K, N);

        std::vector<sycl::half> h_a(M * K);
        std::vector<sycl::half> h_b(K * N);
        for (std::size_t i = 0; i < h_a.size(); ++i) {
            h_a[i] = static_cast<sycl::half>(0.01f * static_cast<float>((i % 19) - 9));
        }
        for (std::size_t i = 0; i < h_b.size(); ++i) {
            h_b[i] = static_cast<sycl::half>(0.01f * static_cast<float>((i % 17) - 8));
        }

        // Compute deterministic CPU reference at 512 strided coordinates
        std::vector<SampleRef> samples;
        samples.reserve(512);
        for (std::size_t i = 0; i < 512; ++i) {
            const std::size_t r = (i * 131) % M;
            const std::size_t c = (i * 257) % N;
            float acc = 0.0f;
            for (std::size_t k = 0; k < K; ++k) {
                acc += static_cast<float>(h_a[r * K + k]) * static_cast<float>(h_b[k * N + c]);
            }
            samples.push_back({ r, c, acc });
        }

        sycl::half *d_a = sycl::malloc_device<sycl::half>(M * K, q);
        sycl::half *d_b = sycl::malloc_device<sycl::half>(K * N, q);
        float      *d_c = sycl::malloc_device<float>(M * N, q);
        q.memcpy(d_a, h_a.data(), h_a.size() * sizeof(sycl::half));
        q.memcpy(d_b, h_b.data(), h_b.size() * sizeof(sycl::half));
        q.wait_and_throw();

        // 1. Baseline: 1x1 tile, 1 SG/WG, 128 GRF (zero reuse, low occupancy)
        run_benchmark<1, 1, GrfPolicy::Fixed128, 1, 1>(
            q, "1x1 (8x16)  WG=1x1  GRF=128", d_a, d_b, d_c, M, N, K, samples);

        // 2. 128-GRF sweet spot: 2x2 tile, 16 SGs/WG (56 GRF, zero spill, 8 threads/XVE)
        run_benchmark<2, 2, GrfPolicy::Fixed128, 4, 4>(
            q, "2x2 (16x32) WG=4x4  GRF=128", d_a, d_b, d_c, M, N, K, samples);

        // 3. Anti-pattern: 4x4 tile forced into 128 GRF (176 GRF -> SPILL!)
        run_benchmark<4, 4, GrfPolicy::Fixed128, 4, 4>(
            q, "4x4 (32x64) WG=4x4  GRF=128 [SPILL]", d_a, d_b, d_c, M, N, K, samples);

        // 4. 256-GRF sweet spot: 4x4 tile in 256 GRF (176 GRF, zero spill, 4x reuse)
        run_benchmark<4, 4, GrfPolicy::Fixed256, 4, 4>(
            q, "4x4 (32x64) WG=4x4  GRF=256", d_a, d_b, d_c, M, N, K, samples);

        // 5. Auto / VRT: 4x4 tile with grf_size_automatic
        run_benchmark<4, 4, GrfPolicy::Auto, 4, 4>(
            q, "4x4 (32x64) WG=4x4  GRF=Auto", d_a, d_b, d_c, M, N, K, samples);

        sycl::free(d_a, q);
        sycl::free(d_b, q);
        sycl::free(d_c, q);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
