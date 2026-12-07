#include "common.hpp"

#include <sycl/ext/oneapi/matrix/matrix.hpp>

int main(int argc, char **argv) {
    try {
        const options opt = parse_options(argc, argv);
        if ((opt.m % 8) != 0 || (opt.n % 16) != 0 || (opt.k % 16) != 0) {
            throw std::invalid_argument("joint_matrix FP16 requires M multiple of 8, N multiple of 16, and K multiple of 16");
        }

        sycl::queue queue = make_queue();
        const std::size_t count_a = opt.m * opt.k;
        const std::size_t count_b = opt.k * opt.n;
        const std::size_t count_c = opt.m * opt.n;

        std::vector<sycl::half> ha(count_a), hb(count_b);
        std::vector<float> hc(count_c);
        for (std::size_t i = 0; i < count_a; ++i) {
            ha[i] = static_cast<sycl::half>(random_float(i, 17));
        }
        for (std::size_t i = 0; i < count_b; ++i) {
            hb[i] = static_cast<sycl::half>(random_float(i, 101));
        }

        sycl::half *a = sycl::malloc_device<sycl::half>(count_a, queue);
        sycl::half *b = sycl::malloc_device<sycl::half>(count_b, queue);
        float *c = sycl::malloc_device<float>(count_c, queue);
        if (!a || !b || !c) {
            throw std::runtime_error("device allocation failed");
        }

        // copy memory H -> D
        queue.memcpy(a, ha.data(), count_a * sizeof(sycl::half)).wait_and_throw();
        queue.memcpy(b, hb.data(), count_b * sizeof(sycl::half)).wait_and_throw();

        // XMX hardware tile shape
        constexpr std::size_t m_tile = 8;
        constexpr std::size_t n_tile = 16;
        constexpr std::size_t k_tile = 16;
        constexpr std::size_t sg_size = 16;

        // Register blocking per sub-group: each sub-group computes (sg_m_tiles * m_tile) x (sg_n_tiles * n_tile)
        constexpr std::size_t sg_m_tiles = 4; // 32 rows per sub-group
        constexpr std::size_t sg_n_tiles = 2; // 32 cols per sub-group
        constexpr std::size_t sg_m = sg_m_tiles * m_tile;
        constexpr std::size_t sg_n = sg_n_tiles * n_tile;

        // Work-group tile shape cached in SLM (local memory)
        constexpr std::size_t wg_sgs_m = 4;
        constexpr std::size_t wg_sgs_n = 4;
        constexpr std::size_t sgs_per_wg = wg_sgs_m * wg_sgs_n; // 16 sub-groups
        constexpr std::size_t wg_size = sgs_per_wg * sg_size;  // 256 work-items

        constexpr std::size_t wg_m = wg_sgs_m * sg_m; // 128
        constexpr std::size_t wg_n = wg_sgs_n * sg_n; // 128
        constexpr std::size_t wg_k = 32;              // 2 * k_tile

        // VNNI packing factor for FP16 (2 x FP16 = 32-bit word)
        constexpr std::size_t vnni_factor = 2;
        constexpr std::size_t slm_b_stride = wg_n * vnni_factor;

        // Vectorized copy width (128-bit = 8 FP16 elements)
        constexpr std::size_t vec_width = 8;
        using vec_t = sycl::vec<sycl::half, vec_width>;

        const std::size_t wg_count_m = (opt.m + wg_m - 1) / wg_m;
        const std::size_t wg_count_n = (opt.n + wg_n - 1) / wg_n;
        const std::size_t wg_count = wg_count_m * wg_count_n;
        const std::size_t gb_size = wg_count * wg_size;

        using namespace sycl::ext::oneapi::experimental::matrix;
        using a_matrix = joint_matrix<sycl::sub_group,
                                      sycl::half,
                                      use::a,
                                      m_tile,
                                      k_tile,
                                      layout::row_major>;
        using b_matrix = joint_matrix<sycl::sub_group,
                                      sycl::half,
                                      use::b,
                                      k_tile,
                                      n_tile,
                                      layout::ext_intel_packed>;
        using c_matrix = joint_matrix<sycl::sub_group,
                                      float,
                                      use::accumulator,
                                      m_tile,
                                      n_tile,
                                      layout::dynamic>;

        auto submit = [&]() {
            return queue.submit([&](sycl::handler &handler) {
                // Shared Local Memory (SLM) for A (row-major) and B (VNNI packed)
                sycl::local_accessor<sycl::half, 1> slm_a(sycl::range<1>(wg_m * wg_k), handler);
                sycl::local_accessor<sycl::half, 1> slm_b(sycl::range<1>((wg_k / vnni_factor) * slm_b_stride), handler);

                handler.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(gb_size), sycl::range<1>(wg_size)),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_size)]] {
                        const auto wg = item.get_group();
                        const sycl::sub_group sg = item.get_sub_group();

                        const std::size_t wg_id = item.get_group(0);
                        const std::size_t local_id = item.get_local_id(0);
                        const std::size_t sg_id = sg.get_group_linear_id();

                        // Map work-group to output C block [wg_row, wg_col]
                        const std::size_t wg_row = (wg_id / wg_count_n) * wg_m;
                        const std::size_t wg_col = (wg_id % wg_count_n) * wg_n;

                        // Map sub-group inside work-group to its local tile [sg_row, sg_col]
                        const std::size_t sg_row = (sg_id / wg_sgs_n) * sg_m;
                        const std::size_t sg_col = (sg_id % wg_sgs_n) * sg_n;

                        // Local-space multi_ptrs for joint_matrix_load
                        auto slm_a_ptr = slm_a.get_multi_ptr<sycl::access::decorated::no>();
                        auto slm_b_ptr = slm_b.get_multi_ptr<sycl::access::decorated::no>();

                        // Initialize accumulator tiles in registers
                        c_matrix tile_c[sg_m_tiles][sg_n_tiles];
#pragma unroll
                        for (std::size_t mi = 0; mi < sg_m_tiles; ++mi) {
#pragma unroll
                            for (std::size_t ni = 0; ni < sg_n_tiles; ++ni) {
                                joint_matrix_fill(sg, tile_c[mi][ni], 0.0f);
                            }
                        }

                        constexpr std::size_t a_vecs_per_row = wg_k / vec_width;
                        constexpr std::size_t b_vecs_per_row = wg_n / vec_width;
                        constexpr std::size_t a_total_vecs = (wg_m * wg_k) / vec_width;
                        constexpr std::size_t b_total_pairs = (wg_k / vnni_factor) * b_vecs_per_row;

                        // Loop over K in chunks of wg_k
                        for (std::size_t k_base = 0; k_base < opt.k; k_base += wg_k) {
                            // 1. Collaboratively load A tile (wg_m x wg_k) from global memory to SLM
                            for (std::size_t idx = local_id; idx < a_total_vecs; idx += wg_size) {
                                const std::size_t r = idx / a_vecs_per_row;
                                const std::size_t c_vec = (idx % a_vecs_per_row) * vec_width;
                                const std::size_t gr = wg_row + r;
                                const std::size_t gk = k_base + c_vec;

                                vec_t val(sycl::half(0.0f));
                                if (gr < opt.m && gk < opt.k) {
                                    val.load(0, make_global_multi_ptr(a + gr * opt.k + gk));
                                }
                                val.store(0, slm_a_ptr + r * wg_k + c_vec);
                            }

                            // 2. Collaboratively load B tile (wg_k x wg_n) and pack into VNNI layout in SLM
                            for (std::size_t idx = local_id; idx < b_total_pairs; idx += wg_size) {
                                const std::size_t k_pair = idx / b_vecs_per_row;
                                const std::size_t c_vec = (idx % b_vecs_per_row) * vec_width;
                                const std::size_t gk0 = k_base + k_pair * vnni_factor;
                                const std::size_t gk1 = gk0 + 1;
                                const std::size_t gc = wg_col + c_vec;

                                vec_t v0(sycl::half(0.0f));
                                vec_t v1(sycl::half(0.0f));
                                if (gc < opt.n) {
                                    if (gk0 < opt.k) {
                                        v0.load(0, make_global_multi_ptr(b + gk0 * opt.n + gc));
                                    }
                                    if (gk1 < opt.k) {
                                        v1.load(0, make_global_multi_ptr(b + gk1 * opt.n + gc));
                                    }
                                }

                                const vec_t packed0(v0[0], v1[0], v0[1], v1[1], v0[2], v1[2], v0[3], v1[3]);
                                const vec_t packed1(v0[4], v1[4], v0[5], v1[5], v0[6], v1[6], v0[7], v1[7]);
                                const std::size_t dst_off = k_pair * slm_b_stride + c_vec * vnni_factor;
                                packed0.store(0, slm_b_ptr + dst_off);
                                packed1.store(0, slm_b_ptr + dst_off + vec_width);
                            }

                            // Wait for all work-items in the work-group to finish populating SLM
                            sycl::group_barrier(wg);

                            // 3. Compute matrix multiply-accumulate from SLM using XMX joint_matrix
#pragma unroll
                            for (std::size_t kk = 0; kk < wg_k; kk += k_tile) {
                                a_matrix tile_a[sg_m_tiles];
#pragma unroll
                                for (std::size_t mi = 0; mi < sg_m_tiles; ++mi) {
                                    const std::size_t a_off = (sg_row + mi * m_tile) * wg_k + kk;
                                    joint_matrix_load(sg, tile_a[mi], slm_a_ptr + a_off, wg_k);
                                }

#pragma unroll
                                for (std::size_t ni = 0; ni < sg_n_tiles; ++ni) {
                                    b_matrix tile_b;
                                    const std::size_t b_off = (kk / vnni_factor) * slm_b_stride + (sg_col + ni * n_tile) * vnni_factor;
                                    joint_matrix_load(sg, tile_b, slm_b_ptr + b_off, slm_b_stride);
#pragma unroll
                                    for (std::size_t mi = 0; mi < sg_m_tiles; ++mi) {
                                        joint_matrix_mad(sg, tile_c[mi][ni], tile_a[mi], tile_b, tile_c[mi][ni]);
                                    }
                                }
                            }

                            // Ensure all sub-groups finish reading SLM before next K chunk overwrites it
                            sycl::group_barrier(wg);
                        }

                        // 4. Store accumulator tiles back to global memory C
#pragma unroll
                        for (std::size_t mi = 0; mi < sg_m_tiles; ++mi) {
                            const std::size_t out_row = wg_row + sg_row + mi * m_tile;
                            if (out_row < opt.m) {
#pragma unroll
                                for (std::size_t ni = 0; ni < sg_n_tiles; ++ni) {
                                    const std::size_t out_col = wg_col + sg_col + ni * n_tile;
                                    if (out_col < opt.n) {
                                        float *c_ptr = c + out_row * opt.n + out_col;
                                        joint_matrix_store(sg,
                                                           tile_c[mi][ni],
                                                           make_global_multi_ptr(c_ptr),
                                                           opt.n,
                                                           layout::row_major);
                                    }
                                }
                            }
                        }
                    });
            });
        };

        // warm up
        for (int i = 0; i < 5; ++i) {
            submit().wait_and_throw();
        }

        // benchmark
        std::vector<double> times;
        for (int i = 0; i < opt.runs; ++i) {
            sycl::event event = submit();
            event.wait_and_throw();
            const auto start = event.get_profiling_info<sycl::info::event_profiling::command_start>();
            const auto end = event.get_profiling_info<sycl::info::event_profiling::command_end>();
            times.push_back((end - start) * 1e-9);
        }

        // D -> H
        queue.memcpy(hc.data(), c, count_c * sizeof(float)).wait_and_throw();
        const std::vector<float> reference_a(ha.begin(), ha.end());
        const std::vector<float> reference_b(hb.begin(), hb.end());
        validate(hc.data(), make_reference(reference_a, reference_b, opt.m, opt.n, opt.k), count_c);

        const double seconds = median(times);
        const double gflops = 2.0 * opt.m * opt.n * opt.k / seconds / 1e9;
        std::cout << std::fixed << std::setprecision(3)
                  << "Joint-matrix GEMM SLM-opt (FP16 input, FP32 accumulator/output): " << opt.m << "x" << opt.k << " * "
                  << opt.k << "x" << opt.n << ", median=" << seconds * 1000
                  << " ms, " << gflops << " GFLOPS, PASS\n";

        sycl::free(a, queue);
        sycl::free(b, queue);
        sycl::free(c, queue);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
