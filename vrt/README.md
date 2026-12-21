# Intel Xe2 GRF 编程指南与可变 GRF（VRT）示例

本示例位于 `/home/gta/workspace/sycl_tutorial/vrt`，包含：
- `vrt_demo.cpp`：一个寄存器密集型 ESIMD 示例，对比三种 GRF 分配策略的耗时、带宽与正确性。
- `xe2_grf_gemm_demo.cpp`：完整的 SYCL `joint_matrix`（FP16→FP32 XMX）GEMM 实战示例，在同一程序中对比 `1×1` 基线、`2×2`（128 GRF）、`4×4`（128 GRF 触发 Spill）与 `4×4`（256 GRF / Auto）的实测 TFLOPS。
- `build_and_run.sh`：一键 JIT 运行、Xe2/Xe3 AOT 编译及 GEMM 示例运行脚本。

---

## 1. Xe2 GRF 硬件模型与 Xe3 VRT 对比

在 Intel **Xe2**（Battlemage / Lunar Lake）架构中，每个 Xe2-core 包含 8 个 XVE（Vector Engine）和 8 个 XMX（Matrix Engine）。**1 个 `sub_group`（SIMD16）或 1 个 ESIMD work-item 对应 1 个硬件线程**，其寄存器资源受以下硬件参数约束：

| 硬件参数 | Xe2 规格 | 编程含义 |
| :--- | :--- | :--- |
| **单条 GRF 宽度** | **64 Bytes（512-bit）** | 原生对应 **SIMD16**（`16 × FP32 = 64 B`）；标准 SYCL 内核应显式固定 `[[sycl::reqd_sub_group_size(16)]]` |
| **每 XVE 总 GRF 容量** | **64 KB（1024 条 GRF）** | XVE 上所有并发硬件线程平分这 1024 条 GRF |
| **128 GRF 模式（默认）** | 8 KB / 线程 → **最多 8 线程 / XVE** | 并发度高、延迟隐藏强，适合访存密集型内核 |
| **256 GRF 模式（Large GRF）** | 16 KB / 线程 → **最多 4 线程 / XVE** | 单线程寄存器翻倍，适合 GEMM / Attention 等计算密集型内核 |

在 SYCL / ESIMD 中通过 `grf_size_properties.hpp` 可对比三种寄存器分配策略：

| 模式 | SYCL Property | 行为说明 |
| :--- | :--- | :--- |
| 固定 128 GRF | `intelexp::grf_size<128>` | 强制每线程 128 GRF（8 KB），高并发，但活跃寄存器超过 128 会触发 **Register Spill** |
| 固定 256 GRF | `intelexp::grf_size<256>` | 强制每线程 256 GRF（16 KB），避免 spill，但并发线程数减半（4 线程 / XVE） |
| **自动 / VRT** | `intelexp::grf_size_automatic` | 底层传递 `sycl-grf-size = 0`，交由 IGC 自动决策：在 **Xe2** 上自动二选一（128/256），在 **Xe3（Panther Lake）** 上可借助 **VRT（Variable Registers per Thread）** 选取中间档位（如 160/192 GRF），兼顾零 spill 与更高 XVE 占用率 |

> 注：在 oneAPI 2026.1 的 `sycl/ext/intel/experimental/grf_size_properties.hpp` 中，`grf_size<N>` 编译期仅允许 `128` 或 `256`，中间档位（VRT）通过 `grf_size_automatic` 交由 IGC 针对目标架构自动选取。

---

## 2. 如何根据 Xe2 GRF 进行编程

围绕 Xe2 GRF 编程的核心流程是：**定预算 → 算占用 → 控生命周期 → 验 Spill**。

### 步骤 1：确定单线程 GRF 预算

编译器需要为地址指针、循环计数器、消息描述符（send descriptor）和指令调度保留约 **20%–30%** 的寄存器余量：
- **目标 128 GRF 模式**：核心数据（累加器 + 输入缓冲）建议控制在 **90–100 GRF** 以内。
- **目标 256 GRF 模式**：核心数据建议控制在 **190–210 GRF** 以内。

### 步骤 2：按 64 Bytes/GRF 折算数据占用

#### 示例 A：本目录 ESIMD 内核（`vrt_demo.cpp`）
- `VL = 64` 个 `float` = `64 × 4 B = 256 B` = **4 GRF**。
- `ACC_TILES = 4` 时：
  - 4 组累加器 `acc0..acc3[4]`：`4 × 4 × 4 GRF = 64 GRF`（4 KB）
  - 循环内输入缓冲 `va[4]`, `vb[4]`：`2 × 4 × 4 GRF = 32 GRF`（2 KB）
  - 叠加展开后的中间向量 `v0..v3` 与寻址变量，活跃工作集约 **150–180 GRF**（~10–11.5 KB）：
    - 在 `grf_size<128>` 下必然触发 spill；
    - 在 `grf_size<256>` 下零 spill 但占用率减半；
    - 在 Xe3 VRT（`grf_size_automatic`）下可落到 160/192 GRF 档位，取得最佳平衡。

#### 示例 B：SYCL `joint_matrix`（XMX）GEMM 寄存器分块
以 FP16 输入、FP32 累加的常见 XMX tile（`m=8, n=16, k=16`）为例：
- `c_matrix`（`8×16` FP32）= `512 B` = **8 GRF**
- `a_matrix`（`8×16` FP16）= `256 B` = **4 GRF**
- `b_matrix`（`16×16` FP16）= `512 B` = **8 GRF**

在 **256 GRF 模式** 下，可让每个 SIMD16 `sub_group` 计算 `4×4` 个 C 子块（即 `32×64` 输出）：
- `C[4][4]` = `128 GRF`，`A[4]` = `16 GRF`，`B[4]` = `32 GRF` → 合计 **176 GRF**（余量 80 GRF），A/B 数据复用率提升 **4×** 且不会 spill。

### 步骤 3：关键编码技巧

1. **缩短临时变量生命周期**：将 `va`/`vb` 或 `tile_a`/`tile_b` 声明在主循环内部，避免保留无用的寄存器副本（如全 0 临时矩阵），让编译器尽快回收 GRF。
2. **谨慎使用 `#pragma unroll`**：对小 tile 数组使用 `#pragma unroll` 可确保数组完全标量化进 GRF（避免退化到 private memory / scratch）；但过度展开会拉高同时活跃的临时变量峰值，导致 spill。
3. **交错发射计算指令**：在二维分块计算中，按外积循环遍历 `C[m][n]`，避免连续指令读写同一个累加器寄存器造成流水线 RAW 停顿。
4. **合理设置 Work-Group 大小**：避免每个 work-group 只有 1 个线程/sub-group，应让足够多的线程在同一个 Xe2-core 内并发执行（配合 SLM / L1 共享），以隐藏访存延迟。

---

## 3. 实战编程例子（正反对比）

### 例子 1：SYCL `joint_matrix` GEMM — 按 256 GRF 预算做 `4×4` 寄存器分块

- **反面做法**：每个 SIMD16 `sub_group` 只算 1 个 `8×16` 的 C（8 GRF），甚至额外保留一个全 0 临时矩阵（又占 8 GRF），总 GRF 不足 30 条，A/B 每次 load 零复用。
- **正面做法**：按 256 GRF 预算让每个 `sub_group` 负责 `TM×TN = 4×4` 个 `8×16` 子块（输出 `32×64`），总占用 `128 + 16 + 32 = 176 GRF`（留 80 GRF 余量，A/B 复用率提升 **4×**）：

```cpp
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace syclexp  = sycl::ext::oneapi::experimental;
namespace intelexp = sycl::ext::intel::experimental;
using namespace sycl::ext::oneapi::experimental::matrix;

struct Gemm256GrfKernel {
    const sycl::half *a;
    const sycl::half *b;
    float *c;
    std::size_t M, N, K;

    static constexpr std::size_t m_tile = 8, n_tile = 16, k_tile = 16;
    static constexpr std::size_t TM = 4, TN = 4; // 单 sub-group 算 32x64
    static constexpr std::size_t sg_size = 16;

    // 显式启用 256 GRF（或换成 intelexp::grf_size_automatic）
    auto get(syclexp::properties_tag) const {
        return syclexp::properties{ intelexp::grf_size<256> };
    }

    [[sycl::reqd_sub_group_size(sg_size)]]
    void operator()(sycl::nd_item<2> item) const {
        using a_mat = joint_matrix<sycl::sub_group, sycl::half, use::a, m_tile, k_tile, layout::row_major>;
        using b_mat = joint_matrix<sycl::sub_group, sycl::half, use::b, k_tile, n_tile, layout::row_major>;
        using c_mat = joint_matrix<sycl::sub_group, float, use::accumulator, m_tile, n_tile, layout::dynamic>;

        sycl::sub_group sg = item.get_sub_group();
        const std::size_t sg_row = item.get_global_id(0);
        const std::size_t sg_col = item.get_global_id(1) / sg_size;
        const std::size_t row0   = sg_row * (TM * m_tile);
        const std::size_t col0   = sg_col * (TN * n_tile);
        if (row0 >= M || col0 >= N) return;

        // 1. 累加器常驻 GRF：16 * 8 = 128 GRF（不保留多余的零矩阵副本）
        c_mat tile_c[TM][TN];
        #pragma unroll
        for (std::size_t m = 0; m < TM; ++m)
            #pragma unroll
            for (std::size_t n = 0; n < TN; ++n)
                joint_matrix_fill(sg, tile_c[m][n], 0.0f);

        // 2. K 循环：tile_a / tile_b 声明在循环内，缩短生命周期
        for (std::size_t k = 0; k < K; k += k_tile) {
            a_mat tile_a[TM]; // 16 GRF
            b_mat tile_b[TN]; // 32 GRF

            #pragma unroll
            for (std::size_t m = 0; m < TM; ++m)
                joint_matrix_load(
                    sg, tile_a[m],
                    sycl::address_space_cast<sycl::access::address_space::global_space,
                                             sycl::access::decorated::no>(a + (row0 + m * m_tile) * K + k),
                    K);
            #pragma unroll
            for (std::size_t n = 0; n < TN; ++n)
                joint_matrix_load(
                    sg, tile_b[n],
                    sycl::address_space_cast<sycl::access::address_space::global_space,
                                             sycl::access::decorated::no>(b + k * N + (col0 + n * n_tile)),
                    N);

            // 3. 外积发射，避免连续两条 mad 依赖同一个 tile_c[m][n]
            #pragma unroll
            for (std::size_t m = 0; m < TM; ++m)
                #pragma unroll
                for (std::size_t n = 0; n < TN; ++n)
                    joint_matrix_mad(sg, tile_c[m][n], tile_a[m], tile_b[n], tile_c[m][n]);
        }

        // 4. 写回 C
        #pragma unroll
        for (std::size_t m = 0; m < TM; ++m)
            #pragma unroll
            for (std::size_t n = 0; n < TN; ++n)
                joint_matrix_store(
                    sg, tile_c[m][n],
                    sycl::address_space_cast<sycl::access::address_space::global_space,
                                             sycl::access::decorated::no>(c + (row0 + m * m_tile) * N + (col0 + n * n_tile)),
                    N, layout::row_major);
    }
};
```

> Work-Group 建议设多个 sub-group 协作（例如 `local_range = {4, 4 * 16}`，共 16 个 sub-group），不要只设 1 个 sub-group。

---

### 例子 2：ESIMD 压缩寄存器峰值 & 避免动态下标退化到 Scratch

在访存密集型内核中，**稳定跑在 128 GRF（8 线程/XVE）**往往比 256 GRF（4 线程/XVE）更能隐藏内存延迟。

#### 2.1 流式加载压低峰值（对比 `vrt_demo.cpp`）

```cpp
// ❌ 峰值高（~160-180 GRF）：先把 4 组 va、vb 全部加载进寄存器，与展开后的 v0..v3 生命周期重叠，128 GRF 下必然 spill
simd<float, VL> va[4], vb[4];
#pragma unroll
for (int t = 0; t < 4; ++t) {
    va[t] = block_load<float, VL>(a + off + t * VL);
    vb[t] = block_load<float, VL>(b + off + t * VL);
}
#pragma unroll
for (int t = 0; t < 4; ++t) { /* compute */ }

// ✅ 峰值低（~80-95 GRF）：每次只保留 1 组 v0..v3（16 GRF），迭代结束立即释放复用，可稳定跑 128 GRF 零 spill
#pragma unroll
for (int t = 0; t < ACC_TILES; ++t) {
    simd<float, VL> v0 = block_load<float, VL>(a + off + t * VL); // 4 GRF
    simd<float, VL> v1 = block_load<float, VL>(b + off + t * VL); // 4 GRF
    simd<float, VL> v2 = v0 * 0.5f + 1.0f;                        // 4 GRF
    simd<float, VL> v3 = v1 * 0.25f - 0.5f;                       // 4 GRF
    acc0[t] += v0 * v1;
    acc1[t] += v0 * v3;
    acc2[t] += v2 * v1;
    acc3[t] += v2 * v3;
}
```

#### 2.2 避免运行期动态下标访问局部数组

```cpp
// ❌ 错误：idx 为运行期变量，编译器无法映射到固定 GRF，整个 acc 数组会落入 Scratch Memory！
int idx = it.get_local_id(0) & 3;
acc0[idx] += v0 * v1;

// ✅ 正确：编译期常量索引 + #pragma unroll，确保 100% 标量化进 GRF
#pragma unroll
for (int t = 0; t < 4; ++t) {
    acc0[t] += v0 * v1;
}
```

---

## 4. 核心写法

### 方式 A：在内核 functor 中声明 GRF Property（推荐，内核级粒度）

```cpp
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace syclexp  = sycl::ext::oneapi::experimental;
namespace intelexp = sycl::ext::intel::experimental;

struct my_esimd_kernel {
    auto get(syclexp::properties_tag) const {
        return syclexp::properties{ intelexp::grf_size_automatic };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        // ...
    }
};
```

### 方式 B：通过 `icpx` 编译选项全局控制

- 强制 256 GRF：`-Xs "-options -ze-opt-large-register-file"`
- 自动选择（128/256 或 Xe3 VRT）：`-Xs "-options -ze-intel-enable-auto-large-GRF-mode"`

---

## 5. 编译、运行与 GRF Spill 验证闭环

```bash
cd /home/gta/workspace/sycl_tutorial/vrt
chmod +x build_and_run.sh

# 1. JIT 编译并直接在本机 GPU 运行对比
./build_and_run.sh jit

# 2. AOT 编译查看 Xe2 (BMG) vs Xe3 (PTL) 的实际 GRF 分配与 spill 字节数
./build_and_run.sh aot-bmg
./build_and_run.sh aot-ptl
```

在 JIT 运行时，也可以通过环境变量让 IGC 打印每个内核实际分配的 GRF 数和 spill 大小，**务必确认性能关键内核的 `spill == 0`**：

```bash
IGC_PrintToConsole=1 IGC_ShaderDumpEnable=1 ./vrt_demo
```

根据 IGC 输出的统计结果进行调参决策：

| IGC 报告现象 | 说明 | 调整动作 |
| :--- | :--- | :--- |
| `128 GRF` 且 **`spill > 0`** | 寄存器超 128 触发溢出 | ① 缩小 `TM×TN` 或改为流式加载压回 `<100 GRF`；② 或切到 `grf_size<256>` / `grf_size_automatic` |
| `256 GRF` 且 **`GRF used < 110`** | 没必要开 256 GRF，白白损失一半并发 | 切回 `grf_size<128>`，或增大 `TM×TN` 吃满 180–210 GRF |
| `256 GRF` 且 **`spill > 0`** | 即使 256 GRF 也不够 | 减小 `TM×TN`（如 `4×4` → `4×3` 或 `2×4`）、关闭双缓冲、减少 `#pragma unroll` 深度 |
