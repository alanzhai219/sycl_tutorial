# SYCL / ESIMD 可变 GRF（VRT: Variable Registers per Thread）编程示例

本示例位于 `/home/gta/workspace/sycl_tutorial/vrt`，演示如何在 Intel oneAPI SYCL / ESIMD 内核中使用 `grf_size_properties.hpp` 对比三种寄存器分配策略：

| 模式 | SYCL Property | 行为说明 |
| :--- | :--- | :--- |
| 固定 128 GRF | `intelexp::grf_size<128>` | 强制每线程 128 个 GRF（8 KB），高并发，但寄存器超过 128 会发生 spill |
| 固定 256 GRF | `intelexp::grf_size<256>` | 强制每线程 256 个 GRF（16 KB），不 spill，但并发线程数降到最低（4 线程/XVE） |
| **自动 / VRT** | `intelexp::grf_size_automatic` | 底层传递 `sycl-grf-size = 0`，交由 IGC 自动决策；在 **Xe3（Panther Lake）** 上可借助 **VRT** 选出中间档位（如 160/192 GRF），兼顾零 spill 与更高 XVE 占用率 |

> 注：在 oneAPI 2026.1 的 `sycl/ext/intel/experimental/grf_size_properties.hpp` 中，`grf_size<N>` 编译期仅允许 `128` 或 `256`，中间档位（VRT）通过 `grf_size_automatic` 交由 IGC 针对目标架构自动选取。

---

## 核心写法

在内核 functor 中实现 `get(syclexp::properties_tag)` 即可：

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

---

## 编译与运行

```bash
cd /home/gta/workspace/sycl_tutorial/vrt
chmod +x build_and_run.sh

# 1. JIT 编译并直接在本机 GPU 运行对比
./build_and_run.sh jit

# 2. AOT 编译查看 Xe2 (BMG) vs Xe3 (PTL) 的实际 GRF 分配与 spill 字节数
./build_and_run.sh aot-bmg
./build_and_run.sh aot-ptl
```

在 JIT 运行时，也可以通过环境变量让 IGC 打印每个内核实际分配的 GRF 数和 spill 大小：

```bash
IGC_PrintToConsole=1 IGC_ShaderDumpEnable=1 ./vrt_demo
```
