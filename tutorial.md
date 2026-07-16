# 从 Python DSL 到 cubin：Triton 编译路径

Triton 的核心体验是“用 Python 写 GPU kernel”，但它并不是把 Python 解释器搬到 GPU 上。`@triton.jit` 标记的函数会被 Triton 读取、专门化并 lower 成一条 MLIR/LLVM/NVIDIA 的编译流水线。对已经学过 MLIR 的读者，最有价值的视角是：**Triton 的 Python DSL 是前端，TTIR 与 TTGIR 是它的中间表示，CUDA backend 再把它们变成目标机器代码。**

本目录以安装在项目 `.venv` 中的 **Triton 3.2.0** 为准。Triton 内部 API 和 pass 名称会随版本变化，因此本教程不要求你相信固定截图；每一步都可以直接 dump 或定位本机源码。

## 怎样一边看教程一边看代码

不要先读完所有文档再打开代码。按下面的顺序，每次只打开一个文件、运行一个 case、再回到本节对应的小结：

| 顺序 | 打开的文件 | 先看什么 | 运行方式 |
| --- | --- | --- | --- |
| 0 | `examples/00_environment.py` | 当前进程能否真的 launch CUDA kernel | `make environment` |
| 1 | `examples/00_syntax_cases.py` | 最小 DSL 规则：program、mask、constexpr、where、reduction、2-D tile | `make syntax` |
| 1a | 同上 | 没有 driver 时验证语义，不走真实 compiler | `make syntax-interpreter` |
| 2 | `examples/01_vector_add.py` | 把最小规则组合成一个正常 JIT launch | `make vector-add` |
| 3 | `examples/02_fused_softmax.py` | reduction 如何减少全局内存往返 | `make softmax` |
| 4 | `examples/03_matmul.py` | 2-D tile、`tl.dot` 与矩阵乘 specialization | `make matmul` |
| 5 | `tools/offline_compile.py`、`tools/run_with_dump.sh` | 观察真实 TTIR/TTGIR/LLIR/PTX/cubin | `make offline-compile` 或 `make dump` |

`make syntax-interpreter` 设置 `TRITON_INTERPRET=1`，所以它能在 CPU tensor 上检查 DSL 的数值语义，但不会产生 TTIR、TTGIR、PTX，也不能说明 GPU 性能。`make syntax` 和其后的完整 kernel 才是正常的 CUDA JIT 路径。

## 0. 先确认运行边界

进入目录并执行：

```sh
cd Triton-example
make check
make environment
```

成功运行 kernel 的最低条件是：

1. CUDA 版 PyTorch 与 Triton 能正常 `import`。
2. `torch.cuda.is_available()` 为 `True`。
3. NVIDIA driver 和 `/dev/nvidia*` 设备节点对当前进程可见。
4. `ptxas` 可用，或 Triton 能在其配置的 CUDA 工具位置找到它。

`nvcc --version` 只证明 toolkit 存在，并不证明 CUDA driver 可用。容器、远程 shell、沙箱中最常见的问题是 GPU 硬件在宿主机上可见，但设备节点没有传入当前进程。此时不要期待 Triton 自动改在 CPU 上运行，它没有这种执行后端。

没有 GPU 时，下面这些命令仍可帮助你读代码，而不会尝试 launch：

```sh
../.venv/bin/python examples/01_vector_add.py --dry-run
../.venv/bin/python examples/02_fused_softmax.py --dry-run
../.venv/bin/python examples/03_matmul.py --dry-run
make source-tour
```

## 1. 基础语法 case：先把 DSL 规则拆开

打开 [examples/00_syntax_cases.py](examples/00_syntax_cases.py)。这个文件不是一个追求性能的 kernel 集合，而是后续三个完整示例的“语法显微镜”。每个 `run_*` host 函数都用 PyTorch 构造参考结果，再由 `torch.testing.assert_close` 验证对应的 JIT kernel。

### 1.1 先分清两种 Python

同一个 `.py` 文件包含两种上下文：

```python
import torch                 # host 侧：分配 tensor、准备参考答案
import triton.language as tl # kernel 侧：构造 Triton IR

@triton.jit
def kernel(...):             # 函数体由 Triton 读取，而非按普通 Python 执行
    ...

kernel[grid](...)            # host 侧：指定 grid，并触发缓存命中或编译/launch
```

`torch.randn`、`torch.empty_like`、`torch.testing.assert_close` 属于 host Python；`tl.load`、`tl.sum`、`tl.dot` 只能出现在 `@triton.jit` 的 kernel 中。把两者混起来是初学 Triton 最常见的错误。

### 1.2 Case `mask`：program、向量 offsets 和安全指针访问

阅读 `masked_affine_kernel` 与 `run_masked_affine`。它计算 `output = input * 2 + 1`，但输入长度是 37，而 block 是 16，最后一个 program 只有 5 个有效元素：

```python
program = tl.program_id(axis=0)
offsets = program * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
mask = offsets < n_elements
values = tl.load(input_ptr + offsets, mask=mask, other=0.0)
tl.store(output_ptr + offsets, values * 2.0 + 1.0, mask=mask)
```

规则是：`tl.program_id` 选中一个 program，`tl.arange` 在该 program 内构造一批逻辑元素，`offsets` 决定逻辑元素对应的地址。`mask` 必须同时传给越界的 load 和 store；load 的 `other=0.0` 是无效 lane 的占位值，而 mask 阻止这些值写回。

这里的 `program` 不等于单个 CUDA thread。Triton 到 TTGIR 才会把这个 block 内的 16 个逻辑元素映射到线程和 warp。

### 1.3 Case `constexpr`：Python `if` 只用于编译期选择

阅读 `constexpr_branch_kernel`：

```python
if APPLY_RELU:
    values = tl.maximum(values, 0.0)
else:
    values = -values
```

`APPLY_RELU: tl.constexpr` 是关键。它意味着这个值在编译时已知，因此 Triton 可以把 Python `if` 选定为一个静态分支。`run_constexpr_branch` 分别传入 `True` 和 `False`，会形成两个 specialization，也可能形成两份不同的 binary。

不要把 runtime tensor 条件写成 Python `if`。Triton 在编译 Python AST 时需要知道控制流的语义；对逐元素 runtime 条件请使用下一 case 的 `tl.where`，对真正的动态控制流则需要 Triton 支持的循环/控制流构造。

### 1.4 Case `where`：运行期条件是数据流，不是 Python 分支

阅读 `where_kernel`：

```python
result = tl.where(values >= 0.0, values, values * 0.1)
```

`values >= 0.0` 是一个 elementwise predicate tensor。`tl.where` 产生一个新的 SSA value，语义类似逐元素 select；它不是 host Python 的 `if`，也不代表普通 Python 的短路求值。这个差异在读 TTIR 时会很清楚：你会看到比较和 select/dataflow operation，而不是 Python 解释器的分支。

### 1.5 Case `reduction`：一个 program 可以归约一个 row

阅读 `row_sum_kernel`：

```python
row = tl.program_id(axis=0)
offsets = tl.arange(0, BLOCK_SIZE)
values = tl.load(input_ptr + row * n_cols + offsets, mask=mask, other=0.0)
tl.store(output_ptr + row, tl.sum(values, axis=0))
```

grid 是 `(n_rows,)`，所以每个 program 负责一行。这里 `axis=0` 指 `values` 这一逻辑向量的唯一维度，并不等同于 PyTorch tensor 的全局 shape 推理。无效 lane 的 `other=0.0` 保证它们不会影响 sum；如果是 max reduction，则应像 softmax 示例一样使用 `-inf`。

### 1.6 Case `tile2d`：二维 grid、broadcast 索引和 row-major 指针

阅读 `add_2d_tile_kernel`：

```python
rows = tile_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
cols = tile_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
offsets = rows[:, None] * n_cols + cols[None, :]
mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
```

`rows[:, None]` 的 shape 是 `[BLOCK_ROWS, 1]`，`cols[None, :]` 是 `[1, BLOCK_COLS]`；它们广播形成二维 tile。连续 row-major tensor 的地址是 `row * n_cols + col`，所以 `offsets` 同时表达 tile shape 与地址计算。`03_matmul.py` 就是在此基础上增加了 K 维 load 与 `tl.dot`。

### 1.7 速查表

| 写法 | 使用位置 | 语义 | 后续示例 |
| --- | --- | --- | --- |
| `triton.cdiv(a, b)` | host/grid | Python 整数向上取整 | 三个完整 kernel 的 grid |
| `tl.cdiv(a, b)` | JIT kernel | 生成 IR 中的整数向上取整 | matmul 的 K block 循环 |
| `tl.program_id(axis)` | JIT kernel | 当前 program 在某个 grid 维的编号 | vector add、softmax、matmul |
| `tl.arange(0, BLOCK)` | JIT kernel | 编译期 shape 的逻辑向量/tile 维度 | 所有 case |
| `tl.load/store(..., mask=...)` | JIT kernel | 受 mask 保护的批量全局内存访问 | 所有 case |
| `name: tl.constexpr` | JIT kernel 参数 | specialization 常量，可影响结构和 cache key | block size、`APPLY_RELU`、matmul K |
| `tl.where(pred, a, b)` | JIT kernel | elementwise dataflow select | `where` case |
| `tl.sum/max(..., axis=0)` | JIT kernel | program 内归约 | row sum、softmax |
| `tl.dot(a, b)` | JIT kernel | tile matrix product，随后由 backend 映射 | matmul |

运行全部基础 case：

```sh
make syntax

# 没有 CUDA driver 时，只验证语义：
make syntax-interpreter
```

## 2. 全局地图：一次 kernel launch 究竟发生了什么

以这句为起点：

```python
vector_add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=256)
```

它不是普通 Python 函数调用。`[]` 先接收 launch grid，随后调用会根据实参、`constexpr` 参数和目标 GPU 得到或创建一个已编译 kernel。

```text
Python host code
  @triton.jit def kernel(...):
       |
       | JITFunction.run: bind arguments, build specialization/cache key
       v
ASTSource
  Python AST + pointer/scalar signature + constexpr constants + attributes
       |
       | ast_to_ttir
       v
TTIR
  Triton dialect, algorithm/dataflow semantics
       |
       | TTIR canonicalization and optimization
       v
TTGIR
  TritonGPU dialect, layout/warp/CTA/shared-memory/pipeline decisions
       |
       | MLIR conversion to LLVM dialect, then LLVM optimization
       v
LLIR
  textual LLVM IR with NVIDIA/NVVM lowering
       |
       | LLVM NVPTX code generation
       v
PTX
  NVIDIA virtual ISA
       |
       | ptxas --gpu-name=sm_<compute_capability>
       v
cubin
  GPU-specific binary, lazily loaded by the CUDA driver and launched
```

这和你在 MLIR 中熟悉的“高层 dialect -> 更低层 dialect -> LLVM dialect -> LLVM target”是同一个思想，只是前端语言改成了 Triton 的 Python DSL，而 GPU mapping 的主要语义集中在 `triton_gpu` dialect。

### 2.1 每一层应问什么问题

| 层 | 关注的语义 | 阅读时应追问 |
| --- | --- | --- |
| Python DSL | 程序粒度、张量片段、内存访问 | 一个 `program_id` 对应多少输出？哪些参数是编译期常量？ |
| TTIR | 算法、SSA 数据流、`tt.load/store/dot` | 代码是否仍表达“计算什么”，而没有绑定线程布局？ |
| TTGIR | layout、warp、CTA、shared memory、pipeline | 元素由哪些 lane/warp 处理？内存访问是否连续合并？ |
| LLIR | LLVM/NVVM address space 和控制流 | 高层 tile/layout 如何化为目标相关 intrinsic？ |
| PTX | 虚拟 ISA、寄存器/共享内存指令 | 有没有预期的 load、FMA 或 tensor-core 指令路径？ |
| cubin | 特定 `sm_XX` 的二进制 | 通常只在性能分析或 `nvdisasm` 时直接阅读。 |

TTIR 和 TTGIR 都是 MLIR module。不要把 TTGIR 理解成“只是优化后的 TTIR”：TTGIR 增加了具体 GPU 分布和 layout 信息，因此它是一次重要的抽象层切换。

## 3. 第一个 kernel：逐元素向量加法

打开 [examples/01_vector_add.py](examples/01_vector_add.py)。核心 kernel 很短：

```python
@triton.jit
def vector_add_kernel(x_ptr, y_ptr, output_ptr, n_elements,
                      BLOCK_SIZE: tl.constexpr):
    program_id = tl.program_id(axis=0)
    offsets = program_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(output_ptr + offsets, x + y, mask=mask)
```

从 MLIR 角度读它：

- `tl.program_id(axis=0)` 类似 grid 中当前 program 的 block index；它不是单个 CUDA thread id。
- `tl.arange(0, BLOCK_SIZE)` 创建一个向量化的 lane/value 片段。Triton 后续才决定这些元素怎样分布到 thread 和 warp。
- `offsets` 是 SSA tensor value。`x_ptr + offsets` 形成一批地址，而不是 Python 循环。
- `mask` 是尾块的边界条件。它同时保护 `tl.load` 和 `tl.store`，因此不需要 host 端把长度补齐到 block 的倍数。
- `BLOCK_SIZE: tl.constexpr` 使它成为编译期常量，能影响 `tl.arange` 的 shape、layout 与 cache key。与之相对，`n_elements` 是运行期 scalar。

host 侧的 grid 定义是：

```python
grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
```

`meta` 包含编译配置，因而当 `BLOCK_SIZE` 改变时，grid 和生成的 kernel 都能保持一致。运行并与 PyTorch 结果校验：

```sh
make vector-add
```

先只改一个变量再实验：例如试 `--block-size 128`、`256`、`512`。观察正确性保持不变，但 dump directory 会出现不同 specialization；这正是“algorithm 相同，implementation configuration 不同”。

## 4. 第二个 kernel：融合 softmax

[examples/02_fused_softmax.py](examples/02_fused_softmax.py) 把一行 softmax 的 load、max reduction、exp、sum reduction、除法和 store 放在同一个 program 内：

```sh
make softmax
```

这比向量加法多出两个重要概念：

1. `tl.max(values, axis=0)` 和 `tl.sum(..., axis=0)` 是 reduction，不是调用 PyTorch。
2. 一行的所有中间值在单个 Triton program 中流动，不必作为多个全局内存 tensor 写出再读回。这就是 kernel fusion 的直接收益。

这里的 `BLOCK_SIZE = triton.next_power_of_2(n_cols)` 是一个教学上的折中：让 reduction layout 规则简单，并用 mask 忽略超过实际列数的 lane。它也说明了为什么 `BLOCK_SIZE` 必须成为 `constexpr`，而 `n_cols` 可以保持运行期参数。

## 5. 第三个 kernel：二维 tiling 和 `tl.dot`

[examples/03_matmul.py](examples/03_matmul.py) 用二维 grid 计算矩阵乘：

```sh
make matmul
```

每个 program 生成一个 `32 x 32` 输出 tile，并沿 K 维以 `32` 为步长累加。这个最小教学版本把 `K` 标成 `tl.constexpr`，因此循环上界在 specialization 时已知；这样既能清楚观察 K 维展开，也能让 Triton interpreter 验证同一份 DSL 语义。生产 kernel 是否应把某个 shape 标为 `constexpr`，则要在编译数量、动态 shape 需求和优化机会之间权衡。要重点读四部分：

```python
pid_m = tl.program_id(axis=0)
pid_n = tl.program_id(axis=1)
offsets_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
```

这与手写 CUDA 中“block 负责一个 output tile”的策略相似，但 Triton 在 TTGIR 阶段才决定 tile 内元素对 warp/lane 的具体分配。`tl.dot(a, b)` 是随后观察的关键：对 fp16 输入，NVIDIA backend 会尝试把它映射到适合目标 GPU 的矩阵乘路径。不要只在 Python 层断言“它一定使用 tensor core”；请用 TTGIR、PTX 或 profiler 验证。

此 kernel 故意不包含生产级的 group ordering、shared-memory pipeline 和 autotuning。先确定 tile 的语义正确，再从 dump 中看 layout；下一步才值得用多个 `triton.Config` 做 autotune。

## 6. 导出真实 IR，而不是猜 IR

在能使用 GPU 的终端运行：

```sh
make dump EXAMPLE=examples/01_vector_add.py
make inspect STAGE=ttir
make inspect STAGE=ttgir
make inspect STAGE=llir
make inspect STAGE=ptx
```

如果当前 shell 无法连接 driver，但 `ptxas` 可用，仍可用本目录的离线编译器入口生成真实 stage：

```sh
make offline-compile
make offline-inspect STAGE=ttgir
```

`offline_compile.py` 显式构造 `GPUTarget("cuda", 89, 32)` 和 `ASTSource`，直接调用 `triton.compiler.compile`。它绕开 `JITFunction.run` 中的 `driver.active.get_current_target()`，所以不初始化 CUDA driver；但它仍然运行 AST lowering、MLIR passes、LLVM NVPTX codegen 和 `ptxas`。这验证的是**编译路径**，不是 device allocation、module load 或 kernel launch。实际运行仍应使用前面的 `make vector-add`/`make dump` 路径。

`tools/run_with_dump.sh` 设置的环境变量是：

```sh
TRITON_CACHE_DIR=Triton-example/artifacts/cache
TRITON_DUMP_DIR=Triton-example/artifacts/dump
TRITON_KERNEL_DUMP=1
TRITON_ALWAYS_COMPILE=1
```

其中：

- `TRITON_KERNEL_DUMP=1` 让 compiler 把每个 stage 的输出放进 dump manager。
- `TRITON_DUMP_DIR` 避免生成物散落在 `~/.triton/dump`。
- `TRITON_ALWAYS_COMPILE=1` 跳过已有 cache hit；否则第二次运行可能只加载旧二进制，什么也不会重新生成。
- `TRITON_CACHE_DIR` 把实际 cache 放入项目目录，便于把 cache 与 dump 区分开。

建议按以下顺序比较，而不是一次试图读完全部文本：

### 6.1 TTIR

在 `vector_add` 中搜索 `tt.make_range`、`tt.load`、`arith.addf` 和 `tt.store`。它们对应 Python 中的 `tl.arange`、`tl.load`、`x + y` 和 `tl.store`。注意此时还不应把注意力放到具体 thread id；重点是 SSA 数据依赖和 mask。

### 6.2 TTGIR

搜索 `triton_gpu` 属性和 encoding/layout。与 TTIR 对照时问：同一个 block vector 现在如何被映射到 warps/lanes？对于 matmul，`tl.dot` 周围的 layout 变化尤其重要。这里会出现 coalescing、dot operand layout、shared-memory 分配和 pipeline 等实现决策。

### 6.3 LLIR

这时 MLIR dialect lowering 已经结束。读 LLVM IR 时优先看函数参数、global/shared address space、循环和 NVVM intrinsic；不必逐行理解所有由 LLVM 生成的样板。

### 6.4 PTX 与 cubin

PTX 是文本，适合搜索 `.entry`、`.global`、`.shared` 以及矩阵/内存指令。`cubin` 是二进制，`inspect_artifacts.py` 只列出它；要反汇编可使用 CUDA 工具：

```sh
cuobjdump --dump-sass artifacts/dump/<hash>/vector_add_kernel.cubin
# 或
nvdisasm artifacts/dump/<hash>/vector_add_kernel.cubin
```

不要把某次 dump 的具体指令数或寄存器数当成稳定契约。它会随 GPU compute capability、CUDA/ptxas、Triton 版本、tile 配置改变。

## 7. 回到本机源码：每个箭头在哪实现

运行：

```sh
make source-tour
```

它会打印当前环境中的绝对路径和行号。对于本目录使用的 Triton 3.2.0，阅读链路如下：

| 源码位置 | 责任 |
| --- | --- |
| `triton/runtime/jit.py`, `JITFunction.run` | 绑定 launch 参数，计算 in-process specialization key，未命中时创建 `ASTSource`。 |
| `triton/compiler/compiler.py`, `ASTSource.make_ir` | 调用 `ast_to_ttir`，把 Triton Python AST 变为初始 TTIR。 |
| `triton/compiler/compiler.py`, `compile` | 选择 backend，计算跨进程 cache key，依次运行 backend 注册的 stage，并写 cache/dump。 |
| `triton/backends/nvidia/compiler.py`, `make_ttir` | 运行 TTIR canonicalization、inlining、CSE、LICM、loop unroll 等 pass。 |
| 同文件 `make_ttgir` | `convert_to_ttgpuir` 后进行 layout、coalescing、dot、pipeline 等 GPU 优化。 |
| 同文件 `make_llir` | 将 TTGIR 等 lowering 到 LLVM IR，设置 NVPTX triple/data layout，并运行 LLVM O3。 |
| 同文件 `make_ptx` | 用 LLVM NVPTX target 将 LLVM IR 翻译为 PTX。 |
| 同文件 `make_cubin` | 调用 `ptxas --gpu-name=sm_XX` 得到 cubin。 |

一个容易漏掉的细节是：`ASTSource.ext` 被设置为 `ttir`。也就是说，Python AST front end 的直接产物就是 TTIR；`make_ttir` 进一步优化这个 module。`compile` 并不把所有源码路径硬编码为 NVIDIA，它通过 `make_backend(target)` 选择后端。本文讨论的是 NVIDIA 路径；AMD backend 在 TTGIR 之后会走不同的目标代码生成链。

## 8. Cache 和 specialization：为何相同 Python 函数会生成多个 kernel

一次编译的 key 不只包含函数文本。Triton 3.2.0 的路径中至少有两层缓存：

1. `JITFunction.run` 的进程内 cache：由绑定后的 argument signature、specialization 与 `constexpr` 值形成 key。
2. `compiler.compile` 的文件 cache：组合 Triton 版本/实现哈希、`ASTSource` 哈希、backend/target、编译 options 和会使 cache 失效的环境变量。

因此，下列变化可能触发不同编译结果：

- `BLOCK_SIZE`、`BLOCK_M/N/K` 等 `tl.constexpr` 参数；
- pointer element type、scalar type、对齐等 signature/attributes；
- `num_warps`、`num_stages`、`maxnreg` 等 backend option；
- GPU compute capability，例如 RTX 4090 对应的 `sm_89`；
- Triton/LLVM/`ptxas` 版本。

这解释了为何性能调优不是“把一个 Python 函数只编译一次”。算法源代码可以不变，layout 和目标配置仍会产生多个 specialized binary。

## 9. 一套有纪律的实验方式

每次只改一个事实，并保留 before/after dump：

1. 在 `01_vector_add.py` 中只改变 `BLOCK_SIZE`，对比 TTGIR layout 与 PTX。
2. 在 `02_fused_softmax.py` 中改 `--cols 1000` 和 `1024`，观察为什么 mask 与 power-of-two block 同时存在。
3. 在 `03_matmul.py` 中只改一个 tile 维度，例如 `BLOCK_M=16`，先验证结果，再观察 `tl.dot` 邻近的 TTGIR/PTX。
4. 记录每次的 GPU、driver、Triton、CUDA、`ptxas` 版本；否则两份 IR 的差异不可解释。

对于每个变更，先回答三个问题：

- 高层语义是否不变？用 `torch.testing.assert_close` 回答。
- specialization key 中的哪个字段变了？
- 第一个可见差异出现在哪一层：TTIR、TTGIR、LLIR 还是 PTX？

这正是把 MLIR 学习方式迁移到 Triton 的关键：不要只看 benchmark 数字，也不要只看 Python 源码；把语义、IR 和目标代码按层分开验证。

## 10. 常见问题

### `torch.cuda.is_available()` 是 `False`

先执行 `make environment`。如果 `nvidia-smi` 失败，或当前环境没有 `/dev/nvidia0`，这是 driver/container/remote-session 可见性问题，不是 Triton Python 包缺失。修复方式通常是让运行环境继承 NVIDIA driver 和 device nodes，然后重新打开终端。

### `ptxas` 找不到或编译失败

确认 `ptxas --version`，并检查你的 CUDA toolkit 与 driver 是否支持目标 GPU。Triton NVIDIA backend 最终会调用 `ptxas` 产生 cubin；错误输出会包含可复现的 `ptxas` 命令。

### 第二次运行没有新 dump

使用本目录的 `make dump`，不要只设置 `TRITON_KERNEL_DUMP=1`。它还设置了 `TRITON_ALWAYS_COMPILE=1`，避免 cache hit 直接返回已有 binary。

### 想手改 `.ttgir` 再编译

Triton 的内部 IR 格式和 pass invariants 不承诺跨版本稳定。第一阶段建议把 dump 当作观察对象，而不是手写输入。等你能读懂一个 kernel 的 TTIR/TTGIR 差异后，再研究 `triton.compile` 的 IR source path 和 override manager；届时务必把 Triton 版本固定下来。

## 11. 下一站

完成本目录后，建议按下面顺序深入：

1. 为 `03_matmul.py` 增加多个 `triton.Config` 和 `@triton.autotune`，理解 config space 与 cache。
2. 研究 TTGIR 中的 layout encoding、warp 数和 shared-memory pipeline。
3. 用 Nsight Compute 把 PTX/SASS 与实际 memory throughput、tensor-core utilization 对齐。
4. 进入 Triton 源码，沿 `make_ttgir` 中的一个 pass 追到 C++/MLIR 实现，和 `mlir-examples/toy-tutorial` 的 pass 阅读方式并排比较。
