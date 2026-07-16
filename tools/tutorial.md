# 从 Python DSL 到 cubin：逐层拆解 vector_add 编译路径

本教程以 `examples/01_vector_add.py` 的一次真实编译产物为例，逐层对照 Python 源码和 IR，帮助你建立"每一层发生了什么"的直觉。

编译参数：`BLOCK_SIZE=256`，`num_warps=4`，`target=cuda:89`（sm_89）。

---

## 0. Python 源码回顾

```python
@triton.jit
def vector_add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    program_id = tl.program_id(axis=0)                          # (A)
    offsets = program_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE) # (B)
    mask = offsets < n_elements                                  # (C)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)           # (D)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)           # (E)
    tl.store(output_ptr + offsets, x + y, mask=mask)             # (F)
```

语义：一个 program 负责 `BLOCK_SIZE=256` 个相邻元素，用 mask 保护尾块越界。

---

## 1. TTIR：算法层，没有线程布局

**文件**：`vector_add_kernel.ttir`

TTIR 是 Triton Python AST 的直接产物。它只表达"计算什么"，不表达"怎么映射到线程"。

### 1.1 逐行对照 Python

| Python | TTIR |
|--------|------|
| `tl.program_id(axis=0)` | `%0 = tt.get_program_id x : i32` |
| `tl.arange(0, BLOCK_SIZE)` | `%2 = tt.make_range {end=256, start=0} : tensor<256xi32>` |
| `program_id * BLOCK_SIZE` | `%1 = arith.muli %0, %c256_i32 : i32` |
| `offsets = ... + ...` | `%4 = arith.addi %3, %2 : tensor<256xi32>` |
| `offsets < n_elements` | `%6 = arith.cmpi slt, %4, %5 : tensor<256xi32>` |
| `x_ptr + offsets` | `%8 = tt.addptr %7, %4 : tensor<256x!tt.ptr<f32>>` |
| `tl.load(..., mask, other)` | `%9 = tt.load %8, %6, %cst : tensor<256x!tt.ptr<f32>>` |
| `x + y` | `%15 = arith.addf %9, %12 : tensor<256xf32>` |
| `tl.store(..., mask)` | `tt.store %14, %15, %6` |

### 1.2 关键观察

```mlir
%cst = arith.constant dense<0.000000e+00> : tensor<256xf32>
```

`other=0.0` 被 materialize 成一个 256 个 0 的常量 tensor。`mask` 为 false 时，load 返回这个 tensor 中对应位置的值。

```mlir
%2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
```

`tl.arange(0, 256)` 变成 `tt.make_range`，产生一个 `tensor<256xi32>`——**256 是逻辑向量长度，不是线程数**。

```mlir
%7 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
```

`tt.splat` 把标量指针广播成指针向量。这是 Triton 向量化模型的核心：你操作的是整个 tensor，不是单个元素。

**TTIR 中没有任何关于 warp/thread/CTA 的信息。**

---

## 2. TTGIR：决定 GPU 布局

**文件**：`vector_add_kernel.ttgir`

TTGIR 在 TTIR 基础上增加了 `triton_gpu` dialect，决定了元素如何分布到线程和 warp。

### 2.1 新增的 layout 属性

```mlir
#blocked = #triton_gpu.blocked<{
  sizePerThread = [1],
  threadsPerWarp = [32],
  warpsPerCTA = [4],
  order = [0]
}>
```

含义：

| 字段 | 值 | 含义 |
|------|-----|------|
| `sizePerThread` | `[1]` | 每个线程每次访问 1 个元素 |
| `threadsPerWarp` | `[32]` | 每个 warp 32 个线程 |
| `warpsPerCTA` | `[4]` | 每个 CTA（= program）4 个 warp |
| `order` | `[0]` | 沿 axis=0 连续排布 |

总线程数 = `1 × 32 × 4 = 128`。但 `BLOCK_SIZE=256`，所以**每个线程处理 2 个元素**（编译器在后续 lowering 中拆分）。

### 2.2 TTIR vs TTGIR 对比

```mlir
# TTIR: 没有 layout
%cst = arith.constant dense<0.0> : tensor<256xf32>

# TTGIR: 每个值都带 layout
%cst = arith.constant dense<0.0> : tensor<256xf32, #blocked>
```

TTGIR 中**每个 tensor 类型都附加了 `#blocked` layout**。这是 TTIR → TTGIR 的核心变化：给每个 SSA value 标注"它分布在哪些线程上"。

### 2.3 为什么是 128 个线程处理 256 个元素？

`256 / 128 = 2`，每个线程处理 2 个元素。这在后续 lowering 中通过"每个线程算两个偏移量"实现——看 PTX 就清楚了。

---

## 3. LLIR：LLVM IR，NVPTX 后端输入

**文件**：`vector_add_kernel.llir`

TTGIR 经过 MLIR → LLVM dialect 转换后得到 LLVM IR。此时已经是接近 PTX 的表示。

### 3.1 关键变化

```llvm
define void @vector_add_kernel(ptr addrspace(1) %0, ...)
```

`addrspace(1)` 是 NVPTX 的 global memory address space。

```llvm
%5 = tail call i32 asm "mov.u32 $0, %ctaid.x;", "=r"()
%6 = shl i32 %5, 8                ; program_id * 256
%7 = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
%8 = and i32 %7, 127              ; threadIdx.x & 127 = 0..127
%9 = or disjoint i32 %6, %8        ; offset_low  = pid*256 + tid
%10 = or disjoint i32 %9, 128      ; offset_high = offset_low | 128
```

这里出现了关键拆分：
- `%9` = 偏移量低 128 个（0..127, 256..383, ...）
- `%10` = 偏移量高 128 个（128..255, 384..511, ...）

**每个线程处理 2 个元素**，对应 `256 元素 / 128 线程 = 2`。

### 3.2 为什么用 `or` 而不是 `add`？

```llvm
%6 = shl i32 %5, 8              ; program_id << 8 = program_id * 256
%9 = or disjoint i32 %6, %8      ; (pid*256) | tid
```

因为 `pid*256` 的低 8 位一定是 0，`tid` 的范围是 0..127（7 位），所以 `or` 等价于 `add`，但 `or` 在某些 GPU 上更快。这是编译器优化的结果。

### 3.3 带 mask 的 load（predicated load）

```llvm
%17 = tail call i32 asm sideeffect
  "mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];\0A\09@!$4 mov.u32 $0, $3;",
  "=r,l,b,r,b"(ptr addrspace(1) %14, i1 %11, i32 0, i1 %11)
```

这段 inline asm 对应 `tl.load(..., mask=mask, other=0.0)`：
- `@$2 ld.global.b32` — 如果 mask 为 true（`$2`），执行 load
- `@!$4 mov.u32 $0, $3` — 如果 mask 为 false，返回 `other=0`

---

## 4. PTX：NVIDIA 虚拟 ISA

**文件**：`vector_add_kernel.ptx`

PTX 是 NVIDIA 定义的虚拟指令集，人类可读。

### 4.1 Kernel 签名和线程配置

```ptx
.visible .entry vector_add_kernel(
    .param .u64 .ptr .global vector_add_kernel_param_0,  ; x_ptr
    .param .u64 .ptr .global vector_add_kernel_param_1,  ; y_ptr
    .param .u64 .ptr .global vector_add_kernel_param_2,  ; output_ptr
    .param .u32 vector_add_kernel_param_3                ; n_elements
)
.reqntid 128, 1, 1     ; 每个 CTA 128 个线程（4 warps × 32）
.target sm_89           ; 编译目标
```

`.reqntid 128, 1, 1` 确认了每个 program（CUDA 中的 thread block）有 128 个线程。

### 4.2 计算偏移量（对应 Python 第 24 行）

```ptx
mov.u32 %r1, %ctaid.x;       ; %r1 = blockIdx.x (program_id)
shl.b32 %r12, %r1, 8;        ; %r12 = program_id * 256
mov.u32 %r14, %tid.x;         ; %r14 = threadIdx.x
and.b32 %r15, %r14, 127;      ; %r15 = threadIdx.x & 127
or.b32  %r16, %r12, %r15;     ; %r16 = pid*256 + (tid & 127)  → 低128
or.b32  %r17, %r16, 128;      ; %r17 = %r16 | 128             → 高128
```

`%r16` 和 `%r17` 就是每个线程要处理的两个元素的偏移量。

### 4.3 带 mask 的 load（对应 Python 第 26-27 行）

```ptx
@%p1 ld.global.b32 { %r2 }, [ %rd1 + 0 ];   ; 如果 mask 为 true，load
@!%p1 mov.u32 %r2, %r3;                      ; 如果 mask 为 false，返回 0 (other=0.0)
```

`@%p1` 是 PTX 的 predicate 执行：只有 `%p1` 为 true 时才执行这条指令。这就是 `mask` 的硬件实现。

### 4.4 加法和 store（对应 Python 第 28 行）

```ptx
add.f32 %f5, %f1, %f3;     ; x + y (低128)
add.f32 %f6, %f2, %f4;     ; x + y (高128)
@%p1 st.global.b32 [ %rd5 + 0 ], { %r10 };  ; 带 mask 的 store
@%p3 st.global.b32 [ %rd6 + 0 ], { %r11 };
```

每个线程做两次 `add.f32` 和两次 `st.global.b32`，对应它处理的两个元素。

---

## 5. cubin：GPU 二进制

**文件**：`vector_add_kernel.cubin`（二进制，不可直接读）

cubin 是 `ptxas` 把 PTX 汇编后生成的机器码，可以直接被 CUDA driver 加载执行。

用 `nvdisasm` 可反汇编查看 SASS（真实机器指令）：

```sh
nvdisasm artifacts/offline-dump/<hash>/vector_add_kernel.cubin
```

---

## 6. 完整映射总结

### 从 Python 到硬件的完整路径

```
Python DSL                        IR / 机器码
─────────                        ────────────
tl.program_id(axis=0)      →     %ctaid.x (PTX) / blockIdx.x (CUDA)
tl.arange(0, BLOCK_SIZE)   →     tt.make_range (TTIR) → 拆成两个偏移 (PTX)
offsets < n_elements        →     setp.lt.s32 (PTX predicate)
tl.load(..., mask, other)   →     @p ld.global.b32 / mov (PTX)
x + y                      →     add.f32 (PTX)
tl.store(..., mask)        →     @p st.global.b32 (PTX)
BLOCK_SIZE=256             →     256 元素 / 128 线程 = 每线程 2 元素
num_warps=4                →     .reqntid 128 (4×32)
```

### 各层关注点

| 层 | 关注的问题 | 关键变化 |
|---|-----------|---------|
| Python DSL | 一个 program 处理哪些数据？ | 向量化表达 |
| TTIR | 计算什么？数据流是什么？ | `tt.make_range`, `tt.load/store` |
| TTGIR | 怎么映射到 warp/线程？ | `#blocked` layout, `num_warps=4` |
| LLIR | 怎么变成 LLVM/NVPTX 指令？ | `addrspace(1)`, `llvm.nvvm.*` intrinsic |
| PTX | 真实的 GPU 指令是什么？ | `ld.global.b32`, `st.global.b32`, predicate `@%p` |
| cubin | 二进制机器码 | SASS，可用 `nvdisasm` 查看 |

---

## 7. 下一步实验

### 实验 1：改变 BLOCK_SIZE，观察 TTGIR layout 变化

```sh
# 修改 offline_compile.py 的 --block-size 参数，重新编译
python tools/offline_compile.py --block-size 128
python tools/offline_compile.py --block-size 512
```

观察 TTGIR 中 `#blocked` 的变化：当 `BLOCK_SIZE=128` 时，128/128=1，每个线程只处理 1 个元素，PTX 中应该只有一套 load/store。

### 实验 2：改变 num_warps，观察线程数变化

```sh
python tools/offline_compile.py --num-warps 2   # 64 线程/CTA
python tools/offline_compile.py --num-warps 8   # 256 线程/CTA
```

观察 PTX 中 `.reqntid` 的变化，以及每个线程处理的元素数变化。

### 实验 3：对比 vector_add 和 matmul 的 TTGIR

```sh
make dump EXAMPLE=examples/03_matmul.py
make inspect STAGE=ttgir
```

`tl.dot` 周围的 layout 会比 `arith.addf` 复杂得多——会出现 `dot_op` layout 和 shared memory 分配。
