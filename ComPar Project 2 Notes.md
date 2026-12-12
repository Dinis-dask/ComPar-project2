# Computação Paralela — Project 2: Full Performance Engineering Notes
**GPU-Accelerated Pre-LN GPT-2 Transformer Block Inference in CUDA**

---

## 1. Experimental Setup, Workload & Methodology

### 1.1 Hardware & Software Environment

| Component | Specification |
|---|---|
| **GPU** | NVIDIA GeForce RTX 5070 (Blackwell `GB205`, compute capability `sm_120`) |
| **GPU Compute Resources** | 48 SMs, 6,144 CUDA cores (128/SM), warp size 32, max 48 resident warps/SM (1,536 threads/SM, 2,304 warps GPU-wide), 65,536 registers/SM |
| **GPU Memory Hierarchy** | 12 GB GDDR7 (672 GB/s peak DRAM bandwidth), 48 MB L2 cache, 128 KB unified L1/shared memory per SM (~100 KiB / 102.4 KB max configurable shared memory per SM) |
| **CPU (Reference Baseline)** | AMD Ryzen 9 9900X 12-Core Processor (single-threaded C++ reference) |
| **CUDA / Driver** | CUDA Toolkit 13.5 (`V13.5.79`), NVIDIA Driver `621.47` |
| **OS & Compiler** | Windows 11 (WDDM), Visual Studio 2026 Build Tools (`cl.exe`, MSVC 19.52, Release `/O2 /Ob2 /DNDEBUG`), CMake `>= 3.24` |

### 1.2 Workload: Single Pre-LN GPT-2 Transformer Block

This project accelerates **inference (forward pass)** of a single pre-LayerNorm (pre-LN), GPT-2-style causal decoder block using synthetic random FP32 tensors. All four dense linear projections are provided via cuBLAS (`linear_forward_cublas`, FP32 `cublasSgemm`); the five custom CUDA kernels are **LayerNorm**, **Attention**, **Softmax** (standalone), **Residual Addition**, and **GELU**.

**Forward-pass chain (10 compute stages):**
```text
x -> [1] LN1 -> [2] QKV GEMM (cuBLAS) -> (optional 3x cudaMemcpy2D split) -> [3] Causal MHA
  -> [4] Attn-Proj GEMM (cuBLAS) -> [5] Residual 1 (+x)
  -> [6] LN2 -> [7] FFN1 GEMM (cuBLAS) -> [8] GELU -> [9] FFN2 GEMM (cuBLAS)
  -> [10] Residual 2 (+resid1)
```
*(The standalone Softmax kernel is benchmarked and optimized independently at the attention score-matrix shape `4096 x 128`; inside `block_forward`, Attention computes its causal softmax internally.)*

**Reference model parameters:**

| Parameter | Symbol | Default Value | Tensor / Parallelism Impact |
|---|---:|---:|---|
| Batch size | `B` | `8` | Independent sequences; `ROWS = B * T = 1024` token rows |
| Sequence length | `T` | `128` | Causal attention is $O(T^2)$; `1024` tokens/batch |
| Model dimension | `C` | `256` | Feature width for LayerNorm, Residual (`262,144` floats = 1.05 MB), and Q/K/V (`[1024, 768]` interleaved = 3.15 MB) |
| Attention heads | `NH` | `4` | Head dimension `HS = C / NH = 64`; `B * NH * T = 4096` queries |
| FFN hidden width | `FFN` | `1024` (`4 * C`) | `ROWS * FFN = 1,048,576` floats (4.19 MB) input/output for GELU |

### 1.3 Mathematical Summary of the Five Custom Operations

1. **GELU (GPT-2 $\tanh$ approximation):**
   $$\text{GELU}(x) \approx 0.5\,x\left(1 + \tanh\!\left(\sqrt{\tfrac{2}{\pi}}\left(x + 0.044715\,x^3\right)\right)\right)$$
   Element-wise, independent across all $N$ elements.
2. **Residual Addition:**
   $$\text{out}_i = a_i + b_i$$
   Element-wise, strictly memory-bandwidth bound (2 reads + 1 write per float, 1 FLOP / 12 bytes = $0.083$ FLOP/B).
3. **Layer Normalization (per-row over $C$ channels, $\epsilon = 10^{-5}$):**
   $$\mu = \frac{1}{C}\sum_{c=0}^{C-1} x_c,\quad \sigma^2 = \frac{1}{C}\sum_{c=0}^{C-1}(x_c - \mu)^2,\quad y_c = \frac{x_c - \mu}{\sqrt{\sigma^2 + \epsilon}}\,\gamma_c + \beta_c$$
   Requires two row-wise reductions ($\mu$, $\sigma^2$) plus affine scale/shift.
4. **Numerically Stable Softmax (per-row over $C$ logits):**
   $$m = \max_c x_c,\quad d = \sum_{c=0}^{C-1} e^{x_c - m},\quad y_c = \frac{e^{x_c - m}}{d}$$
   Requires row-wise max and exponential-sum reductions.
5. **Causal Multi-Head Scaled Dot-Product Attention ($Q, K, V, O \in \mathbb{R}^{B \times T \times NH \times HS}$):**
   For each batch $b$, head $h$, and query position $t \in [0, T-1]$, compute scaled dot products $s_{t, t_2} = (Q_{b,h,t} \cdot K_{b,h,t_2}) / \sqrt{HS}$ for $0 \le t_2 \le t$ (causal mask), apply Softmax over $t_2 \in [0, t]$, and accumulate $O_{b,h,t} = \sum_{t_2=0}^{t} p_{t, t_2} V_{b,h,t_2}$.

### 1.4 Profiling, Benchmarking & Validation Methodology

Three complementary, **non-overlapping** GPU measurement regimes are used alongside the single-threaded C++ CPU reference, each matched to what it measures best:

1. **Nsight Compute (`ncu`, basic section set) — Per-Kernel Hardware Microarchitecture (Phase 1 & Phase 3):**
   - Runs at **locked GPU clocks (~2.32 GHz)**, **flushes the 48 MB L2 cache** between replays, and **serializes** every launch to collect exact hardware counters (`Achieved Occupancy`, `Waves Per SM`, `Compute (SM) Throughput`, `DRAM / L2 / L1/TEX Throughput`, register count, spills).
   - **Scope:** Standalone kernel optimization (Phase 1 baselines, block-size sweeps, Phase 3 v2/v3 kernels) and hardware-counter attribution of pipeline stages (including intermediate presets P2–P5). Because `ncu` replays kernels cold and serially, it is **not** used to evaluate multi-stream concurrency, `cudaMemcpy2D`, PCIe transfers, or dispatch overhead.
   - Medians are reported wherever isolated WDDM/profiler outlier launches skew the mean.
2. **Nsight Systems (`nsys`, `--trace=cuda,cublas`, `--cuda-graph-trace=node`) — System-Wide Timeline, Concurrency, Copies & Dispatch Gaps (Phase 2 & Final Pipeline P1/P6/P7):**
   - Captures nanosecond-accurate CUPTI timelines at **unlocked boost clocks** and with a **warm 48 MB L2 cache** across CPU CUDA Runtime/Driver API calls, GPU compute streams, `cuBLAS` internal kernels/memsets, CUDA Graph nodes, and copy engines (`HtoD`, `DtoH`, `DtoD`).
   - **Scope:** Authoritative warm-L2 stage breakdown of `block_forward` (P1, P6, P7, P7+`graph 1`), exact `cudaMemcpy2D` D2D copy and gap cost (`qkv_direct`), inter-kernel GPU idle gaps (`gpu` vs `graph 1`), true GPU stream concurrency and cuBLAS split-K behavior (`streams 4` vs `graph 4`), and PCIe transfer bandwidth / host blocking (`e2e 0` vs `e2e 1` vs `e2e 4`).
3. **Live Unprofiled CUDA-Event & Host-Clock Timings (`*_forward_test.exe`, `block_forward.exe`) — Zero-Overhead Wall-Clock Speedups:**
   - Runs without any CUPTI tracing overhead at unlocked boost clocks and warm L2, yielding the cleanest end-to-end wall-clock speedups across all 7 presets and full `N ∈ {1, 2, 4, 8}` sweeps (especially important on `streams 4/8` and `e2e 4/8`, where CUPTI host tracing amplifies per-call API latency across 52+ launches/pass).
   - *Standalone kernel test sizes & reps:* GELU & Residual `N = 1,048,576` (100 reps); LayerNorm `1024 x 256` (100 reps); Softmax `4096 x 128` (50 reps); Attention `B=8, T=128, NH=4, HS=64` (20 reps). Live standalone values and `block_forward` preset values are **medians of 5 warmed runs** (`GPU_REPS = 10` after warm-up).
4. **CPU Reference Timings:**
   - Single-threaded MSVC Release (`/O2 /Ob2 /DNDEBUG`) on the AMD Ryzen 9 9900X: median over repeated runs for each standalone kernel (`reference.cpp`) and `block_forward 1 cpu` (`268.04 ms`).
5. **Correctness Verification:**
   - Every kernel version, stream test, non-multiple-of-4 tail test, and all 7 pipeline presets (`gpu`, `streams`, `e2e`, `graph`) pass validation against the CPU reference oracle (`26/26` GoogleTest unit tests + all `block_forward` modes):

| Target | Versions / Modes Validated | Max Abs Diff vs CPU | Tolerance | Status |
|---|---|---:|---:|---|
| `gelu_forward` | v1, v2, v1/v2 4-streams, v2 tail (`N ∈ {1,3,5,1027}`) | `2.38e-07` | `1e-3` | PASS |
| `residual_forward` | v1, v2, v1/v2 4-streams, v2 tail (`N ∈ {1,3,5,1027}`) | `0` (exact) | `1e-4` | PASS |
| `layernorm_forward` | v1, v2, v1/v2 4-streams | `7.15e-07` (v1) / `1.43e-06` (v2) | `1e-3` | PASS |
| `softmax_forward` | v1, v2, v3, v1/v2/v3 4-streams | `1.49e-08` (v1) / `4.10e-08` (v2) / `4.84e-08` (v3) | `1e-3` | PASS |
| `attention_forward` | v1, v2, v3, v1/v2/v3 4-streams | `1.79e-07` (all) | `1e-3` | PASS |
| `block_forward` | Presets 1–7 (`gpu`, `streams`, `e2e`, `graph`) | `8.58e-06` – `9.06e-06` | `2e-2` | PASS |

---

## 2. Phase 1 — Baseline CUDA Implementations & Bottleneck Diagnosis

### 2.1 Baseline (`v1`) Design & CPU vs. CUDA v1 Comparison

The Phase 1 baseline kernels prioritize correctness and straightforward parallelism:
- **GELU v1 & Residual v1:** 1 thread per scalar element (`block = 256`, `grid = 4096` for `N = 1M`).
- **LayerNorm v1 & Softmax v1:** 1 thread per row (`block = 128`, `grid = 8` for LayerNorm `1024` rows, `grid = 32` for Softmax `4096` rows), iterating sequentially across $C$ channels.
- **Attention v1:** 1 thread per `(b, h, t)` query (`block = 128`, `grid = 32` for `4096` queries), storing per-query scores in a fixed `float scores[MAX_T]` array (`MAX_T = 256`).

| Kernel (Test Shape) | CPU Ref [us] | CUDA v1 Grid x Block | CUDA v1 NCU Med [us] | CUDA v1 Live [us] | Speedup vs CPU (NCU / Live) | Achieved Occ [%] | Waves / SM | SM / L1 / DRAM [%] | Primary Bottleneck |
|---|---:|---|---:|---:|---:|---:|---:|---|---|
| **GELU** (`1,048,576`) | 10,405.8 | `4096 x 256` | 11.26 | 12.0 | 924x / 867x | 74.0 | 14.22 | 25.6 / 23.6 / 60.7 | Per-thread `tanhf` + scalar issue overhead |
| **Residual** (`1,048,576`) | 144.1 | `4096 x 256` | 15.46 | 8.6 | 9.3x / 16.8x | 80.8 | 14.22 | 19.3 / 20.6 / 83.6 | Already DRAM-saturated (cold) / L2-saturated (warm) |
| **LayerNorm** (`1024 x 256`) | 214.0 | `8 x 128` | 69.95 | 55.8 | 3.1x / 3.8x | 8.3 | 0.01 | 1.3 / 84.4 / 3.3 | Tiny grid (40/48 SMs idle), uncoalesced reads, 3 passes |
| **Softmax** (`4096 x 128`) | 774.0 | `32 x 128` | 45.66 | 37.6 | 17.0x / 20.6x | 8.2 | 0.06 | 3.8 / 82.9 / 9.8 | Tiny grid (16/48 SMs idle), uncoalesced reads, 5 mem ops/elem |
| **Attention** (`8x128x4x64`) | 7,076.5 | `32 x 128` | 1,358.9 | 837.2 | 5.2x / 8.5x | 5.6 | 0.06 | 4.2 / 54.0 / 0.7 | Tiny grid, uncoalesced Q/K/V/O, local-mem `scores[]` spill, warp divergence |

*Note on Residual CPU speed:* On the Ryzen 9 9900X (64 MB L3 cache), the 12.6 MB Residual working set fits entirely in CPU L3, making the single-threaded CPU reference fast (`144 us`), whereas transcendental-heavy GELU (`10.4 ms`) and $O(T^2)$ Attention (`7.1 ms`) suffer heavily on a single CPU core.

### 2.2 Occupancy Analysis & Block-Size Exploration (`Profiling -> Hypothesis -> Test`)

On the RTX 5070 (48 SMs, max 1,536 threads/SM), achieving 100% theoretical occupancy requires choosing a block size that evenly divides 1,536 threads/SM (ignoring register/shared-memory limits). Importantly, **SM resident-block capacity (1 full wave = `blocks/SM × 48 SMs`)** must be distinguished from the **actual launched grid size**:

| Block Size (Threads) | Max Resident Blocks / SM | 1-Wave GPU Capacity (`× 48 SMs`) | Max Theoretical Occupancy | Trade-off |
|---:|---:|---:|---:|---|
| 512 | 3 | 144 | 100% | Largest per-block resources, highest `__syncthreads()` cost |
| 256 | 6 | 288 | 100% | Default for GELU/Residual (`4096` blocks = `14.22` waves) |
| 128 | 12 | 576 | 100% | Default for v1 LN/Softmax/Attention (only `8`/`32` blocks launched!) |
| 96 | 16 | 768 | 100% | Finer block granularity (tested on LayerNorm, Softmax, Attention v1) |
| 64 | 24 | 1,152 | 100% | Finest granularity before hitting max blocks/SM |

*(Non-divisors of 1,536 such as 5, 7, 9, 10, or 11 blocks/SM leave thread slots unused and cannot reach 100% theoretical occupancy.)*

Before rewriting any kernel algorithm, we followed a disciplined **Profiling → Hypothesis → Test → Redesign** loop across **all five** baseline (`v1`) kernels to test whether block-size tuning alone (`256 → 128` for element-wise kernels `b576`; `128 → 96` for row/query-wise kernels `b768`) could raise achieved occupancy and performance (Nsight Compute, RTX 5070, 101 launches LN/GELU/Res, 51 Softmax, 21 Attention):

| Kernel | Baseline Config (`v1`) | Baseline Med [us] | Baseline Occ / L1 [%] | Block-Size Sweep (`b576`/`b768`) | New Med [us] (Speedup) | New Occ / L1 [%] | Verdict |
|---|---|---:|---|---|---:|---|---|
| **LayerNorm v1** | `8 × 128` (8 SMs active) | 69.95 | 8.32% (`3.99` w) / 84.4% | `11 × 96` (`b768`, 11 SMs active) | **56.93*** (**1.23×**) | **6.05%** (`2.91` w) / **76.2%** | **Occ ↓ (-2.27 pp), time -18.6%:** 3 vs 4 warps/SM relieves L1 thrashing across 11 SMs, but 37 SMs remain idle. |
| **Softmax v1** | `32 × 128` (32 SMs active) | 45.66 | 8.25% (`3.96` w) / 82.9% | `43 × 96` (`b768`, 43 SMs active) | **36.26** (**1.26×**) | **6.07%** (`2.91` w) / **78.1%** | **Occ ↓ (-2.18 pp), time -20.6%:** spreading 3 warps/SM across 43 SMs boosts GPU mem `52.2→65.2%` & L2 `52.0→63.0%`, but still uncoalesced. |
| **Attention v1** | `32 × 128` (32 SMs active) | 1,358.9 | 5.60% (`2.69` w) / 54.0% | `43 × 96` (`b768`, 43 SMs active) | **1,270.0*** (**1.07×**) | **4.32%** (`2.08` w) / **45.2%** | **Occ ↓ (-1.27 pp), time -6.5%:** mild L1 relief (`54→45%`), but `scores[]` spills & causal divergence still dominate. |
| **GELU v1** | `4096 × 256` (`14.22` w/SM) | 11.26 | 74.01% (`35.52` w) / 23.6% | `8192 × 128` (`b576`, `14.22` w/SM) | 11.17 (1.01×) | 73.76% (`35.40` w) / 24.0% | **Flat (-0.25 pp occ):** already saturates all 48 SMs; needs vectorization + ILP (`float4`). |
| **Residual v1** | `4096 × 256` (`14.22` w/SM) | 15.46 | 80.76% (`38.76` w) / 20.6% | `8192 × 128` (`b576`, `14.22` w/SM) | 15.49* (1.00×) | 81.52% (`39.13` w) / 20.3% | **Flat (+0.76 pp occ):** already DRAM-saturated (`83.6% → 83.5%`); occupancy is not the bottleneck. |

*\*Outlier-robust medians: `layernorm_forward_b768` has 1 WDDM outlier launch (#79 at `1,105.5 us`, clean mean `56.94 ± 0.40 us`); `attention_forward_b768` has 1 outlier (#6 at `2,796.6 us`, clean mean `1,276.3 ± 20.2 us`); `residual_forward_b576` has 2 outliers (#52 `1,013.2 us`, #76 `656.1 us`, clean mean `15.69 ± 0.58 us`). `softmax_forward_b768` (`36.35 ± 0.34 us`) and `gelu_forward_b576` (`11.99 ± 1.47 us`) have zero outliers.*

**Microarchitectural insight — why `128 → 96` lowered occupancy yet sped up LayerNorm, Softmax, and Attention by `1.07×–1.26×`:**
- Because all three row/query-wise `v1` grids remain **smaller than 48 SMs** (`8 → 11` blocks in LayerNorm; `32 → 43` blocks in Softmax and Attention), every active SM executes **at most one block**. Shrinking each block from `128` threads (`4` warps) to `96` threads (`3` warps) mechanically reduces active warps per active SM (`4 → 3`, i.e., `8.33% → 6.25%` ceiling, pulled slightly lower to `6.05–6.07%` by the partially filled tail block of 64 active threads = 2 warps, and to `4.32%` in Attention by causal warp divergence).
- Yet spreading the same rows/queries across **34–37.5% more active SMs** (`8 → 11` SMs in LN; `32 → 43` SMs in Softmax/Attention) puts **25% fewer contending warps onto each active SM's L1 cache**, directly relieving per-SM L1 thrashing (`84.4% → 76.2%` LN, `82.9% → 78.1%` Softmax, `54.0% → 45.2%` Attention) and raising aggregate GPU memory throughput (`13.7% → 16.8%` LN, `52.2% → 65.2%` Softmax, `33.4% → 36.6%` Attention) and SM compute (`1.26% → 1.54%`, `3.82% → 5.10%`, `4.22% → 4.63%`).

**Key takeaway from Phase 1:** Block-size tuning alone cannot resolve any kernel's fundamental bottleneck. On element-wise kernels (`b576`), duration and occupancy are completely flat (`1.00×–1.01×`). On row/query-wise kernels (`b768`), shrinking blocks buys only a modest **`1.07×–1.26×`** L1-contention relief while *lowering* per-SM occupancy to `4.3–6.1%`, leaving `5–37` SMs idle, and failing to fix uncoalesced reads or spills—orders of magnitude short of changing parallelization granularity in Phase 3 (**11.4×** LayerNorm v2, **7.5×** Softmax v2, **18.4×** Attention v3).

---

## 3. Phase 3 — Kernel-Level Optimizations

*(Presented before Phase 2's full-pipeline stream analysis so that Preset 7 and "Best Phase 3" comparisons are fully defined.)*

### 3.1 Master Three-Way Performance Summary (CPU vs. Base CUDA v1 vs. Optimized CUDA)

| Kernel (Test Shape) | CPU Ref [us] | Base CUDA v1 (NCU Med / Live) [us] | Best Optimized CUDA (NCU Med / Live) [us] | Opt vs v1 (NCU / Live) | Opt vs CPU (NCU / Live) | Key Optimization |
|---|---:|---:|---:|---:|---:|---|
| **LayerNorm** (`1024 x 256`) | 214.0 | 69.95 / 55.8 | **v2: 6.16** / **9.1** | **11.4x** / **6.1x** | **34.7x** / **23.5x** | 1 warp/row, regs, `__shfl_xor_sync` |
| **Softmax** (`4096 x 128`) | 774.0 | 45.66 / 37.6 | **v2: 6.08** / **7.5** *(v3: 6.05 / 9.8)* | **7.5x** / **5.0x** | **127.3x** / **103.2x** | 1 warp/row, regs, `__shfl_xor_sync` *(v3 online: flat)* |
| **Attention** (`8x128x4x64`) | 7,076.5 | 1,358.9 / 837.2 | **v3: 73.73** / **60.7** *(v2: 1420 / 1050)* | **18.4x** / **13.8x** | **96.0x** / **116.6x** | KV smem tiling + 1 warp/query + online softmax |
| **GELU** (`1,048,576`) | 10,405.8 | 11.26 / 12.0 | **v2: 9.02** / **8.5** | **1.25x** / **1.41x** | **1,154x** / **1,224x** | 128-bit `float4` loads/stores + 4-way ILP |
| **Residual** (`1,048,576`) | 144.1 | 15.46 / 8.6 | **v2: 15.65** / **8.6** | **0.99x** / **1.00x** | **9.2x** / **16.8x** | 128-bit `float4` (3.3x less SM work; already BW-bound) |

*Note:* Live CUDA-event medians for <10 us kernels (LayerNorm v2, Softmax v2/v3, GELU v2, Residual v1/v2) include Windows WDDM launch jitter (~1–3 us); locked-clock Nsight Compute durations provide the cleanest hardware kernel-to-kernel comparison.

---

### 3.2 LayerNorm (`v2`) & Softmax (`v2`): One Warp per Row + Register Caching + Warp Shuffles

**Diagnosis of `v1`:**
1. **Severe under-utilization:** 1 thread/row launched only `8` blocks (LayerNorm, 40/48 SMs idle, `0.01` waves/SM) and `32` blocks (Softmax, 16/48 SMs idle, `0.06` waves/SM), capping achieved occupancy at `8.3%` / `8.2%`.
2. **Uncoalesced accesses:** Adjacent lanes read rows `C` floats apart (1,024 B / 512 B stride), touching 32 cache lines per warp load and saturating L1/TEX (`84.4%` / `82.9%`) while SM compute idled (`1.3%` / `3.8%`).
3. **Redundant memory passes:** LayerNorm v1 read `x` three times (mean, variance, normalize); Softmax v1 performed three passes totaling **5 global/cache accesses per element** (read `x` for max, read `x` + write `y` for `expf`, read `y` + write `y` for divide).

**Optimization (`v2`):**
- Assign **one 32-lane warp per row**, `8` warps (`256` threads) per block → grids expand to `128` blocks (LayerNorm) and `512` blocks (Softmax), activating all 48 SMs.
- Lane `l` owns columns `l, l+32, ...`: every warp load/store touches 32 consecutive floats (128 B) → **100% coalesced**.
- Each lane caches its `C/32` elements in registers (`8` floats for LayerNorm `C=256`, `4` floats for Softmax `C=128`), reducing global traffic to **1 read + 1 write** per element with zero register spilling.
- Reductions (`mean`, `var`, `max`, `sum`) use butterfly warp shuffles (`__shfl_xor_sync` in `include/warp_reduce.cuh`), requiring **zero shared memory and zero `__syncthreads()`**.

**Profiling results (Nsight Compute, RTX 5070, mean over 101 LN / 51 Softmax launches):**

| Metric | LayerNorm v1 | LayerNorm v2 | Softmax v1 | Softmax v2 |
|---|---:|---:|---:|---:|
| Duration, mean [us] | 70.03 | **6.16** | 45.62 | **6.12** |
| Speedup vs v1 | 1.0x | **11.4x** | 1.0x | **7.5x** |
| Grid x Block | `8 x 128` | `128 x 256` | `32 x 128` | `512 x 256` |
| Waves Per SM | 0.01 | 0.44 | 0.06 | 1.78 |
| Achieved Occupancy [%] | 8.3 | **44.2** | 8.2 | **76.0** |
| Achieved Active Warps / SM | 4.0 | 21.2 | 4.0 | 36.5 |
| L1/TEX Cache Throughput [%] | 84.4 | **17.9** | 82.9 | **41.7** |
| DRAM Throughput [%] | 3.3 | **27.6** | 9.8 | **53.8** |
| Compute (SM) Throughput [%] | 1.3 | 13.1 | 3.8 | 31.1 |
| Registers / thread | 40 | 26 | 40 | 28 |

**Analysis:**
- Both kernels shift from latency-bound, L1-thrashed baselines to memory-bound kernels (**11.4x** LayerNorm, **7.5x** Softmax).
- **L2 write absorption:** Softmax v2's logical bandwidth is `4.19 MB / 6.12 us = 685 GB/s` (> 672 GB/s DRAM peak) because the 2.10 MB output write is absorbed by the 48 MB L2 cache while DRAM serves mainly the 2.10 MB cold read (`53.8% × 672 GB/s × 6.12 us ≈ 2.21 MB`).
- **Why LayerNorm v2 stops at 44.2% occupancy / 27.6% DRAM:** `rows = 1024` exposes only `1024` warps vs. `2304` resident warp slots (`0.44` waves/SM), and `128` blocks divide unevenly across `48` SMs (`2` or `3` blocks/SM, so runtime is governed by the 3-block SMs). At ~6 us (~14k cycles), ramp-up/tail effects are substantial relative to the theoretical read lower bound (~1.6 us LN / ~3.1 us Softmax).

---

### 3.3 Softmax (`v3`): Parallel Online Normalizer

**Motivation & Implementation (Milakov & Gimelshein, arXiv:1805.02867, Sec. 3.1):**
Softmax v2 executes two sequential 5-step warp reductions (row max, then `expf` + sum). Softmax v3 computes lane-local `(m_lane, d_lane)` in registers and merges all 32 pairs in **one** 5-step `__shfl_xor_sync` reduction using:
$$m_{\text{new}} = \max(m_1, m_2),\quad d_{\text{new}} = d_1 e^{m_1 - m_{\text{new}}} + d_2 e^{m_2 - m_{\text{new}}}$$
Only the smaller-max term is rescaled per step (1 `expf`/step), followed by a single final rescaling `expf(m_lane - m) / d`. Launch geometry is identical to v2 (`512 x 256`).

**Profiling results (Nsight Compute, RTX 5070, 51 launches):**

| Metric | Softmax v1 | Softmax v2 | Softmax v3 |
|---|---:|---:|---:|
| Duration, mean [us] | 45.62 | 6.12 | 6.10 |
| Duration, median [us] | 45.66 | 6.08 | 6.05 |
| Duration, std. dev. [us] | — | 0.19 | 0.27 |
| Speedup vs v1 | 1.0x | 7.5x | 7.5x |
| Achieved Occupancy [%] | 8.2 | 76.0 | 73.5 |
| DRAM Throughput [%] | 9.8 | 53.8 | 55.8 |
| Compute (SM) Throughput [%] | 3.8 | 31.1 | 38.7 |
| L1/TEX Cache Throughput [%] | 82.9 | 41.7 | 48.4 |
| Registers / thread | 40 | 28 | 29 |

**Analysis:**
- **Result: No measurable speedup** (`6.12 -> 6.10 us`, `-0.4%`, well inside `sd = 0.19–0.27 us`).
- **Why:** The online normalizer's primary purpose is eliminating a second global-memory read of the input row. Softmax v2 **already achieved single-read execution** by holding all 4 floats/lane in registers (`C = 128`). Merging the two reductions trades a shorter dependency chain for extra arithmetic (`10` `expf` calls/lane instead of `4`, lifting SM throughput `31.1% -> 38.7%`), which is completely hidden behind DRAM bandwidth (`54–56%`).
- **When it *would* pay off:** For very wide rows (e.g., vocabulary Softmax with $C = 50\text{k}$) that cannot fit in registers, where online normalization eliminates an entire global-memory pass — and inside tiled Attention (v3 below), where scores would otherwise spill to local/global memory!

---

### 3.4 Causal Multi-Head Attention (`v2` & `v3`): Shared-Memory KV Tiling, Warp-per-Query & Online Softmax

**Diagnosis of `v1`:**
1. **Tiny grid:** `32 x 128` (1 thread/query) left 16/48 SMs idle (`0.06` waves/SM, `5.6%` occupancy, `4.2%` SM compute).
2. **Uncoalesced global reads & repeated output RMW:** Adjacent threads read `Q[t]`, `K[t2]`, `V[t2]` with stride `C = 256` floats (1,024 B) and read-modify-wrote `out[t]` `t+1` times in global memory.
3. **Local-memory spilling & fixed `MAX_T`:** `float scores[MAX_T]` (`1 KB/thread`) spilled to local memory, inflating L1 (`54.0%`) and L2 (`26.4%`) traffic and hard-capping `T <= 256`.
4. **Causal warp divergence:** Adjacent lanes owned consecutive `t` values, giving unequal causal loop lengths `0..t`.

**Optimization Step 1 — `v2` (Shared-Memory KV Tiling Only):**
- Isolates the assignment's required shared-memory KV tiling while keeping v1's 1-thread-per-query structure and 3-pass softmax (`scores[MAX_T]`).
- 3D grid `(ceil(T/64), NH, B) = (2, 4, 8) = 64` blocks of `64` threads (`ATTN_V2_BQ = 64`, `ATTN_V2_BKV = 32`).
- Threads cooperatively load `32 x HS` tiles of `K` (Pass 1) and `V` (Pass 3) into a reused `8.19 KB` dynamic shared-memory buffer (`s_tile`) up to the block's causal bound `q_tile_end`. All lanes read identical `s_tile[j * HS + s]` addresses simultaneously (32-way shared-memory broadcast, 0 bank conflicts).

**Optimization Step 2 — `v3` (KV Tiling + Warp-per-Query + FlashAttention-Style Online Softmax):**
- **1 warp (32 lanes) per query**, `ATTN_V3_BQ = 8` warps (`256` threads) per block → 3D grid `(16, 4, 8) = 512` blocks (`131,072` threads, `2.13` waves/SM).
- Each warp loads `Q[t]` once (coalesced) into registers (`q_reg[2]` for `HS = 64`) and accumulates `O[t]` in registers (`o_reg[2]`), writing `O[t]` once at the end.
- All 8 warps cooperatively load `32 x HS` tiles of `K` and `V` into dynamic shared memory (`s_K`, `s_V`, `16.38 KB/block`) with coalesced global loads and **0 shared-memory bank conflicts** (`lane` accesses bank `lane`).
- Dot products use `warp_reduce_sum` (`__shfl_xor_sync`); all 32 lanes share the same `t`, **eliminating causal warp divergence**.
- **Per-tile online softmax (`BKV = 32 == WARP_SIZE`):** Lane `j` holds `score[j]` in a register, all 32 lanes compute `expf(my_score - m_new)` in parallel once per 32-key tile, rescale `o_reg` once per tile, and broadcast weights via `__shfl_sync` while accumulating `s_V`. Eliminates `scores[MAX_T]`, local-memory spilling, and the `MAX_T` limit.

**Profiling results (Nsight Compute, RTX 5070, 21 launches each):**

| Metric | Attention v1 | Attention v2 | Attention v3 |
|---|---:|---:|---:|
| Duration, mean [us] | 1,657.6* | 1,430.0 | **73.79** |
| Duration, median [us] | 1,358.9 | 1,420.0 | **73.73** |
| Duration, std. dev. [us] | 766.4* | 90.0 | **1.81** |
| Speedup vs v1 (NCU median / mean) | 1.0x / 1.0x | 0.96x / 1.16x | **18.4x / 22.5x** |
| Live CUDA-Event (20 reps, median) [us] | 837.2 | 1,049.7 (0.80x) | **60.7 (13.8x)** |
| Grid x Block | `32 x 128` | `64 x 64` | `512 x 256` |
| Waves Per SM | 0.06 | 0.12 | **2.13** |
| Theoretical Occupancy [%] | 100.0 | 45.8 | 83.3 |
| Achieved Occupancy [%] | 5.60 | 5.79 | **70.15** |
| Achieved Active Warps / SM | 2.69 | 2.78 | **33.67** |
| Dynamic Shared Mem / Block [KB] | 0 | 8.19 | 16.38 |
| Compute (SM) Throughput [%] | 4.22 | 4.26 | **74.50** |
| Memory Throughput [%] | 33.38 | 33.47 | **74.50** |
| L1/TEX Cache Throughput [%] | 53.97 | 56.86 | **92.35** |
| L2 Cache Throughput [%] | 26.37 | 23.88 | **9.76** |
| DRAM Throughput [%] | 0.70 | 0.91 | 7.09 |
| Registers / thread | 40 | 40 | 40 |
| Elapsed Cycles (launch 0) | 3,155,135 | 3,290,971 | **166,366** |

*\*Attention v1 had 3 outlier NCU launches at 3.29–3.65 ms; median `1,358.9 us` is the fair NCU baseline.*

**Analysis:**
- **Why `v2` alone regressed (`1358.9 -> 1420.0 us` NCU median, `837.2 -> 1049.7 us` live):** Tiling worked as intended on the memory hierarchy (L2 throughput fell `26.4% -> 23.9%`; average DRAM active cycles dropped `149.6k -> 114.5k`). However, `K` and `V` are only 1 MB each and already fit in the 48 MB L2 cache, while v2 left occupancy flat (`5.60% -> 5.79%`), SM compute at `4.26%`, `Q`/`out` uncoalesced, and `scores[256]` spilling to local memory — while adding `__syncthreads()` barriers and an uneven `64`-block / `48`-SM 2-wave tail.
- **Why `v3` delivered an 18.4x NCU median (22.5x mean) / 13.8x live speedup:**
  1. **Occupancy:** `512` blocks (`2.13` waves/SM) lifted achieved occupancy `5.6% -> 70.2%` (theoretical `83.3%` because `16.38 KB/block` caps each SM at `5` resident blocks).
  2. **Memory hierarchy shift:** L2 throughput dropped **2.7x** (`26.4% -> 9.8%`), while L1/TEX (which includes shared memory on NVIDIA GPUs) jumped to `92.4%` reflecting bank-conflict-free reuse of `s_K` and `s_V`.
  3. **Compute utilization:** SM throughput jumped **17.7x** (`4.22% -> 74.50%`), turning Attention from severely latency-bound into a well-balanced compute / shared-memory-throughput-bound kernel with no spilling (`40` regs/thread) and no `MAX_T` cap.

---

### 3.5 GELU (`v2`) & Residual Addition (`v2`): Vectorized 128-Bit (`float4`) Memory Accesses

**Motivation & Implementation:**
Unlike LayerNorm/Softmax/Attention, GELU v1 and Residual v1 already had high occupancy (`74.0%`, `80.8%`) and coalesced grids (`4096 x 256`, `14.22` waves/SM), but issued scalar 32-bit loads/stores:
- **GELU v1** only reached `60.7%` DRAM throughput (`25.6%` SM) due to `tanhf` latency and per-thread scalar overhead.
- **Residual v1** already reached `83.6%` DRAM throughput, yet still burned `19.3%` SM throughput on scalar address/memory-issue instructions.

In **`v2`**, each thread loads/stores **4 consecutive floats** via CUDA's 128-bit `float4` type (`LDG.E.128` / `STG.E.128`, 512 B contiguous/warp) with `__restrict__` pointers:
- Grid shrinks 4x (`4096 x 256` → `1024 x 256`, `3.56` waves/SM), cutting threads and memory instructions 4x.
- GELU v2 evaluates 4 independent `gelu_elem` calls per thread, exposing **4-way ILP** to overlap `tanhf` latency with memory accesses.
- Launchers check 16-byte alignment (`alignof(float4)`) with safe fallback to v1; trailing `N % 4` elements are handled by thread `idx == N / 4` (verified by `V2NonMultipleOf4`).

**Profiling results (Nsight Compute, 101 launches, cold L2; Live CUDA-events, 100 reps, median of 5 warmed runs, `N = 1,048,576`):**

| Metric | GELU v1 | GELU v2 | Residual v1 | Residual v2 |
|---|---:|---:|---:|---:|
| NCU Duration, mean [us] | 12.04 | **9.15** | 20.17* | 15.82 |
| NCU Duration, median [us] | 11.26 | **9.02** | 15.46 | 15.65 |
| NCU Duration, std. dev. [us] | 1.32 | **0.46** | 45.40* | **0.53** |
| NCU Speedup vs v1 (median / mean) | 1.0x | **1.25x / 1.32x** | 1.0x | **0.99x / 0.99x*** |
| Live CUDA-Event (warm L2, 5-run med) [us] | 12.0 | **8.5 (1.41x)** | 8.6 | **8.6 (1.00x)** |
| Grid x Block | `4096 x 256` | `1024 x 256` | `4096 x 256` | `1024 x 256` |
| Waves Per SM | 14.22 | 3.56 | 14.22 | 3.56 |
| Theoretical / Achieved Occupancy [%] | 100.0 / 74.01 | 100.0 / **75.42** | 100.0 / 80.76 | 100.0 / **81.23** |
| DRAM Throughput [%] | 60.74 | **74.88** | 83.55 | **84.08** |
| L1/TEX Cache Throughput [%] | 23.63 | 30.45 | 20.57 | 18.92 |
| L2 Cache Throughput [%] | 27.76 | 34.07 | 34.48 | 34.19 |
| Compute (SM) Throughput [%] | 25.59 | 23.03 | 19.28 | **5.79** |
| Registers / thread | 16 | 32 | 16 | 40 |
| Elapsed Cycles (median) | 25,270 | **20,033** | 35,244 | 35,816 |

*\*Residual v1 had one NCU outlier launch (#37 at `471.81 us`); excluding it, mean is `15.65 us` (`sd = 0.70 us`), giving `0.99x` (flat) vs Residual v2 (`15.82 us`).*

**Analysis — Contrasting GELU v2 vs. Residual v2:**
- **GELU v2 genuinely speeds up in both regimes (`1.25x` NCU median / `1.32x` mean; `1.41x` live warm-L2):** Because GELU v1 was under-saturating DRAM (`60.7%`), 128-bit loads + 4-way `tanhf` ILP lifted DRAM throughput by **+14.1 pp** (`60.7% -> 74.9%`), cut variance ~3x, and achieved `~917 GB/s` logical bandwidth (with the 4.19 MB write absorbed by L2).
- **Residual v2 is a textbook memory-ceiling result (`0.99x` NCU, `1.00x` warmed live):**
  - Under cold-DRAM NCU, Residual v1 already saturated DRAM at `83.55%` (`8.39 MB` cold reads at `~562 GB/s` ≈ `14.9 us` vs `15.46 us` measured); vectorization cannot beat the physical DRAM ceiling, so duration stays flat (`15.65 us`, `84.08%` DRAM).
  - Under warmed live CUDA-event timing, `12.58 MB` fits inside the 48 MB L2 cache and **both v1 and v2 saturate L2 bandwidth at `8.6 us` (`~1.46 TB/s`)**. *(Methodological note: cold-start single runs can show ~12 us on the very first `V1` test due to GPU boost-clock P-state ramp-up, which can create a misleading ~1.4–1.5x illusion if not warmed; 5 warmed runs confirm both v1 and v2 tie at `8.6 us`.)*
  - Even though wall-clock time is flat, `float4` clearly achieved its microarchitectural objective: **SM compute/issue throughput dropped 3.3x (`19.28% -> 5.79%`)** with **zero occupancy loss** (`40 regs × 1536 threads/SM = 61,440 <= 65,536`, keeping theoretical occupancy at `100%` and achieved occupancy at `81.2%`).

---

## 4. Phase 2 — Asynchronous Operations, CUDA Streams & CUDA Graphs

### 4.1 What Was Implemented

- **Stream-aware kernel launchers:** Overloaded all 5 launchers with `cudaStream_t` (preserving original default-stream signatures).
- **`V*Streams` unit tests:** Split each standalone kernel's input into 4 equal slices on 4 `cudaStreamNonBlocking` streams (fork/join with `cudaEventRecord` / `cudaStreamWaitEvent`).
- **`block_forward streams N`:** Splits the `B = 8` sequences into `N` independent slices (`N ∈ {1, 2, 4, 8}`), each running the full block on its own non-blocking stream with a dedicated cuBLAS handle (`cublasSetStream`). Valid because every operation is row-wise or per-sequence.
- **`block_forward e2e N`:** End-to-end host-clock (`std::chrono::steady_clock`) timing including activation transfers (`1.05 MB` H2D input `x` + `1.05 MB` D2H output; weights remain device-resident). `N = 0` is the synchronous pageable `cudaMemcpy` baseline; `N >= 1` uses page-locked memory (`cudaMallocHost`) + `cudaMemcpyAsync` with breadth-first submission to overlap H2D, compute, and D2H across slices.
- **`block_forward graph N`:** Captures the `N`-stream fork/join DAG once via `cudaStreamBeginCapture` / `cudaGraphInstantiate` and replays it with `cudaGraphLaunch`.
- **Profiling tool choice:** All Phase 2 pipeline concurrency, copy-engine transfer, and dispatch-gap diagnostics below are measured directly with **Nsight Systems (`nsys`)**, paired with unprofiled live CUDA-event / host-clock sweeps.

### 4.2 Per-Kernel Live CUDA-Event Timings (1 Stream vs. 4 Streams)

Medians of 5 warmed runs (`*_forward_test.exe`, warm L2, no profiler serialization):

| Kernel | v1 (1 stream) [us] | v1 (4 streams) [us] | v1 Ratio (4s/1s) | Best Phase 3 (1 stream) [us] | Best Phase 3 (4 streams) [us] | Best Ratio (4s/1s) |
|---|---:|---:|---|---:|---:|---|
| **GELU** | 12.0 | 20.0 | 1.67x slower | v2: 8.5 | v2: 20.7 | 2.44x slower |
| **Residual** | 8.6 | 19.4 | 2.26x slower | v2: 8.6 | v2: 21.3 | 2.48x slower |
| **LayerNorm** | 55.8 | 56.1 | 1.01x (flat) | v2: 9.1 | v2: 20.6 | 2.26x slower |
| **Softmax** | 37.6 | 40.0 | 1.06x slower | v2: 7.5 *(v3: 9.8)* | v2: 20.0 *(v3: 20.2)* | 2.67x slower |
| **Attention** | 837.2 | 839.8 | 1.00x (flat) | **v3: 60.7** *(v2: 1049.7)* | **v3: 46.9** *(v2: 861.2)* | **0.77x (1.29x faster)** |

**Key findings (standalone kernels):**
1. **True concurrency confirmed, yet `v1` gains nothing:** LayerNorm v1 (`55.8 -> 56.1 us`), Softmax v1 (`37.6 -> 40.0 us`), and Attention v1 (`837.2 -> 839.8 us`) finish in ~1x single-stream time (not 4x), proving concurrent GPU execution — but splitting rows across streams leaves per-thread serial work and total exposed blocks unchanged. *(Isolated 1/4-slice `ncu` hardware counters confirm the same root cause: latency-bound `v1` slices take ~1x full duration while bandwidth-bound GELU/Residual slices lose DRAM efficiency `60.7% -> 38.0%` and `83.6% -> 59.6%`.)*
2. **~20 us WDDM launch-overhead floor on short kernels:** Every optimized <10 us kernel (`GELU v2`, `Residual v2`, `LayerNorm v2`, `Softmax v2/v3`) degrades to `~20–21 us` (`2.3x–2.7x` slower) under 4 streams due to ~5 us/launch Windows WDDM dispatch overhead.
3. **Standalone exception — tail-effect hiding in Attention v3 (`60.7 -> 46.9 us`, `1.29x` faster):** Attention v3 launches `512` blocks on `48` SMs (`240` resident block slots/wave → 2 full waves + a `32`-block tail leaving `16` SMs idle). Pipelining `128`-block slices across 4 streams in the 20-rep loop overlaps the tail of one launch with the head of the next.

### 4.3 Nsight Systems (`nsys`) Timeline & Trace Diagnostics (`block_forward`, Preset 7)

Direct CUPTI timelines (`nsys_preset7_*.sqlite`, 10 timed passes after warm-up, `--trace=cuda,cublas`, `--cuda-graph-trace=node`) explain the exact hardware and host-driver mechanisms behind every Phase 2 result:

| `nsys` Trace (Preset 7) | Kernels / Pass | Kernel Sum / Pass [us] | Kernel Concurrency (`sum/union`) | Copy Sum / Pass [us] | GPU Active [%] | GPU Idle Gaps / Pass [us] | Host API Submit Span / Pass [us] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`gpu`** (1 stream) | 10 | 194.2 | 1.00x | 0.0 | 86.0% | 31.8 *(23.2 within-pass)* | 192.3 (`14` calls) |
| **`graph 1`** (1-stream graph) | 10 | 192.5* | 1.00x | 0.0 | **96.0%** | **10.6** *(8.4 within-pass)* | **43.2** (`1` `cudaGraphLaunch`) |
| **`streams 4`** (4 streams) | **52** | **347.7** | **1.01x** | 0.0 | 56.7% | 265.6 | **613.3** (`72` calls) |
| **`graph 4`** (4-stream graph) | **52** | 595.6 | **2.64x** | 0.0 | **86.9%** | 34.1 | 160.7 (`1` `cudaGraphLaunch`) |
| **`e2e 0`** (pageable sync) | 10 | 195.0 | 1.00x | 73.3 (`30.8/30.0 GB/s`) | 51.4% | 254.8 *(308.4 inter-pass)* | 544.5 (`cudaMemcpy`: **397.7**) |
| **`e2e 1`** (pinned async, 1s) | 10 | 195.0 | 1.00x | **58.3** (`36.3/37.8 GB/s`) | **65.9%** | **131.7** *(140.6 inter-pass)* | 349.5 (`cudaMemcpyAsync`: **20.2**) |
| **`e2e 4`** (pinned async, 4s) | **52** | **347.1** | **1.00x** | 62.3 (`35.5/33.4 GB/s`) | 24.1% | 1,289.0 *(1.0% overlap)* | 1,696.6 (`80` calls) |

*\*`graph 1` stage median sum (`192.5 us`, single-pass median span `201.2 us`, `min 198.2 us`); two passes experienced brief WDDM preemption spikes affecting the 10-pass mean. Note also that CUPTI host tracing adds overhead when submitting 52–80 API calls/pass (`streams 4`, `e2e 4`); unprofiled live timings in Section 4.4 give the clean wall-clock totals.*

**What Nsight Systems directly proves (invisible to Nsight Compute):**
1. **Why `streams 4` fails — TWO compounding penalties:**
   - **cuBLAS split-K kernel explosion (`10 → 52` kernels/pass, `1.79x` more GPU work):** Shrinking GEMM batch rows `1024 → 256` forces cuBLAS off `magma_sgemmEx_kernel` onto CUTLASS split-K GEMMs plus **12 extra `splitKreduce_kernel` launches per pass** (`52` kernels/pass instead of `40`!). Total GPU kernel compute inflates **1.79x** (`194.2 → 347.7 us/pass`: Attention `57.4 → 93.7 us`, cuBLAS GEMMs `125.8 → 226.2 us`).
   - **Host-submission starvation (`1.01x` kernel concurrency):** Submitting 52 kernels + 4 memsets + 16 events/pass consumes `613.3 us/pass` on the CPU, starving the GPU (`43.3%` idle) so the 4 streams achieve virtually **zero overlap** (`1.01x`).
2. **How `graph 4` unlocks true hardware concurrency (`2.64x`) — yet still loses to `graph 1`:**
   - Removing host dispatch via CUDA Graph immediately raises GPU kernel concurrency from **`1.01x → 2.64x`** (`595.6 us` kernel sum overlapping into `226.0 us` GPU union; GPU active `56.7% → 86.9%`, total GPU span `612.6 → 260.1 us`).
   - Yet `graph 1` (`201.2 us` median) still beats `graph 4` (`260.1 us`) because of the 52-kernel split-K inflation and 4-slice SM/cache contention (`Attention v3` stretches `23.4 → 37.0 us/slice` when 4 slices contend simultaneously).
3. **Why `graph 1` beats `gpu` — 12–17x inter-kernel gap collapse:**
   - In `Preset 7 gpu`, 9 within-pass GPU idle gaps sum to **`23.18 us`**: seven normal inter-kernel gaps (`1.57–2.86 us`, median `2.02 us`) plus two `~4.0–4.1 us` gaps where cuBLAS issues `cudaMemsetAsync` to zero split-K outputs before `Attn-Proj` and `FFN2`.
   - Under `graph 1`, **all 7 non-memset gaps collapse to `0.16 us`** (`>12x–17x` smaller!), slashing total within-pass gaps **`23.18 → 8.42 us`** (`-14.8 us`, leaving only the two `3.6–3.7 us` cuBLAS memset gaps), raising GPU active time **`86.0% → 96.0%`**, and cutting host submission **4.45x** (`192.3 → 43.2 us/pass`, `14 → 1` API call).
4. **Why `e2e 1` beats both `e2e 0` and `e2e 4`:**
   - **Direct DMA + non-blocking host:** Switching from pageable `cudaMemcpy` (`e2e 0`) to pinned `cudaMallocHost` + `cudaMemcpyAsync` (`e2e 1`) lifts PCIe copy-engine throughput ~20% (`H2D 34.0 → 28.9 us` at `36.3 GB/s`; `D2H 34.9 → 27.8 us` at `37.8 GB/s`) **and** eliminates the massive **`397.7 us/pass` synchronous host stall** (`cudaMemcpyAsync` takes just `20.2 us/pass`), more than halving the inter-pass GPU idle gap (`308.4 → 140.6 us`) and raising GPU active time `51.4% → 65.9%`.
   - **Zero meaningful overlap in `e2e 4`:** Four 256 KB H2D (`7.39 us`) + four 256 KB D2H (`7.86 us`) copies sum to `62.3 us/pass` (worse than `e2e 1`'s `58.3 us`) and achieve only **`0.62 us/pass` (`1.0%`) copy-compute overlap**, while 52 kernels + 8 copies/pass flood host dispatch and collapse GPU active time to `24.1%`.

### 4.4 Full Pipeline Unprofiled Live Scaling (`gpu`, `streams N`, `e2e N`, `graph N`)

Unperturbed live timings on **Preset 1** (all v1 + 3 `cudaMemcpy2D` splits) and **Preset 7** (best Phase 3 kernels + `qkv_direct`). Baseline rows (`gpu`, `e2e 0`, `e2e 1`, `graph 1`) are 5-run medians; `N`-stream sweeps are 3-run medians (`GPU_REPS = 10`):

| Execution Mode | Preset 1 (All v1) [ms] | Preset 1 vs Base | Preset 7 (Best + `qkv_direct`) [ms] | Preset 7 vs Base |
|---|---:|---|---:|---|
| `gpu` (default stream, compute only) | 1.1182 | 1.00x (base) | 0.2198 | 1.00x (base) |
| `streams 1` | 1.1450 | 1.02x slower | 0.2208 | 1.00x (flat) |
| `streams 2` | 1.2305 | 1.10x slower | 0.2334 | 1.06x slower |
| `streams 4` | 1.3602 | 1.22x slower | 0.3614 | 1.64x slower |
| `streams 8` | 1.4362 | 1.28x slower | 0.6857 | 3.12x slower |
| `e2e 0` (sync, pageable H2D+D2H) | 1.3860 | 1.00x (e2e base) | 0.4939 | 1.00x (e2e base) |
| **`e2e 1` (pinned, 1 stream)** | **1.2484** | **0.90x (1.11x faster)** | **0.3430** | **0.69x (1.44x faster)** |
| `e2e 2` (pinned, 2 streams) | 1.2620 | 0.91x (1.10x faster) | 0.3689 | 0.75x (1.34x faster) |
| `e2e 4` (pinned, 4 streams) | 2.0991 | 1.51x slower | 0.5178 | 1.05x slower |
| `e2e 8` (pinned, 8 streams) | 1.8346 | 1.32x slower | 0.8500 | 1.72x slower |
| **`graph 1` (CUDA Graph, 1 stream)** | 1.1276 | 1.01x (flat vs `gpu`) | **0.2035** | **0.93x (1.08x faster vs `gpu`)** |
| `graph 2` (CUDA Graph, 2 streams) | 2.6942 | 2.41x slower | 0.2215 | 1.01x (flat vs `gpu`) |
| `graph 4` (CUDA Graph, 4 streams) | 2.9613 | 2.65x slower | 0.2491 | 1.13x slower |
| `graph 8` (CUDA Graph, 8 streams) | 3.0280 | 2.71x slower | 0.2572 | 1.17x slower |

**Phase 2 summary:** Multi-stream compute slicing (`streams N > 1`) degrades monotonically up to **3.12x slower** on Preset 7 due to cuBLAS split-K kernel inflation + WDDM host starvation; **pinned memory (`e2e 1`)** cuts E2E latency **1.44x** (`0.4939 → 0.3430 ms`, saving `~151 us`) by eliminating pageable staging stalls; and **CUDA Graph (`graph 1`)** achieves the fastest device-only pass (**`0.2035 ms`, `1.080x`** over `gpu`) by collapsing inter-kernel dispatch gaps to `0.16 us` (and beats `streams 8` by **2.67x** at `N = 8`). *(Preset 1 `graph 2/4/8` regress to `2.69–3.03 ms` due to captured `cudaMemcpy2DAsync` D2D nodes absent in Preset 7.)*

---

## 5. End-to-End Pipeline Integration & Synthesis

### 5.1 Incremental Preset Ladder

Each preset adds **one** optimization on top of the previous preset so every contribution is measured in isolation (`B=8, T=128, C=256, NH=4, HS=64, FFN=1024`, `ROWS=1024`, CPU baseline = **`268.0361 ms`**):

| Config | Change Introduced | LN | Attn | Res | GELU | QKV Split | Mode |
|---|---|---|---|---|---|---|---|
| CPU Baseline | Single-threaded C++ reference | CPU | CPU | CPU | CPU | CPU copy | CPU |
| **Preset 1** | All Phase 1 v1 kernels | v1 | v1 | v1 | v1 | 3x `cudaMemcpy2D` | `gpu` |
| **Preset 2** | + LayerNorm v2 (warp/row, regs) | **v2** | v1 | v1 | v1 | 3x `cudaMemcpy2D` | `gpu` |
| **Preset 3** | + Attention v2 (KV smem tiling only) | v2 | **v2** | v1 | v1 | 3x `cudaMemcpy2D` | `gpu` |
| **Preset 4** | + Attention v3 (tiling + warp/q + online) | v2 | **v3** | v1 | v1 | 3x `cudaMemcpy2D` | `gpu` |
| **Preset 5** | + Residual v2 (`float4`) | v2 | v3 | **v2** | v1 | 3x `cudaMemcpy2D` | `gpu` |
| **Preset 6** | + GELU v2 (`float4` + 4-way ILP) | v2 | v3 | v2 | **v2** | 3x `cudaMemcpy2D` | `gpu` |
| **Preset 7** | + `qkv_direct` (read interleaved `ld = 3*C`) | v2 | v3 | v2 | v2 | **None** | `gpu` |
| **Preset 7 + `graph 1`** | + CUDA Graph capture (1 stream) | v2 | v3 | v2 | v2 | None | `graph 1` |

### 5.2 Overall Pipeline Progression (Device-Only & End-to-End)

Live wall-clock timings (5-run medians) are paired with **Nsight Systems warm-L2 pass breakdowns** for the key milestone presets (`P1`, `P6`, `P7`, `P7 + graph 1`); intermediate presets (`P2`–`P5`) retain their `ncu` custom/cuBLAS attribution without duplicating `nsys` timings:

| Config | Live CUDA-Event [ms] | Delta vs Prev [us] | Incremental Speedup | Cumulative vs P1 | Speedup vs CPU | `nsys` Warm-L2 Pass Span (Kernels + D2D/Gaps) [us] | Custom / cuBLAS Share |
|---|---:|---:|---:|---:|---:|---|---:|
| CPU Baseline | 268.0361 | — | — | — | 1.0x | — | ~7% / ~93% (naive GEMMs) |
| **Preset 1 (Base)** | 1.1182 | — | 1.000x | 1.00x | 239.7x | `1,117.0` (`1,078.8` + `4.98` D2D + `30.5` gaps) | **88.2% / 11.8%** (`nsys`) |
| **Preset 2 (+LN v2)** | 1.0136 | -104.6 | **1.103x** | 1.10x | 264.4x | *(NCU: LN1+LN2 `-128.8 us`, 11.3x)* | 88.0% / 12.0% (`ncu`) |
| **Preset 3 (+Attn v2)** | 1.2277 | +214.1 | **0.826x** (slower) | 0.91x | 218.3x | *(NCU: Attn `+147.2 us`, 5.8% occ)* | 89.1% / 10.9% (`ncu`) |
| **Preset 4 (+Attn v3)** | **0.2370** | **-990.7** (-776.6 vs P2) | **5.180x** (4.28x vs P2) | **4.72x** | **1,131.0x** | *(NCU: Attn `1343 → 72.9 us`, 70.1% occ)* | 39.2% / 60.8% (`ncu`) |
| **Preset 5 (+Res v2)** | 0.2367 | -0.3 | 1.001x (flat) | 4.72x | 1,132.4x | *(NCU: Res `0.89` waves/SM, SM `-3.3x`)* | 39.4% / 60.6% (`ncu`) |
| **Preset 6 (+GELU v2)** | 0.2358 | -0.9 | 1.004x | 4.74x | 1,136.7x | `228.6` (`193.3` + `4.89` D2D + `30.8` gaps) | **34.9% / 65.1%** (`nsys`) |
| **Preset 7 (+`qkv_direct`)** | **0.2198** | **-16.0** | **1.073x** | **5.09x** | **1,219.5x** | **`216.3`** (`193.6` + `0` D2D + `23.2` gaps) | **35.0% / 65.0%** (`nsys`) |
| **Preset 7 + `graph 1`** | **0.2035** | **-16.3** | **1.080x** | **5.49x** | **1,317.1x** | **`201.2`** (`192.5` + `0` D2D + **`8.4`** gaps) | **34.8% / 65.2%** (`nsys`) |

*Reconciling every microsecond:* In Nsight Systems' warm-L2 timeline, `Preset 7 gpu` (`193.6 us` kernels + `23.2 us` within-pass dispatch gaps = **`216.8 us`**) matches unprofiled live CUDA-event timing (`219.8 us`) within `1.4%`, and `Preset 7 + graph 1` (`192.5 us` kernels + `8.4 us` gaps = **`200.9 us`**) matches live `203.5 us` within `1.3%`.

**End-to-End with Host↔Device Activation Transfers (`1.05 MB` H2D + `1.05 MB` D2H, host clock + `nsys` copy-engine breakdown):**

| Config | Live Host-Clock E2E [ms] | `nsys` Copy Engine H2D / D2H [us] | `nsys` Host Copy API / Inter-Pass Gap [us] | Speedup vs P1 `e2e 0` | Speedup vs CPU |
|---|---:|---|---:|---:|---:|
| Preset 1 `e2e 0` (sync, pageable) | 1.3860 | — | — | 1.00x | 193.4x |
| Preset 1 `e2e 1` (pinned, 1 stream) | 1.2484 | — | — | 1.11x | 214.7x |
| Preset 7 `e2e 0` (sync, pageable) | 0.4939 | `34.0 / 34.9` (`30.8 / 30.0 GB/s`) | `397.7` / `308.4` (`51.4%` active) | 2.81x | 542.7x |
| **Preset 7 `e2e 1` (pinned, 1 stream)** | **0.3430** | **`28.9 / 27.8`** (`36.3 / 37.8 GB/s`) | **`20.2` / `140.6`** (`65.9%` active) | **4.04x** (**1.44x** vs P7 `e2e 0`) | **781.4x** |

### 5.3 Per-Stage Warm-L2 Breakdown (`nsys`) & Hardware Utilization (`ncu`): Preset 1 vs. Preset 7

Combining **Nsight Systems** for authoritative warm-L2 execution time (`us` and `%` of pass) with **Nsight Compute** exclusively for hardware microarchitecture counters (`Occ / SM / DRAM %`) gives a complete, non-overlapping view:

| Pipeline Stage | P1 Grid x Block | P1 `nsys` Med [us] (% kern) | P1 `ncu` Occ / SM / DRAM [%] | P7 Grid x Block | P7 `nsys` Med [us] (% kern) | P7 `ncu` Occ / SM / DRAM [%] | Stage Speedup (`nsys`) |
|---|---|---:|---|---|---:|---|---:|
| 1. **LN1** (custom) | `8 x 128` | 53.09 (4.9%) | 8.3 / 1.3 / 3.3 | `128 x 256` | **2.11** (1.1%) | 44.2 / 12.7 / 26.1 | **25.2x** |
| 2. QKV GEMM (`cuBLAS` `magma`) | `12x16 x 8x16` | 26.93 (2.5%) | 28.0 / 59.1 / 8.3 | `12x16 x 8x16` | 26.83 (13.9%) | 28.0 / 59.1 / 8.2 | 1.00x |
| *(QKV Split: 3× `cudaMemcpy2D`)* | *3× 1 MB D2D* | *4.98 (+9.05 gap)* | *— (`630 GB/s`)* | *Eliminated* | ***0.00*** *(gap `1.89`)* | *—* | *Removed* |
| 3. **Attention** (custom) | `32 x 128` | 835.97 (77.5%) | 5.6 / 4.4 / 0.8 | `(16,4,8) x 256` | **57.39** (29.6%) | 70.0 / 74.5 / 7.3 | **14.6x** |
| 4. Attn-Proj (`cuBLAS` `cutlass`) | `64x1x4 x 128` | 16.86 (1.6%) | 28.0 / 39.2 / 11.9 | `64x1x4 x 128` | 16.74 (8.6%) | 28.0 / 39.7 / 11.0 | 1.01x |
| 5. **Residual 1** (custom) | `1024 x 256` | 1.65 (0.2%) | 77.5 / 14.4 / 59.2 | `256 x 256` | **1.28** (0.7%) | 59.6 / 4.3 / 57.7 | **1.29x** |
| 6. **LN2** (custom) | `8 x 128` | 52.98 (4.9%) | 8.3 / 1.2 / 3.5 | `128 x 256` | **2.14** (1.1%) | 44.2 / 12.8 / 26.3 | **24.8x** |
| 7. FFN1 GEMM (`cuBLAS` `magma`) | `16x16 x 8x16` | 38.22 (3.5%) | 34.7 / 56.7 / 10.0 | `16x16 x 8x16` | 37.94 (19.6%) | 34.7 / 56.8 / 8.8 | 1.01x |
| 8. **GELU** (custom) | `4096 x 256` | 5.73 (0.5%) | 73.9 / 24.7 / 62.4 | `1024 x 256` | **3.60** (1.9%) | 75.5 / 21.5 / 73.0 | **1.59x** |
| 9. FFN2 GEMM (`cuBLAS` `cutlass`) | `32x1x6 x 128` | 45.63 (4.2%) | 21.5 / 44.1 / 14.5 | `32x1x6 x 128` | 44.24 (22.9%) | 21.5 / 44.1 / 14.9 | 1.03x |
| 10. **Residual 2** (custom) | `1024 x 256` | 1.73 (0.2%) | 77.3 / 14.3 / 57.6 | `256 x 256` | **1.28** (0.7%) | 58.1 / 4.4 / 57.7 | **1.35x** |
| **Subtotal: 6 Custom Kernels** | — | **951.14** (88.2%) | — | — | **67.81** (35.0%) | — | **14.03x** |
| **Subtotal: 4 cuBLAS GEMMs** | — | **127.65** (11.8%) | — | — | **125.75** (65.0%) | — | 1.02x |
| **Total All 10 Kernels (`nsys`)** | — | **1,078.79** (100%) | — | — | **193.56** (100%) | — | **5.57x** |
| **Within-Pass D2D + Dispatch Gaps** | — | **35.49** (`1,117.0` span) | — | — | **23.18** (`216.3` span) | *(P7 `graph 1`: **8.42**, `201.2` span)* | **1.53x** (**4.21x** `graph 1`) |

### 5.4 Step-by-Step Pipeline Analysis & Bottleneck Inversions

1. **Double Amdahl's Law Bottleneck Inversion:**
   - **CPU Baseline (`268.04 ms`):** The 4 naive triple-loop CPU GEMMs account for ~93% (~247 ms) of runtime; the 5 custom ops take ~18 ms combined.
   - **Inversion #1 — GPU Preset 1 (`1.1182 ms` live, `239.7x` vs CPU):** cuBLAS collapses the 4 GEMMs `~1,900x` (`~247 ms → 127.7 us` warm-L2 `nsys`), flipping the profile so our 6 naive custom kernels consume **88.2%** (`951.1 us`) of warm-L2 GPU kernel time — **Attention v1 alone is 77.5%** (`836.0 us`), and LN1+LN2 are **9.8%** (`106.1 us`).
   - **Preset 2 (`+LN v2` → `1.0136 ms`, `1.103x`):** Cuts both LayerNorms **25.0x** in warm L2 (`106.1 → 4.25 us`; `11.3x` cold-DRAM `ncu`, occupancy `8.3% → 44.2%`), saving `104.6 us` live; Amdahl's Law caps total speedup at `1.10x` while Attention v1 still dominates.
   - **Preset 3 (`+Attn v2` → `1.2277 ms`, `0.826x` regression):** Shared-memory KV tiling alone makes the pipeline **21.1% slower** (`+214.1 us`) because 1 MB K/V already fit in L2 while occupancy stays at `5.8%` and barriers + tail effects add overhead. Profiling caught and rejected this intermediate regression.
   - **Inversion #2 — Preset 4 (`+Attn v3` → `0.2370 ms`, `4.28x` vs P2, `4.72x` vs P1, `1,131x` vs CPU):** The defining breakthrough. Attention plunges **14.6x** warm-L2 (`836.0 → 57.4 us`; `18.3x` cold `ncu`, occupancy `5.6% → 70.0%`, SM compute `4.4% → 74.5%`). Custom kernels drop from ~88% down to **~35%** of warm-L2 compute, and the 4 untouched cuBLAS FP32 GEMMs become the new bottleneck at **65.0%** (`125.8 us`).
   - **Preset 5 (`+Residual v2` → `0.2367 ms`, `1.001x` flat):** In warm-L2 `nsys`, Residual v2's 3.3x lower SM overhead (`14.4% → 4.3%` `ncu`) *does* shave `0.4 us` off each `N = 262K` launch (`1.65/1.73 → 1.28/1.28 us`, **1.32x**), but saving `0.82 us` across two stages that represent only `1.3%` of total kernel time is invisible in wall-clock timing (and sub-wave at `0.89` waves/SM). Residual needs **fusion** rather than micro-tuning.
   - **Preset 6 (`+GELU v2` → `0.2358 ms`, `1.004x`):** Runs on the full `1,048,576`-float FFN hidden tensor (`3.56` waves/SM, DRAM `62.4% → 73.0%` `ncu`), cutting GELU **1.59x** warm-L2 (`5.73 → 3.60 us`). Amdahl's Law caps whole-block gain because GELU is only `1.9%` of warm-L2 kernel time.
   - **Preset 7 (`+qkv_direct` → `0.2198 ms`, `1.073x`, `-16.0 us`, `5.09x` vs P1):** `attention_forward_qkv` reads Q, K, V directly from interleaved `[ROWS, 3*C]` (`ld = 3*C = 768` floats = `3072 B`, 128-byte aligned), removing 3 `cudaMemcpy2D` calls. **Nsight Systems directly quantifies what `ncu` hid:** in Preset 6, the three 1 MB D2D copies execute for `4.89 us` (`642.5 GB/s`) **plus `9.24 us` of inter-copy dispatch idle gaps**, creating a **`14.13 us`** GPU gap between `QKV GEMM` and `Attention` (and `35.6 us/pass` on the CPU). Preset 7 collapses that gap **`14.13 → 1.89 us`** (`-12.24 us` directly on the GPU timeline!) with virtually zero Attention v3 penalty (`57.06 → 57.39 us`, `+0.33 us`; identical `70.0%` occ / `74.5%` SM in `ncu`), making `qkv_direct` the **3rd largest GPU pipeline gain** (still `-6.9 us` inside a CUDA Graph: `0.2104 → 0.2035 ms`).
   - **Phase 2 Closure (`graph 1` → `0.2035 ms`, `5.49x` vs P1, `1,317x` vs CPU; `e2e 1` → `0.3430 ms`, `4.04x` vs P1 `e2e 0`, `781x` vs CPU):** Nsight Systems shows `graph 1` collapsing all 7 non-memset inter-kernel gaps from `~1.6–2.9 us` down to **`0.16 us`**, cutting total within-pass gaps **`23.18 → 8.42 us`**, raising GPU active time **`86.0% → 96.0%`**, and reclaiming `16.3 us` live (`1.080x`). End-to-end, pinned async `e2e 1` removes `397.7 us/pass` of blocking `cudaMemcpy` host stalls and boosts DMA throughput to `36.3 / 37.8 GB/s`, cutting E2E latency **1.44x** (`0.4939 → 0.3430 ms`).

### 5.5 Impact Ranking of All Tested Techniques

1. **GPU port (Preset 1 vs. CPU):** **239.7x** (`268.04 → 1.118 ms`) — cuBLAS GEMMs + 48 SMs.
2. **Attention v3 (tiling + warp/query + online softmax, Preset 4):** **4.28x** vs P2 (`-776.6 us`, `14.6x` warm-L2 / `18.4x` cold `ncu` on Attention) — resolves the 78% bottleneck.
3. **LayerNorm v2 (warp/row + registers + shuffles, Preset 2):** **1.103x** (`-104.6 us`, `25.0x` warm-L2 / `11.3x` cold `ncu` per LN).
4. **Pinned host memory (`e2e 1` vs `e2e 0`):** **1.44x** end-to-end (`-150.9 us`) — eliminates `397.7 us/pass` blocking pageable staging stalls and reaches `36–38 GB/s` DMA.
5. **CUDA Graph capture (`Preset 7 + graph 1`):** **1.080x** device-only (`-16.3 us`) — collapses inter-kernel gaps to `0.16 us` (`96.0%` GPU active) and cuts host submission `4.45x`.
6. **Zero-copy QKV stride (`qkv_direct`, Preset 7):** **1.073x** (`-16.0 us`) — removes 3 `cudaMemcpy2D` calls (`14.13 → 1.89 us` QKV-to-Attn gap) with 100% coalescing preserved.
7. **GELU v2 (`float4` + ILP, Preset 6):** **1.004x** pipeline (`1.59x` warm-L2 `nsys`; Amdahl-capped at `1.9%` share).
8. **Residual v2 (`float4`, Preset 5):** **1.001x** pipeline (`1.32x` warm-L2 `nsys`, `-0.82 us`; Amdahl-capped at `1.3%` share and `0.89` waves/SM).
9. **Rejected / Negative Results (validated by profiling):**
   - **Softmax v3 (online normalizer):** **1.00x** (flat) — v2 already reads the row once from registers.
   - **Block-size sweeps (`b576` / `b768`):** Flat (`1.00×–1.01×`) on GELU/Residual (`b576`); on LN/Softmax/Attention (`b768`, `128 → 96`), spreading blocks across more SMs (`8→11`, `32→43`) relieves per-SM L1 contention for a modest `1.07×–1.26×` speedup while *lowering* per-SM occupancy (`8.3/8.2/5.6% → 6.1/6.1/4.3%`)—far short of Phase 3 algorithmic redesigns (`7.5×–18.4×`).
   - **Attention v2 (KV tiling alone, Preset 3):** **0.826x (21% slower)** — L2 already holds 1 MB K/V; tiling without warp-level parallelism adds barriers & tail cost.
   - **Multi-stream batch slicing (`streams N > 1`):** **1.06x–3.12x slower** — `nsys` proves cuBLAS switches to 52-kernel split-K (`1.79x` more GPU work) while host submission starves the GPU (`1.01x` concurrency, `43.3%` idle; `1.0%` copy-compute overlap in `e2e 4`).

### 5.6 Future Work

In the final Preset 7 warm-L2 pipeline (`nsys`), **65.0%** (`125.8 us`) of GPU kernel time is in the 4 provided FP32 cuBLAS GEMMs, **29.6%** (`57.4 us`) is in Attention v3 (**94.6% combined**), and only **5.4%** (`10.4 us`) is across the remaining 5 custom kernels combined (LN1, LN2, GELU, Res1, Res2), alongside `8.4 us` of remaining cuBLAS `cudaMemsetAsync` split-K overhead inside `graph 1`. Further gains therefore require:
1. **Kernel Fusion:** Fuse `Residual + LayerNorm` (removing 1 launch + 2 MB intermediate global/L2 traffic on `resid1`) and fuse `GELU` into an FFN1 `cublasLt` epilogue (`CUBLASLT_EPILOGUE_GELU`), eliminating 2–3 of the remaining 10 launches and ~5 MB of intermediate traffic.
2. **Scratch Buffer Reuse:** Eliminate unused `b.q`, `b.k`, `b.v` allocations under `qkv_direct` and alias non-overlapping activation buffers to reduce device memory footprint.
3. **Mixed Precision (FP16/BF16 + Tensor Cores):** Switching the 4 GEMMs (`cublasGemmEx`) and Attention v3 (FlashAttention-2 WMMA/register tiling, plus tuning `BQ`/`BKV` e.g. `BKV=16` for 100% theoretical occupancy) to Tensor Cores is the only lever for another multi-x speedup on RTX 5070.
4. **Multi-Layer Pinned + Graph Pipelining:** Across a real multi-layer GPT-2 stack (12–48 blocks), activations remain on-device between blocks, amortizing PCIe transfer costs and amplifying CUDA Graph benefits.
