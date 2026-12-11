### Setup
---
> GPU: NVIDIA GeForce RTX 5070
> CUDA Version: 13.5.1
> OS: Windows 11
> Compiler: Visual Studio 2026 Build tools (cl.exe)

### Operations summary
---
Sources: https://jalammar.github.io/illustrated-gpt2/#part-1-got-and-language-modeling & Gemini

#### GPT-2:
---
> GPT-2 includes trained model weights + trained token embedding lookup table + trained positional embedding lookup table

-> Token Embedding + Positional Embedding -> Decoders \[Layer Norm -> Masked Multi Head Self Attention (For each head with a $W_q$ and $W_k$, Dot product between the current token $*$ $W_q$ and each previous token key $*$ $W_k$ -> Scaling -> Mask \[future tokens get masked\] -> SoftMax -> Weighted sum) -> Add Residual -> Layer Norm -> Neural Network (Linear Expansion -> GELU \[mapping\] -> Linear Contraction) -> Add Residual\] -> Layer Norm -> Vocabulary Score Projection -> SoftMax -> Sample next token stochastically.

#### Masked Multi Head Self Attention
---
> Each head receives the same input and has a unique set of $W_q$ and $W_k$ vectors, tuned during training.

-> Dot product between the current token $*$ $W_q$ and each previous token key $*$ $W_k$ -> Scaling -> Mask \[future tokens get masked\] -> SoftMax -> Weighted sum

#### Residual Addition:
---
The Residual is the original Token Embedding + Position Embedding vector, which is added to the result of each decoder subcomponent so that they only need to learn/infer adjustments to the original interpretation, which also makes it easier for gradient backpropagation to work seemly across the entire pipeline.

#### GELU Activation Function:
---
$\text{GELU}(x)=x\cdot \Phi (x)=\frac{x}{2}\left(1+\>\mathrm{erf}\>\left(\frac{x}{\sqrt{2}}\right)\right)$
- Φ(x) is the cumulative distribution function (CDF) of the standard normal distribution and $\mathrm{erf}$ is the Gauss error function.
##### $\tanh$ approximation (used in GPT-2):
$\text{GELU}(x)\approx 0.5x\left(1+\tanh \left(\sqrt{\frac{2}{\pi }}\left(x+0.044715x^{3}\right)\right)\right)$

#### SoftMax:
---
$\sigma (\mathbf{z})_{i}=\frac{e^{z_{i}}}{\sum _{j=1}^{K}e^{z_{j}}}$

Key Terms
- **$z_{i}$**: The raw input score (or logit) for class $i$.
- **$K$**: The total number of classes or elements in the vector.
- **$e^{z_{i}}$**: Euler's number ($e \approx 2.718$) raised to the power of $z_{i}$ to make values positive and amplify differences.
- **$\sum_{j=1}^{K} e^{z_j}$**: The sum of exponentials across all $K$ elements, acting as a normalization factor.

#### Layer Normalization:
---
$y=\frac{x-\mu }{\sqrt{\sigma ^{2}+\epsilon }}\odot \gamma +\beta$

Key Terms
- **x**: The input activation vector for a single token across its feature (embedding) dimensions.
- **μ**: The mean of all feature values in that token's vector: $\mu = \frac{1}{H}\sum_{i=1}^{H} x_i$, where H is the hidden/embedding size.
- **σ²**: The variance of those feature values for that token: $\sigma^2 = \frac{1}{H}\sum_{i=1}^{H} (x_i - \mu)^2$.
- **ε**: A small constant (often 10⁻⁵) added inside the square root to prevent division by zero and keep calculations numerically stable.
- **γ** (gamma): A learnable scale vector (same size as x).
- **β** (beta): A learnable shift (bias) vector (same size as x).
- **$\odot$**: Element-wise multiplication.

### Optimizing the grid - Phase 2
---
- **Streaming Multiprocessors (SMs):** 48 (Blackwell GB205 architecture)
- **CUDA Cores:** 6144 (128 per SM)
- **Warp size:** 32 threads per warp.
- **Max concurrent warps per SM:** 48 warps ($48*32=1536$ threads per SM).
- **Shared memory per SM:** Up to 128 KB (combined L1/texture cache and shared memory).

#### Default parameters:
---
![[Pasted image 20261210122257.png]]

###  Phase 2: asynchronous operations and CUDA streams
---
Current Status: Implementation, Nsight Compute per-slice profiling, and CUDA-event / host-clock benchmarking (`V1`/`V2`/`V3` vs 4-stream tests, and `block_forward` `gpu` / `streams N` / `e2e N` / `graph N` on Preset 1 and Preset 7) all complete. *(Optional: an Nsight Systems `nsys` timeline is not included because `nsys` is not installed in this environment.)*
Version: "streams"

What was implemented:
- Stream-aware launchers for the 5 kernels (extra `cudaStream_t` overload; original signatures unchanged).
- `block_forward streams N`: the batch is split into N slices of sequences; each slice runs the whole block on its own non-blocking stream (`cudaStreamNonBlocking`), with its own cuBLAS handle (`cublasSetStream`); fork/join with events (`cudaEventRecord` / `cudaStreamWaitEvent`). Valid because every op is row-wise or per-sequence, so slices are independent.
- `block_forward e2e N`: end-to-end time including the activation transfers (1 MB H2D input `x` + 1 MB D2H output, measured with `std::chrono::steady_clock`); `N = 0` is the synchronous baseline (pageable memory, `cudaMemcpy`), `N >= 1` uses pinned memory (`cudaMallocHost`) + `cudaMemcpyAsync` with breadth-first submission, so the H2D/D2H copies of one slice can overlap the compute of the others (Lecture 10, slides 21-26).
- `block_forward graph N`: the multi-stream fork/join DAG captured once in a CUDA Graph and replayed with `cudaGraphLaunch` (Lecture 10, slide 30).
- `V1Streams` (and `V2Streams` / `V3Streams`) tests: each kernel split into 4 slices on 4 non-blocking streams.

Motivation based on profiling:
The v1 kernels leave most of the GPU idle (e.g. LayerNorm 8 blocks / SoftMax 32 blocks / Attention 32 blocks for 48 SMs, achieved occupancy 5-8%). The hypothesis was that running independent slices of the batch on different streams would let kernels execute concurrently and fill the idle SMs, that pinned memory + async copies would hide the host<->device transfers, and that CUDA Graphs would cut launch overhead.

#### 1. Per-kernel Nsight Compute profiling (isolated slice cost, RTX 5070, version 1)

**Methodological note on `.ncu-repz` reports:**
- Nsight Compute (`ncu`) serializes every kernel launch and replays it in isolation to collect hardware counters, so the `*_v1_streams.ncu-repz` (and `residual_forward_streams.ncu-repz`) reports measure the cost of **one 1/4 slice alone** and cannot capture multi-stream concurrency, host launch overhead, or H2D/D2H overlap.
- Likewise, the pipeline reports `block_forward_baseline.ncu-repz` and `block_forward_preset_2..7.ncu-repz` were all captured in single-stream `gpu` mode (`Stream 7`, 110 launches = 10 kernels x 11 passes) for the Phase 3 preset progression; measuring actual stream concurrency, `e2e` transfers, and CUDA Graphs requires the CUDA-event / host-clock timings in Sections 2 and 3 below.

Test sizes: GELU & Residual `N = 1,048,576` (101 full / 404 slice launches); LayerNorm `1024 x 256` (101 / 404); SoftMax `4096 x 128` (51 / 204); Attention `B=8, T=128, NH=4, HS=64` (21 / 84). Medians are shown alongside means because three reports contain outlier launches.

| Kernel | Full kernel: grid x block | Full [us] mean (median) | 1 slice (1/4): grid x block | 1 slice [us] mean (median) | 4 slices in series (median) [us] |
|---|---|---|---|---|---|
| GELU | 4096 x 256 | 12.04 (11.26) | 1024 x 256 | 4.63 (4.58) | 18.3 |
| Residual | 4096 x 256 | 20.17* (15.46) | 1024 x 256 | 5.64 (5.63) | 22.5 |
| LayerNorm | 8 x 128 | 70.03 (69.95) | 2 x 128 | 72.58 (72.62) | 290.5 |
| SoftMax | 32 x 128 | 45.62 (45.66) | 8 x 128 | 46.82* (44.56) | 178.2 |
| Attention | 32 x 128 | 1657.6* (1358.9) | 8 x 128 | 1388.7* (1320.1) | 5280.4 |

*\*Outlier-skewed means: `residual_forward_baseline` has 1 launch at 471.81 us (mean without it: 15.65 us); `softmax_forward_v1_streams` has an outlier (`sd = 30.67 us`); `attention_forward_baseline` has 3 outlier launches at 3.29-3.65 ms (`sd = 766.4 us`) and `attention_forward_v1_streams` has `sd = 354.5 us`. Medians are the reliable comparison.*

| Kernel | DRAM Throughput full -> slice [%] | Achieved Occupancy full -> slice [%] | Waves Per SM full -> slice |
|---|---|---|---|
| GELU | 60.7 -> 38.0 | 74.0 -> 73.4 | 14.22 -> 3.56 |
| Residual | 83.6 -> 59.6 | 80.8 -> 77.2 | 14.22 -> 3.56 |
| LayerNorm | 3.3 -> 1.1 | 8.3 -> 8.3 | 0.01 -> 0.00 |
| SoftMax | 9.8 -> 2.8 | 8.2 -> 8.3 | 0.06 -> 0.01 |
| Attention | 0.7 -> 0.4 | 5.6 -> 5.6 | 0.06 -> 0.01 |

Observations from Nsight Compute:
- **Latency-bound kernels (LayerNorm, SoftMax, Attention v1): one slice takes essentially as long as the whole kernel** (medians: 72.6 vs 70.0 us, 44.6 vs 45.7 us, 1320.1 vs 1358.9 us). In v1 one thread processes one row (or one query) sequentially, so kernel time is set by the work of a single thread, not by the number of rows. Splitting the rows into slices shrinks the grid (8 -> 2 blocks in LayerNorm) without reducing per-thread work. Even with perfect concurrency, 4 slices on 4 streams expose the exact same total blocks as the single unsplit launch.
- **Attention v1 slice is only ~2.9% faster in isolation** when comparing medians (`1320.1 vs 1358.9 us`; the raw mean difference of ~16% was an artifact of the 3 baseline outlier launches).
- **Memory-bound kernels (GELU, Residual): slices use DRAM less efficiently** (GELU DRAM 60.7% -> 38.0%, Residual 83.6% -> 59.6%) because smaller grids spend a larger fraction of their lifetime ramping up and draining. Since the unsplit kernel was already near bandwidth-bound, concurrent slices cannot exceed peak bandwidth either and only add 4x the launch overhead.

#### 2. Per-kernel CUDA-event timings (`*_forward_test.exe`, real concurrency, warm L2)

Measured directly on the RTX 5070 without profiler serialization (median of 3 runs; 100 reps for GELU/Residual/LayerNorm, 50 for SoftMax, 20 for Attention; all tests pass CPU reference validation):

| Kernel | v1 (1 stream) [us] | v1 (4 streams) [us] | v1 Ratio (4s / 1s) | Best Phase 3 (1 stream) [us] | Best Phase 3 (4 streams) [us] | Best Ratio (4s / 1s) |
|---|---|---|---|---|---|---|
| GELU | 11.0 | 20.5 | 1.86x slower | v2: 8.5 | v2: 20.4 | 2.40x slower |
| Residual | 12.0 | 21.6 | 1.80x slower | v2: 8.9 | v2: 19.9 | 2.24x slower |
| LayerNorm | 55.7 | 55.9 | 1.00x (flat) | v2: 7.5 | v2: 21.5 | 2.87x slower |
| SoftMax | 37.5 | 39.8 | 1.06x slower | v2 / v3: 7.4 / 8.2 | v2 / v3: 19.9 / 21.7 | 2.69x / 2.65x slower |
| Attention | 846.2 | 846.1 | 1.00x (flat) | v3: 60.9 | v3: 46.3 | **0.76x (1.32x faster)** |

*(Also measured: Attention v2 `1057.4 us` -> `857.2 us` with 4 streams, 1.23x faster.)*

Observations from per-kernel CUDA-event timings:
- **The 4 streams genuinely run concurrently, yet v1 gains nothing:** LayerNorm v1 (`55.7 -> 55.9 us`), SoftMax v1 (`37.5 -> 39.8 us`), and Attention v1 (`846.2 -> 846.1 us`) all complete in ~1x the single-stream time rather than ~4x (proving concurrent GPU execution), but match the unsplit kernel at best because total parallelism is unchanged.
- **Short kernels hit a ~20 us launch-overhead floor under 4 streams:** GELU v1/v2, Residual v1/v2, LayerNorm v2, and SoftMax v2/v3 all take `~20-22 us` when split into 4 streams (`1.8x-2.9x` slower than 1 stream). Dispatching 4 kernels per repetition across 4 streams on Windows WDDM adds ~4-5 us per launch, completely swamping kernels that take only 7-12 us.
- **Exception — tail-effect hiding in standalone Attention v2/v3:** In the 20-rep pipelined test loop, Attention v3 drops from `60.9 -> 46.3 us` (1.32x faster) with 4 streams (and v2 from `1057.4 -> 857.2 us`). Attention v3 launches 512 blocks on 48 SMs (240 resident block slots/wave -> 2 full waves + a 32-block tail that leaves 16 SMs idle). Pipelining 128-block slices across 4 streams overlaps the tail of one launch with the head of the next. However, this isolated gain disappears inside the full `block_forward` pipeline where each slice must also launch 9 other short kernels/GEMMs.

#### 3. Full pipeline CUDA-event & host-clock timings (`block_forward.exe`)

Measured on RTX 5070 (`B=8, T=128, C=256, NH=4, HS=64`, `GPU_REPS = 10`, median of 3 runs; all runs pass end-to-end CPU reference check with `max abs diff <= 1.00e-05`, `tol = 0.02`). Comparing **Preset 1** (all v1 + 3 `cudaMemcpy2D` QKV splits) and **Preset 7** (all best Phase 3 kernels + `qkv_direct`):

| Mode | Preset 1 (all v1) [ms] | Preset 1 vs baseline | Preset 7 (best + `qkv_direct`) [ms] | Preset 7 vs baseline |
|---|---|---|---|---|
| `gpu` (default stream, compute only) | 1.1180 | 1.00x (baseline) | 0.2209 | 1.00x (baseline) |
| `streams 1` | 1.1450 | 1.02x slower | 0.2208 | 1.00x (flat) |
| `streams 2` | 1.2305 | 1.10x slower | 0.2334 | 1.06x slower |
| `streams 4` | 1.3602 | 1.22x slower | 0.3614 | 1.64x slower |
| `streams 8` | 1.4362 | 1.28x slower | 0.6857 | 3.10x slower |
| `e2e 0` (sync, pageable H2D+D2H) | 1.3581 | 1.00x (e2e baseline) | 0.4769 | 1.00x (e2e baseline) |
| `e2e 1` (pinned, 1 stream) | **1.2418** | **0.91x (1.09x faster)** | **0.3395** | **0.71x (1.40x faster)** |
| `e2e 2` (pinned, 2 streams) | 1.2620 | 0.93x (1.08x faster) | 0.3689 | 0.77x (1.29x faster) |
| `e2e 4` (pinned, 4 streams) | 2.0991 | 1.55x slower | 0.5178 | 1.09x slower |
| `e2e 8` (pinned, 8 streams) | 1.8346 | 1.35x slower | 0.8500 | 1.78x slower |
| `graph 1` (CUDA Graph, 1 stream) | 1.1276 | 1.01x (flat vs `gpu`) | **0.2033** | **0.92x (1.09x faster vs `gpu`)** |
| `graph 2` (CUDA Graph, 2 streams) | 2.6942 | 2.41x slower | 0.2215 | 1.00x (flat vs `gpu`) |
| `graph 4` (CUDA Graph, 4 streams) | 2.9613 | 2.65x slower | 0.2491 | 1.13x slower |
| `graph 8` (CUDA Graph, 8 streams) | 3.0280 | 2.71x slower | 0.2572 | 1.16x slower |

Observations from `block_forward` timings:
- **`streams N` vs `gpu` (compute-only) confirms no gain for `N > 1`:** `streams 1` matches `gpu`, and every `N > 1` degrades monotonically — up to **1.28x slower** on Preset 1 (`1.118 -> 1.436 ms`) and **3.10x slower** on Preset 7 (`0.221 -> 0.686 ms`) at `N = 8`. Splitting into `N` streams multiplies the 10 pipeline ops into `10*N` launches (80 launches/pass at `N = 8`), shrinks cuBLAS GEMM batch dimensions (`rows = 1024 -> 128`), and adds fork/join event overhead; on the fast Preset 7 pipeline (~0.22 ms), this dispatch overhead dominates.
- **`e2e N` vs `e2e 0` shows a clear win from pinned memory (`e2e 1`), but not from slicing (`N >= 2`):**
  - Switching from pageable `cudaMemcpy` (`e2e 0`) to pinned `cudaMallocHost` + `cudaMemcpyAsync` on 1 stream (`e2e 1`) saves **~116 us on Preset 1** (`1.358 -> 1.242 ms`, **1.09x faster**) and **~137 us on Preset 7** (`0.477 -> 0.340 ms`, **1.40x faster**), eliminating the driver's pageable staging-buffer copy.
  - Because activations are only 1 MB each way (~60 us pinned H2D + ~60 us pinned D2H), slicing across `N >= 2` streams adds more kernel/GEMM launch overhead than the small transfer overlap can recover, so `e2e 1` is the fastest end-to-end configuration.
- **`graph 1` delivers the fastest device-only pipeline on Preset 7 (`0.2033 ms`, 1.09x faster than `gpu`):**
  - Capturing the 10-kernel forward pass into a CUDA Graph eliminates `~17.6 us` of per-pass CPU/WDDM launch overhead (`~1.8 us/kernel`) on Preset 7 (`0.2209 -> 0.2033 ms`). On Preset 1 (`1.118 -> 1.128 ms`), that ~18 us saving is negligible (<2%) compared to 1.12 ms of v1 compute — confirming that CUDA Graphs pay off once kernels are optimized (Phase 3).
  - Comparing `graph N` against `streams N` on Preset 7 directly isolates launch overhead: at `N = 8` (80 kernels/pass), `graph 8` (`0.2572 ms`) is **2.67x faster** than `streams 8` (`0.6857 ms`). Still, `graph 1` (`0.2033 ms`) remains fastest because unsplit kernels and GEMMs execute more efficiently than 8x smaller slices. *(On Preset 1, `graph 2/4/8` also regress to `2.69-3.03 ms` because capturing the 3 `cudaMemcpy2DAsync` QKV-split nodes per slice inside a multi-stream fork/join graph introduces inter-stream stalls compared to `graph 1`.)*

Summary and conclusion:
Both Nsight Compute and live CUDA-event timings confirm that for this linear transformer block at `B=8, T=128, C=256`, **batch slicing over CUDA streams (`N > 1`) does not speed up compute**: v1 kernels are limited by per-thread sequential work (LayerNorm, SoftMax, Attention) or DRAM bandwidth (GELU, Residual), while optimized Phase 3 kernels are short enough (~6-74 us) that multiplying kernel launches and shrinking GEMM sizes makes `streams N` up to **3.1x slower**. The real fix for the idle SMs is inside the kernels themselves (Phase 3: `1.118 ms -> 0.221 ms`, **5.06x faster** from Preset 1 to Preset 7). At the asynchronous/pipeline level, the two techniques that genuinely pay off here are:
1. **Pinned host memory + async transfers (`e2e 1`)**: **1.40x faster end-to-end** on Preset 7 (`0.477 -> 0.340 ms`, saving ~137 us of transfer overhead).
2. **CUDA Graphs (`graph 1`)**: **1.09x faster device-only** on Preset 7 (`0.221 -> 0.203 ms`, saving ~18 us of launch overhead across 10 kernels; and **2.67x faster** than `streams 8` when launch count is high).

###  Phase 3: Kernel Optimization
---
#### Optimizing Kernel Implementations
---
##### LayerNorm & SoftMax Optimization: One WARP per row, row kept in registers
Version: v2

Instead of a single thread processing an entire line on its own, a warp (32 threads) processes each line. Each block has 256 threads—that is, 8 warps—and processes 8 lines. The grid expands from 8 to 128 blocks in LayerNorm and from 32 to 512 in Softmax, so all SMs now have work to do (in v1, only 8 and 32 of the 48 SMs were active).

Each thread in the warp processes the columns `lane`, `lane + 32`, `lane + 64`, and so on. On each read, the 32 threads read 32 floats in a row from the same row, so the reads and writes are now coalesced. Each thread stores its values in registers: 8 in LayerNorm (256 / 32) and 4 in Softmax (128 / 32). Thus, each row is read from global memory only once, instead of three times.

The mean and variance (in Softmax, the maximum and the sum of the exponentials) are calculated with a reduction per warp using `__shfl_xor_sync`: the threads exchange values directly between registers, without shared memory and without `__syncthreads()`.

What do we expect:
We expect Waves per SM and utilization to rise and L1 throughput to fall.

Profiling setup: Nsight Compute (basic section set), RTX 5070, test sizes B=8, T=128 (LayerNorm: 1024 rows x C=256; SoftMax: B*NH*T = 4096 rows x C=128). Values are means over all profiled launches (101 for LayerNorm, 51 for SoftMax); launch-to-launch variation is small.

Motivation based on profiling:
The v1 kernels use one thread per row, which caused three problems:
1. **Grid far too small.** LayerNorm launched 8 blocks and SoftMax 32 blocks of 128 threads for 48 SMs (Waves Per SM 0.01 and 0.06). Achieved occupancy was ~8% (4 active warps per SM, i.e. a single block) despite 100% theoretical occupancy, and in LayerNorm the SMs were active only ~16% of the kernel time (most SMs had no block at all).
2. **Uncoalesced accesses.** The 32 threads of a warp read 32 different rows, C floats apart, so every warp-wide load touched 32 cache lines. On the few active SMs the L1 was the bottleneck: L1/TEX throughput 84% (LayerNorm) and 83% (SoftMax) while compute throughput was only 1.3% and 3.8%.
3. **Each row read three times** from memory (mean, variance, normalize / max, exp+sum, normalize).

Optimization (v2):
- One warp (32 lanes) per row; 256-thread blocks = 8 rows per block -> LayerNorm 128 blocks, SoftMax 512 blocks.
- Lane l handles columns l, l+32, l+64, ...: every warp-wide access reads/writes 32 consecutive floats (128 B) -> coalesced.
- Each lane keeps its C/32 values in registers (8 for LayerNorm, 4 for SoftMax), so the row is read from global memory once and written once (thread coarsening).
- Mean/variance (LayerNorm) and max/sum of exponentials (SoftMax) are computed with warp-shuffle reductions (`__shfl_xor_sync`): no shared memory and no `__syncthreads()`. The generated device code has no local-memory accesses (no register spilling).
- References: assignment Section 3.3 (warp-shuffle reductions); Lecture 10-12 (Warp-Level Primitives, Thread Coarsening); NVIDIA blog "Using CUDA Warp-Level Primitives"; Optimization Example kernel #5 (no barriers needed inside a warp).
- Note: SoftMax v2 is not yet the online (single-pass) softmax suggested in the assignment: max and sum are still two separate reductions. However, the goal stated there (avoid a second read of the input row) is already met, because the row is kept in registers.

Results based on profiling:

| Metric                       | LayerNorm v1 | LayerNorm v2 | SoftMax v1 | SoftMax v2 |
| ---------------------------- | ------------ | ------------ | ---------- | ---------- |
| Duration [us]                | 70.03        | **6.16**     | 45.62      | **6.12**   |
| Speedup vs v1                | 1.0x         | **11.4x**    | 1.0x       | **7.5x**   |
| Grid x Block                 | 8 x 128      | 128 x 256    | 32 x 128   | 512 x 256  |
| Waves Per SM                 | 0.01         | 0.44         | 0.06       | 1.78       |
| Achieved Occupancy [%]       | 8.3          | 44.2         | 8.2        | 76.0       |
| Achieved Active Warps per SM | 4.0          | 21.2         | 4.0        | 36.5       |
| L1/TEX Cache Throughput [%]  | 84.4         | 17.9         | 82.9       | 41.7       |
| DRAM Throughput [%]          | 3.3          | 27.6         | 9.8        | 53.8       |
| Compute (SM) Throughput [%]  | 1.3          | 13.1         | 3.8        | 31.1       |
| Registers per thread         | 40           | 26           | 40         | 28         |

Both v2 kernels pass the correctness test against the CPU reference.

Observations:
- All three problems were removed: the grid now spreads over all SMs, the L1 is no longer saturated (accesses are coalesced), and DRAM became the most used resource.
- Effective ("logical") bandwidth: LayerNorm moves 2.1 MB in 6.16 us = ~340 GB/s; SoftMax moves 4.2 MB in 6.12 us = ~685 GB/s, which is above the 672 GB/s DRAM peak of the RTX 5070. This is possible because the output writes are absorbed by the 48 MB L2 cache and only reach DRAM after the kernel ends, so during the kernel DRAM serves mainly the reads (53.8% of 672 GB/s x 6.12 us = ~2.2 MB, i.e. the input). DRAM Throughput [%] is therefore the more reliable metric here.
- LayerNorm does not fill the GPU: 1024 rows = 1024 warps, while the GPU can hold 2304 resident warps (48 SMs x 48), hence 0.44 waves and at most ~44% occupancy. Its 128 blocks also divide unevenly over 48 SMs (2 or 3 blocks per SM), so the kernel time is set by the SMs with 3 blocks. This explains why LayerNorm uses DRAM less efficiently (27.6%) than SoftMax (53.8%).
- The kernels are now very short (~6 us, ~14k cycles), so fixed costs (warps ramping up, the tail of the last warps) have a large relative weight. Lower bound for reading the input at the DRAM peak: ~1.6 us (LayerNorm) and ~3.1 us (SoftMax).

Summary and conclusion:
Mapping one warp to each row turned both kernels from latency-bound, badly parallelised kernels into memory-bound kernels that use a large fraction of the memory system: 11.4x faster for LayerNorm and 7.5x for SoftMax. The remaining gap is mostly due to (i) LayerNorm exposing only 1024 warps (0.44 waves) and (ii) the fixed per-kernel cost becoming significant at ~6 us.

Next Steps: (1) block-size sweep for v2 (64/128/256/512 threads) to balance the work across the 48 SMs; (2) SoftMax v3 with online softmax (one combined max+sum reduction; small gain expected, since v2 already reads the row once);
Future Work: (1) LayerNorm v3 with float4 loads; (2) at pipeline level (Phase 2), since these kernels now take ~6 us, launch overhead matters: kernel fusion (residual + LayerNorm) and CUDA Graphs.

##### SoftMax Optimization: Online Normalizer
Version: v3
References: assignment Section 3.3 (SoftMax Forward: online, single-pass softmax); Milakov & Gimelshein, "Online normalizer calculation for softmax", arXiv:1805.02867 (2018), Algorithm 3 and Section 3.1 (parallel online normalizer); Lecture 10-12 (Warp-Level Primitives).

Motivation:
SoftMax v2 already reads each row only once (row kept in registers), but it still performs two dependent warp reductions: first the row max (5 shuffle steps), and only then the exponentials and their sum (5 more steps). The online normalizer computes the max m and the normalizer d = sum(exp(x - m)) together: two partial results (m1, d1) and (m2, d2) are merged with m = max(m1, m2), d = d1 * exp(m1 - m) + d2 * exp(m2 - m).

Implementation:
1. Each lane reads its C/32 values (4 for C = 128) into registers and computes its own (m, d).
2. ONE warp reduction merges the 32 (m, d) pairs with the rule above (`__shfl_xor_sync` of m and d per step; only the pair with the smaller max is rescaled, so one `expf` per step).
3. Each lane rescales its exponentials from its own max to the row max once: y = e * exp(m_lane - m) / d. The row is written once.
Same launch configuration as v2 (one warp per row, 256-thread blocks, 512 blocks).

What we expected:
A small gain at best, possibly none. In the paper the speed-up (up to 1.3x) comes from reducing memory accesses from 4 to 3 per element; v2 already needs only 2 (one read, one write) because the row stays in registers. v3 only shortens the reduction (one 5-step dependency chain instead of two), at the cost of more exponentials (with C = 128: 10 `expf` per lane instead of 4).

Results based on profiling (Nsight Compute, RTX 5070, 51 launches each):

| Metric | SoftMax v1 | SoftMax v2 | SoftMax v3 |
|---|---|---|---|
| Duration, mean [us] | 45.62 | 6.12 | 6.10 |
| Duration, median [us] | 45.66 | 6.08 | 6.05 |
| Duration, std. dev. [us] | - | 0.19 | 0.27 |
| Speedup vs v1 | 1.0x | 7.5x | 7.5x |
| Achieved Occupancy [%] | 8.2 | 76.0 | 73.5 |
| DRAM Throughput [%] | 9.8 | 53.8 | 55.8 |
| Compute (SM) Throughput [%] | 3.8 | 31.1 | 38.7 |
| L1/TEX Cache Throughput [%] | 82.9 | 41.7 | 48.4 |
| Registers per thread | 40 | 28 | 29 |

Both v2 and v3 pass the correctness test.

Observations:
- The duration difference between v2 and v3 (6.12 vs 6.10 us, -0.4%) is well below the launch-to-launch standard deviation (0.19-0.27 us): there is no measurable gain.
- Compute (SM) throughput rose from 31.1% to 38.7%: v3 does more arithmetic (the extra exponentials of the merge), but the kernel is memory-bound (DRAM 54-56%), so the extra work is hidden behind the memory accesses and does not change the time.

Summary and conclusion:
As predicted, the online normalizer brings no speed-up here. Its benefit, avoiding a second pass over the input, had already been obtained in v2 by keeping the row in registers, and merging the two reductions into one only trades a shorter dependency chain for extra exponentials in a memory-bound kernel. The online normalizer would matter for rows too long to fit in registers (e.g. a softmax over a large vocabulary), where it removes one full read of the input.

##### Attention Forward Optimization: Shared-Memory KV Tiling (v2) and Warp-per-Query + Online Softmax (v3)
Versions: v2, v3
References: assignment Section 3.3 (Attention Forward: shared-memory tiling, FlashAttention-style online softmax); Lecture 10-12 (Shared Memory Programming, Bank Conflicts / Broadcasts, Warp-Level Primitives, Thread Block Sizing & Occupancy); Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" (2022).

Profiling setup: Nsight Compute (basic section set), RTX 5070, test sizes B=8, T=128, NH=4, HS=64 (C=256; 4096 query vectors total). Values are means over all 21 profiled launches per version (plus medians and std. dev. for duration, since v1 had 3 outlier launches at 3.29-3.65 ms).

Motivation based on profiling (v1):
The baseline v1 kernel maps one thread per `(b, h, t)` query (grid `32 x 128` = 4096 threads), which caused five problems:
1. **Grid far too small.** 32 blocks for 48 SMs (`Waves Per SM = 0.06`, achieved occupancy `5.6%`, `2.69` active warps/SM): 16 SMs sat completely idle.
2. **Redundant, uncoalesced global memory accesses.** Every query thread looped `t2 = 0..t` reading `Q[t]`, `K[t2]`, and `V[t2]` directly from global memory with stride `C = 256` floats (1024 B) between adjacent threads in a warp, and read-modify-wrote `out[t]` `t+1` times in global memory.
3. **Local-memory spilling.** `float scores[MAX_T]` (256 floats = 1 KB per thread) spilled to local memory, adding heavy L1/L2 traffic (`L1/TEX 54.0%`, `L2 26.4%`, while `Compute (SM)` was only `4.2%`).
4. **Warp divergence.** Adjacent threads in a warp owned consecutive `t` values, giving different trip counts on the causal loop `t2 <= t`.
5. **Fixed `MAX_T` limit.** Sequence length `T` could not exceed compile-time `MAX_T = 256`.

Optimization step 1 — v2 (shared-memory KV tiling only):
- Isolates the required shared-memory KV tiling optimization while keeping v1's 1-thread-per-query structure and 3-pass softmax (`scores[MAX_T]`).
- 3D grid `(ceil(T / 64), NH, B)` = `64` blocks of `64` threads (2 warps/block); each block processes 64 queries of a single `(b, h)` head.
- In Pass 1 (`Q * K^T`) and Pass 3 (`P * V`), threads cooperatively load `32 x HS` tiles of `K` and `V` from global memory (coalesced) into a reused dynamic shared-memory buffer (`s_tile`, `8.19 KB/block`), synchronize with `__syncthreads()`, and reuse each tile across all 64 queries in the block (up to the block's causal bound `q_tile_end`). All threads in a warp read the same `s_tile[j * HS + s]` address simultaneously (shared-memory broadcast, 0 bank conflicts).

Optimization step 2 — v3 (shared-memory KV tiling + warp-per-query + per-tile online softmax):
- Maps **1 warp (32 lanes) per query**, with `8` warps (`256` threads) per block -> 3D grid `(16, 4, 8)` = `512` blocks (`131,072` threads, `2.13` waves/SM).
- Each warp loads `Q[t]` once (coalesced across 32 lanes) into registers (`q_reg[2]` for `HS = 64`) and accumulates `O[t]` in registers (`o_reg[2]`) until a single coalesced write at the end.
- All 8 warps cooperatively load `32 x HS` tiles of `K` and `V` into dynamic shared memory (`s_K`, `s_V`, `16.38 KB/block`) with coalesced global reads and bank-conflict-free shared-memory accesses.
- Dot products `Q[t] . K[t2]` use `warp_reduce_sum` (`__shfl_xor_sync`); every lane of a warp shares the same `t`, eliminating causal warp divergence.
- **Per-tile online softmax (FlashAttention-style):** `BKV = 32` matches warp size, so lane `j` holds `score[j]` in a register, all 32 lanes compute `expf(my_score - m_new)` in parallel once per tile, rescale `o_reg` once per tile, and broadcast weights via `__shfl_sync` while accumulating `s_V`. Eliminates `scores[MAX_T]` (no local-memory spilling, no `MAX_T` limit).

What we expected:
- **v2:** Lower L2/DRAM K and V traffic, but limited or no wall-clock speedup on this problem size because `Q`/`out` remain uncoalesced, `out` is still read-modify-written `t+1` times, `scores[MAX_T]` still spills to local memory, and 64 blocks of 64 threads still under-utilize the 48 SMs.
- **v3:** A large (~15-20x) speedup, with occupancy jumping from ~6% to ~70%, L2 traffic dropping sharply, and Compute (SM) throughput rising from ~4% to >70%.

Results based on profiling (Nsight Compute, RTX 5070, 21 launches each):

| Metric                          | Attention v1 | Attention v2 | Attention v3 |
| ------------------------------- | ------------ | ------------ | ------------ |
| Duration, mean [us]             | 1657.6       | 1430.0       | **73.79**    |
| Duration, median [us]           | 1360.0       | 1420.0       | **73.73**    |
| Duration, std. dev. [us]        | 750.0        | 90.0         | **1.81**     |
| Speedup vs v1 (median / mean)   | 1.0x / 1.0x  | 0.96x / 1.16x | **18.4x / 22.5x** |
| Grid x Block                    | 32 x 128     | 64 x 64      | 512 x 256    |
| Waves Per SM                    | 0.06         | 0.12         | **2.13**     |
| Theoretical Occupancy [%]       | 100.0        | 45.8         | 83.3         |
| Achieved Occupancy [%]          | 5.60         | 5.79         | **70.15**    |
| Achieved Active Warps per SM    | 2.69         | 2.78         | **33.67**    |
| Dynamic Shared Mem / Block [KB] | 0            | 8.19         | 16.38        |
| Compute (SM) Throughput [%]     | 4.22         | 4.26         | **74.50**    |
| Memory Throughput [%]           | 33.38        | 33.47        | **74.50**    |
| L1/TEX Cache Throughput [%]     | 53.97        | 56.86        | **92.35**    |
| L2 Cache Throughput [%]         | 26.37        | 23.88        | **9.76**     |
| DRAM Throughput [%]             | 0.70         | 0.91         | 7.09         |
| Registers per thread            | 40           | 40           | 40           |
| Elapsed Cycles (launch 0)       | 3,155,135    | 3,290,971    | **166,366**  |

Both v2 and v3 pass the correctness test against the CPU reference (`max abs diff = 1.78814e-07`, `tol = 0.001`).

Observations:
- **Why v2 alone did not speed up median duration (1360 -> 1420 us, +4.4%):** Shared-memory tiling did reduce L2 cache throughput (`26.4% -> 23.9%`) and average DRAM active cycles (`149.6k -> 114.5k`), proving K/V reuse works. However, for `B=8, T=128, NH=4, HS=64`, `K` and `V` are only 1 MB each and already fit in the 48 MB L2 cache. Meanwhile, v2 kept 1 thread per query, so occupancy stayed flat (`5.60% -> 5.79%`, 2.78 warps/SM), `Compute (SM)` stayed at `4.26%`, `Q`/`out` accesses remained uncoalesced (with `t+1` global read-modify-writes to `out`), `scores[256]` kept spilling to local memory, and the 64-block grid created an uneven 2-wave tail across 48 SMs on top of `__syncthreads()` overhead. (Note: v1's higher mean of `1657.6 us` is skewed by 3 outlier launches at 3.29-3.65 ms; median `1360 us` is the fair baseline and matches standalone CUDA-event timings: `0.91 ms` v1 vs `1.10 ms` v2 vs `0.061 ms` v3.)
- **Why v3 achieved an 18.4x median (22.5x mean) speedup (`1360 -> 73.73 us`):** Combining shared-memory KV tiling with warp-per-query and per-tile online softmax removed every remaining bottleneck at once:
  1. **Occupancy & parallelism:** Grid grew to 512 blocks (`2.13` waves/SM), raising achieved occupancy from `5.6%` to `70.2%` (`33.67` active warps/SM; theoretical occupancy is `83.3%` because `16.38 KB/block` limits each SM to `5` resident blocks out of `102.4 KB` configured shared memory).
  2. **Memory hierarchy shift:** L2 throughput dropped 2.7x (`26.4% -> 9.8%`) and DRAM throughput remained low (`7.1%`), while L1/TEX throughput rose to `92.4%`—on NVIDIA GPUs, L1/TEX includes shared-memory traffic, reflecting high-throughput, bank-conflict-free reuse of `s_K` and `s_V` across all 8 warps per block.
  3. **Compute utilization:** `Compute (SM) Throughput` jumped 17.7x (`4.22% -> 74.50%`), turning Attention from a severely latency-bound kernel into a balanced compute / shared-memory-throughput-bound kernel.
  4. **No register spilling and no `MAX_T` limit:** Keeping `Q` and `O` in registers (`40` regs/thread) and replacing `scores[MAX_T]` with per-tile online softmax eliminated local-memory traffic and allows arbitrary sequence length `T`.

Summary and conclusion:
Shared-memory KV tiling alone (v2) reduces L2/DRAM traffic as expected, but cannot overcome the severe occupancy (`5.8%`), uncoalesced `Q`/`out`, and local-memory spilling bottlenecks of a 1-thread-per-query design. Pairing shared-memory KV tiling with warp-per-query parallelism and FlashAttention-style per-tile online softmax (v3) resolves all of them together, delivering an **18.4x median (22.5x mean) speedup** (`1360 us -> 73.73 us`) and raising SM compute throughput from `4.2%` to `74.5%`.

Next Steps / Future Work for Attention:
- Test `ATTN_V3_BQ = 4` vs `8` vs `16` and `ATTN_V3_BKV = 16` vs `32` (with `BKV = 16`, shared memory drops to `8.19 KB/block`, raising `Block Limit Shared Mem` from 5 to 6 and theoretical occupancy from `83.3%` to `100%`, at the trade-off of half as many keys per tile).
- Since v3 is now shared-memory / compute bound (`L1/TEX 92.4%`, `SM 74.5%`), further gains would come from register blocking (computing a 2D tile of `Q x K` per warp or using Tensor Cores / WMMA in FP16/BF16).

##### GELU & Residual Addition Optimization: Vectorized Memory Accesses (`float4`)
Version: v2
References: assignment Section 3.3 (GELU & Residual Forward: vectorized `float4` memory accesses); Lecture 10-12 (Global Memory Operation — natively supported 16-byte word size, slide 35; Maximize Memory Throughput & Hide Latency with larger word sizes, slides 51, 52 & 80; Thread Coarsening, slide 87).

Profiling setup: Nsight Compute (basic section set, L2 cache flushed between kernel replays), RTX 5070, test size `N = 1 << 20 = 1,048,576` floats (4.19 MB per tensor -> 8.39 MB moved for GELU, 12.58 MB for Residual). Values are means over all 101 profiled launches (plus medians and std. dev. for duration, since `residual_forward_baseline` had a single outlier launch #37 at `471.81 us`; excluding that launch, its mean is `15.65 us`, std. dev. `0.70 us`).

Motivation based on profiling (v1):
Unlike LayerNorm, SoftMax, and Attention, the v1 GELU and Residual kernels already had large, coalesced 1D grids (`4096 x 256`, `14.22` waves/SM, achieved occupancy `74.0%` and `80.8%`). However, each thread processed only a single 32-bit `float` (4 bytes):
1. **GELU v1** only reached `60.7%` DRAM throughput (`25.6%` Compute SM throughput): issuing 1 scalar load, ~10+ arithmetic ops (`tanhf`), and 1 scalar store per thread left DRAM under-saturated due to per-thread instruction/latency overhead.
2. **Residual v1** was already heavily DRAM-bound (`83.6%` DRAM throughput), but issuing 3 scalar memory instructions per element across 1M threads still produced `19.3%` Compute (SM) throughput in address calculation, loop/predicate overhead, and memory instruction issue.

Optimization (v2):
- Each thread processes **4 consecutive floats** using CUDA's 128-bit `float4` vector type (the largest natively supported load/store width — Lecture 10-12, slide 35), compiling to coalesced `LDG.E.128` / `STG.E.128` instructions (32 threads x 16 B = 512 B contiguous per warp).
- Grid shrinks 4x from `4096 x 256` (`14.22` waves/SM) to `1024 x 256` (`3.56` waves/SM), cutting total launched threads and memory instructions by 4x while still keeping plenty of waves per SM.
- Pointers are qualified with `__restrict__` to allow read-only cache / compiler load scheduling.
- In GELU v2, evaluating 4 independent `gelu_elem` calls per thread exposes 4-way instruction-level parallelism (ILP) to overlap `tanhf` latency with memory accesses.
- The launchers verify 16-byte alignment (`alignof(float4)`) and fall back safely to v1 if unaligned; any trailing `N % 4` elements are handled by the single thread `idx == N / 4`.

What we expected:
- **GELU v2:** Higher DRAM throughput (moving closer to the ~80% ceiling) and a meaningful speedup (~1.25–1.5x) as 4-way ILP and 4x fewer memory instructions hide `tanhf` and issue overhead.
- **Residual v2:** Under cold-DRAM Nsight Compute profiling, little or no duration drop (since v1 was already pinned at ~83.6% DRAM throughput), but a sharp drop in Compute (SM) throughput and memory-instruction pressure—which should translate into a real speedup whenever inputs are L2-resident (e.g., repeated launches or back-to-back ops in the transformer block).

Results based on profiling (Nsight Compute, RTX 5070, 101 launches each):

| Metric                          | GELU v1   | GELU v2    | Residual v1 | Residual v2 |
| ------------------------------- | --------- | ---------- | ----------- | ----------- |
| Duration, mean [us]             | 12.04     | **9.15**   | 20.17*      | **15.82**   |
| Duration, median [us]           | 11.26     | **9.02**   | 15.46       | 15.65       |
| Duration, std. dev. [us]        | 1.32      | **0.46**   | 45.40*      | **0.53**    |
| Speedup vs v1 (median / mean)   | 1.0x      | **1.25x / 1.32x** | 1.0x | **0.99x / 1.00x*** |
| CUDA-event timing (100 reps) [us] | 12.7    | **8.5 (1.49x)** | 12.4   | **8.0 (1.55x)** |
| Grid x Block                    | 4096 x 256 | 1024 x 256 | 4096 x 256 | 1024 x 256  |
| Waves Per SM                    | 14.22     | 3.56       | 14.22       | 3.56        |
| Theoretical Occupancy [%]       | 100.0     | 100.0      | 100.0       | 100.0       |
| Achieved Occupancy [%]          | 74.01     | **75.42**  | 80.76       | **81.23**   |
| Achieved Active Warps per SM    | 35.52     | **36.20**  | 38.76       | **38.99**   |
| DRAM Throughput [%]             | 60.74     | **74.88**  | 83.55       | **84.08**   |
| L1/TEX Cache Throughput [%]     | 23.63     | 30.45      | 20.57       | 18.92       |
| L2 Cache Throughput [%]         | 27.76     | 34.07      | 34.48       | 34.19       |
| Compute (SM) Throughput [%]     | 25.59     | 23.03      | 19.28       | **5.79**    |
| Registers per thread            | 16        | 32         | 16          | 40          |
| Elapsed Cycles (median)         | 25,270    | **20,033** | 35,244      | 35,816      |

*\*`Residual v1` had a single outlier launch (#37 at `471.81 us`); excluding it, `Residual v1` mean is `15.65 us` (`sd = 0.70 us`), giving a `0.99x` (flat) cold-DRAM ratio vs `Residual v2` (`15.82 us`).*

Both v2 kernels pass all correctness tests (including `V2Streams`, `V2NonMultipleOf4` for `N ∈ {1, 3, 5, 1027}`, and end-to-end `block_forward 2 gpu` with `max abs diff = 8.58e-06`).

Observations:
- **GELU v2 delivers a clear speedup in both cold-DRAM Nsight Compute (`1.25x` median / `1.32x` mean: `11.26 -> 9.02 us`) and warm-L2 CUDA-event timing (`1.49x`: `12.7 -> 8.5 us`).**
  - DRAM throughput jumped by **+14.1 percentage points** (`60.74% -> 74.88%`), L1/TEX rose `23.6% -> 30.5%`, and L2 rose `27.8% -> 34.1%`, while Compute (SM) throughput dropped slightly (`25.6% -> 23.0%`) and launch-to-launch variance fell ~3x (`1.32 -> 0.46 us`).
  - Effective logical bandwidth on `8.39 MB` is `~917 GB/s` (above the 672 GB/s DRAM peak because the 4.19 MB write is absorbed by the 48 MB L2 cache while DRAM serves mainly the cold input read).
- **Residual v2 reveals the difference between cold-DRAM and L2-resident execution:**
  - Under Nsight Compute (which flushes L2 before every replay), Residual v1 was *already* saturated at `83.55%` DRAM throughput (`8.39 MB` of cold reads `a + b` at `~562 GB/s` takes `~14.9 us`, right at the measured `15.46 us` median). Vectorization cannot exceed the physical DRAM ceiling, so cold-DRAM median duration stayed flat (`15.46 -> 15.65 us`, `84.08%` DRAM throughput).
  - However, `float4` cut **Compute (SM) Throughput by 3.3x** (`19.28% -> 5.79%`) and reduced L1/TEX throughput (`20.57% -> 18.92%`), confirming 4x fewer memory and address instructions per element.
  - Because `12.58 MB` fits inside the RTX 5070's 48 MB L2 cache, when the working set is L2-resident (as in the 100-rep CUDA-event test, and in `block_forward` where Residual immediately consumes the L2-resident outputs of cuBLAS `linear_forward`), DRAM is bypassed and the 3.3x lower SM/instruction overhead yields a **1.55x wall-clock speedup (`12.4 -> 8.0 us`)**.
- **No occupancy penalty from higher register usage:** Register usage rose from `16 -> 32` (GELU) and `16 -> 40` (Residual) to hold the `float4` values in registers, but `40 regs x 1536 threads/SM = 61,440 <= 65,536` regs/SM, so Theoretical Occupancy stayed at `100%` and Achieved Occupancy actually ticked up slightly (`74.0% -> 75.4%` for GELU, `80.8% -> 81.2%` for Residual).

Summary and conclusion:
Vectorized `float4` memory accesses improved both elementwise kernels without sacrificing occupancy:
- **GELU v2** overcame v1's per-thread `tanhf` and issue overhead, boosting DRAM throughput from `60.7%` to `74.9%` for a **1.25x–1.32x speedup in Nsight Compute** (`1.49x` in warm-L2 CUDA-event timing).
- **Residual v2** matched v1's already-saturated `~84%` DRAM ceiling under cold-DRAM profiling while slashing SM instruction overhead **3.3x** (`19.3% -> 5.8%`), delivering a **1.55x speedup** when tensors reside in the 48 MB L2 cache (the realistic case inside the transformer block pipeline).

Next Steps / Future Work for GELU & Residual:
- Both kernels are now within ~15–25% of hardware peak bandwidth and take `< 10 us` when L2-warm. Further gains in the full transformer block will come primarily from **kernel fusion** (fusing Residual + LayerNorm, or cuBLAS epilogue / bias + GELU) to eliminate intermediate global/L2 round-trips and kernel launch overhead altogether.

#### Optimizing GPU Occupancy
---
#### Guidelines (from the slides):
---
- Expose enough parallelism to
	- Keep all cores working
		- Number of thread blocks > number of SMs
	- Hide synchronization latency
		- Number of thread blocks > 2 * number of SMs
- Scalability envisioning future devices
	- Number of thread blocks > 100 * number of SMs


##### Let's try to achieve:
---
> Number of thread blocks > 2 * number of SMs = Number of thread blocks > 96
> 100% Theoretical Occupancy

##### The simplest solution:
-> $3*48=144$ blocks of $1536/3=512$ threads.

##### Other possible solutions:
-> $4*48=192$ blocks of $1536/4=384$ threads
-> $5*48=240$ blocks of $1536/5=307.2$ threads (we lose 100% occupancy, as 1536 is not a multiple of 5, therefore we cannot use every thread possible in every SM)
-> $6*48=288$ blocks of $1536/6=256$ threads (this is the default solution chosen for Residual and GELU)
-> $7*48=336$ blocks of $1536/7=219.428571$ threads (we lose 100% occupancy, as 1536 is not a multiple of 7, therefore we cannot use every thread possible in every SM)
-> $8*48=384$ blocks of $1536/8=192$ threads
-> $9*48=432$ blocks of $1536/9=170.(6)$ threads (we lose 100% occupancy, as 1536 is not a multiple of 9, therefore we cannot use every thread possible in every SM)
-> $10*48=480$ blocks of $1536/10=153.6$ threads (we lose 100% occupancy, as 1536 is not a multiple of 10, therefore we cannot use every thread possible in every SM)
-> $11*48=528$ blocks of $1536/11=139.636364$ threads (we lose 100% occupancy, as 1536 is not a multiple of 11, therefore we cannot use every thread possible in every SM)
-> $12*48=576$ blocks of $1536/12=128$ threads (this is the default solution chosen for SoftMax, Attention and Layer Norm)
...
-> $16*48=768$ blocks of $1536/16=96$ threads
...
-> $24*48=1152$ blocks of $1536/24=64$ threads
...

##### How to choose:
---
Using 144, 192, 288, 384, 576 or 768 blocks, we can get 100% theoretical occupancy, given the right thread count, so the difference lies in balancing how many resources each block gets, both in terms of shared memory and thread registers, and the `__syncthreads()` Barrier Cost.

The more blocks one has, the less shared memory and registers each gets, which is a specially important limiting factor in kernels which implement functionality like matrix multiplication, 2D convolutions, stencils or block-level reductions.

On the other hand, the less blocks one has, the more a thread synchronization barrier costs (each block has to wait for more threads to complete before proceeding, each time).

With that said, we should use a different block count for every operation, depending on its specific kernel needs (inferred from baseline profiling).

Another problem that can occur—even with 100% theoretical occupancy—is that a kernel's grid simply does not expose enough thread blocks or warps to fill the 48 SMs (e.g., 1 thread per row in LayerNorm/SoftMax or 1 thread per query in Attention). In that case, we follow a structured **Profiling -> Hypothesis -> Test -> New Hypothesis** loop:
1. First test whether **adjusting block size / block count** alone improves achieved occupancy.
2. If it does not, diagnose *why*:
   - If the kernel exposes too few blocks/warps (low grid parallelism), **change the parallelization granularity** (e.g. 1 thread/row -> 1 warp/row, 1 thread/query -> 1 warp/query + tiling) so a single grid genuinely saturates the SMs.
   - If the kernel already achieves high occupancy (~75–82%) and is memory-bandwidth bound (Residual, GELU), focus on **memory efficiency per thread** (e.g. 128-bit `float4` vectorized loads/stores) rather than block-size tuning alone.
   - Where a single operation still cannot saturate the GPU on its own (e.g. LayerNorm `v2` at 0.44 waves/SM), **Concurrent Grids** (Lecture 10-12, slide 77) only helps when there is *genuinely different* independent work to overlap—as confirmed by our Phase 2 stream analysis above, splitting a single kernel or a linear chain of dependent ops into batch slices does not add total parallelism. For this linear transformer block, the real pipeline-level levers are **kernel fusion** (e.g. Residual + LayerNorm), **CUDA Graphs** (to cut launch overhead on ~6 us kernels), and **streams for H2D/D2H transfer overlap** (`e2e` mode).

#### Baseline Operation Bottlenecks (Profiling -> Hypothesis -> Test):
---
##### Masked Multi Head Self Attention
- **Baseline Profiling (`v1`, 1 thread/query, 128 threads/block; 48 SMs x 12 = 576 resident block slots):**
  - Theoretical Occupancy [%]: `100` (48 warps/SM)
  - Achieved Occupancy [%]: `5.59` (2.68 active warps/SM)
- **Hypothesis 1 (Block-size tuning):** The grid is too small (32 blocks of 128 threads for 48 SMs). Reducing block size to 96 threads (768 resident block slots -> more, smaller blocks) might distribute work more evenly and raise achieved occupancy.
- **Test 1 (96 threads/block / 768 block capacity):**
  - Theoretical Occupancy [%]: `100` (48 warps/SM)
  - Achieved Occupancy [%]: `4.33` (2.08 active warps/SM)
- **Conclusion:** Achieved occupancy actually *worsened*. Because each thread handles an entire query (with `scores[MAX_T]` in local memory and uncoalesced Q/K/V accesses), changing block size cannot create enough parallel work to fill 48 SMs.
- **New Hypothesis 2 (Parallelization granularity + tiling, Phase 3):** Change the mapping from 1 thread/query to **1 warp/query** with **shared-memory KV tiling** and **online softmax** (`v2` -> `v3`), expanding the grid to 512 blocks of 256 threads (16 x 4 x 8), coalescing all Q/K/V/O accesses, and eliminating local-memory spills.

##### SoftMax
- **Baseline Profiling (`v1`, 1 thread/row, 128 threads/block; 32 blocks for 48 SMs):**
  - Theoretical Occupancy [%]: `100` (48 warps/SM)
  - Achieved Occupancy [%]: `8.24` (3.96 active warps/SM)
- **Hypothesis & Conclusion:** Same root cause as Attention `v1`: 1 thread/row produces only 32 blocks for 48 SMs and uncoalesced strided reads across rows (L1/TEX throughput 82.9%). Block-size tuning alone cannot fix the underlying parallelism deficit.
- **New Hypothesis (Parallelization granularity, Phase 3):** Map **1 warp per row** with the row kept in registers and warp-shuffle reductions (`v2`), then combine max+sum into an **online normalizer** (`v3`).
- **Test Result (`v2` & `v3` profiled above):** With `v2`, the grid expands 32 -> 512 blocks (1.78 waves/SM), achieved occupancy jumps **8.2% -> 76.0%**, and duration drops **45.62 us -> 6.12 us (7.5x speedup)**. Testing `v3` (online normalizer) yields **6.10 us** (no measurable gain over `v2`, since `v2` already keeps the row in registers and avoids a second global-memory read).

##### Layer Normalization
- **Baseline Profiling (`v1`, 1 thread/row, 128 threads/block; 8 blocks for 48 SMs):**
  - Theoretical Occupancy [%]: `100` (48 warps/SM)
  - Achieved Occupancy [%]: `8.32` (3.99 active warps/SM)
- **Hypothesis & Conclusion:** Same root cause as SoftMax `v1`, even more severe: 1024 rows / 128 threads = only 8 blocks, leaving 40 of 48 SMs completely idle.
- **New Hypothesis (Parallelization granularity, Phase 3):** Map **1 warp per row** with the row kept in registers and warp-shuffle reductions (`v2`).
- **Test Result (`v2` profiled above):** Grid expands 8 -> 128 blocks (0.44 waves/SM), achieved occupancy jumps **8.3% -> 44.2%**, and duration drops **70.03 us -> 6.16 us (11.4x speedup)**. Because `rows = 1024` exposes at most 1024 warps (vs. 2304 resident warp slots on 48 SMs), a single LayerNorm call still cannot fully fill the GPU—making it a prime candidate for **kernel fusion** (Residual + LayerNorm) and **CUDA Graphs** at the pipeline level.

##### Residual Addition
- **Notes:** Element-wise, no synchronization needed; strictly memory-bandwidth bound (2 reads + 1 write per float).
- **Baseline Profiling (`v1`, 256 threads/block; 288 resident block slots):**
  - Theoretical Occupancy [%]: `100` (48 warps/SM)
  - Achieved Occupancy [%]: `80.97` (38.87 active warps/SM)
- **Hypothesis 1 (Block-size tuning):** Occupancy is already high (~81%), so halving block size to 128 threads (576 resident block slots) may smooth tail effects and push achieved occupancy closer to 100%.
- **Test 1 (128 threads/block / 576 block capacity):**
  - Theoretical Occupancy [%]: `100` (48 warps/SM)
  - Achieved Occupancy [%]: `81.92` (39.32 active warps/SM)
- **Conclusion:** Only a ~1% occupancy gain—occupancy is no longer the bottleneck.
- **New Hypothesis 2 (Memory throughput, Phase 3):** Use **128-bit vectorized `float4` loads/stores** (`v2`, Lecture 10-12 slides 35 & 51) to cut memory instructions by 4x and saturate DRAM bandwidth more effectively.

##### GELU Activation Function
- **Notes:** Element-wise, no synchronization needed.
- **Baseline Profiling (`v1`, 256 threads/block; 288 resident block slots):**
  - Theoretical Occupancy [%]: `100` (48 warps/SM)
  - Achieved Occupancy [%]: `74.06` (35.55 active warps/SM)
- **Hypothesis 1 (Block-size tuning):** Test 128 threads/block (576 resident block slots) to see if smaller blocks improve achieved occupancy.
- **Test 1 (128 threads/block / 576 block capacity):**
  - Theoretical Occupancy [%]: `100` (48 warps/SM)
  - Achieved Occupancy [%]: `73.94` (35.49 active warps/SM)
- **Conclusion:** Slightly worse (-0.12%); as with Residual Addition, occupancy is already high enough to hide latency and block-size tuning yields no gain.
- **New Hypothesis 2 (Memory throughput & ILP, Phase 3):** Use **128-bit vectorized `float4` loads/stores** (`v2`), cutting memory instructions by 4x and exposing instruction-level parallelism (ILP) across 4 independent `tanhf` evaluations per thread.

#### Optimizing the Pipeline
---
Current Status: Complete. All 7 pipeline presets (`block_forward_baseline.ncu-repz` and `block_forward_preset_2..7.ncu-repz`) and live CUDA-event / host-clock timings (`gpu`, `graph 1`, `e2e 0/1`) have been profiled and analyzed.
CPU Pipeline Baseline Result: **268.0361 ms/forward pass**

##### Experimental Setup & Methodology
- **Pipeline architecture (one pre-LN GPT-2 transformer block, `B=8, T=128, C=256, NH=4, HS=64, FFN=1024`, `ROWS = 1024`):**
  1. `LN1` (`1024 x 256`) -> 2. `QKV GEMM` (`cuBLAS`, `1024 x 256 @ 256 x 768`) -> `[optional 3x cudaMemcpy2D QKV split]` -> 3. `Attention` (`B=8, T=128, NH=4, HS=64`) -> 4. `Attn-Proj GEMM` (`cuBLAS`, `1024 x 256 @ 256 x 256`) -> 5. `Residual 1` (`262,144` floats) -> 6. `LN2` (`1024 x 256`) -> 7. `FFN1 GEMM` (`cuBLAS`, `1024 x 256 @ 256 x 1024`) -> 8. `GELU` (`1,048,576` floats) -> 9. `FFN2 GEMM` (`cuBLAS`, `1024 x 1024 @ 1024 x 256`) -> 10. `Residual 2` (`262,144` floats).
  *(The standalone SoftMax kernel is not called directly here because Attention computes its own causal softmax internally.)*
- **Two complementary profiling methods (RTX 5070):**
  1. **Nsight Compute (`block_forward_baseline.ncu-repz`, `block_forward_preset_2..7.ncu-repz`):** Single-stream `gpu` mode, 110 launches per report (10 compute kernels x 11 passes: 1 warm-up + 10 timed), locked clocks (`~2.32 GHz`), L2 flushed between replays. Because three reports contain isolated WDDM/profiler outlier launches (`Preset 3` Attention pass #5 at `2723.0 us`; `Preset 6` FFN1 GEMM pass #2 at `1484.0 us`; `Preset 7` GELU pass #7 at `667.0 us`), per-pass totals use the **sum of per-stage medians**. Note that `ncu` measures **compute kernels only**—it excludes `cudaMemcpy2D` device-to-device copies and CPU/WDDM launch overhead.
  2. **CUDA-event & host-clock timings (`block_forward.exe`, median of 5 runs x `GPU_REPS = 10`):** Unlocked boost clocks and warm 48 MB L2 cache (where the 1–4 MB intermediate activations stay resident between consecutive stages), capturing the true wall-clock cost including `cudaMemcpy2D`, kernel launch overhead, CUDA Graphs (`graph 1`), and host<->device transfers (`e2e 0/1`).
- **Correctness:** Every preset and mode passes end-to-end validation against the CPU reference chain (`max abs diff = 8.58e-06` to `9.06e-06`, well below `tol = 0.02`).

##### Incremental Preset Ladder

Each preset adds **one** optimization on top of the previous one so its individual pipeline contribution can be isolated:

| Preset / Config | Change Introduced | LN | Attn | Res | GELU | QKV Split | Execution Mode |
|---|---|---|---|---|---|---|---|
| CPU Baseline | Reference C++ implementation | CPU | CPU | CPU | CPU | CPU copy | Single-threaded CPU |
| **Preset 1** (`baseline`) | All v1 baseline CUDA kernels | v1 | v1 | v1 | v1 | 3x `cudaMemcpy2D` | Default stream (`gpu`) |
| **Preset 2** | + LayerNorm v2 (warp/row, registers) | **v2** | v1 | v1 | v1 | 3x `cudaMemcpy2D` | Default stream (`gpu`) |
| **Preset 3** | + Attention v2 (shared-mem KV tiling only) | v2 | **v2** | v1 | v1 | 3x `cudaMemcpy2D` | Default stream (`gpu`) |
| **Preset 4** | + Attention v3 (tiling + warp/query + online softmax) | v2 | **v3** | v1 | v1 | 3x `cudaMemcpy2D` | Default stream (`gpu`) |
| **Preset 5** | + Residual v2 (`float4` vectorized) | v2 | v3 | **v2** | v1 | 3x `cudaMemcpy2D` | Default stream (`gpu`) |
| **Preset 6** | + GELU v2 (`float4` vectorized + 4-way ILP) | v2 | v3 | v2 | **v2** | 3x `cudaMemcpy2D` | Default stream (`gpu`) |
| **Preset 7** | + `qkv_direct` (read interleaved `[ROWS, 3*C]` QKV directly) | v2 | v3 | v2 | v2 | **None (`ld = 3*C`)** | Default stream (`gpu`) |
| **Preset 7 + `graph 1`** | + Phase 2 CUDA Graph capture (1 stream) | v2 | v3 | v2 | v2 | None (`ld = 3*C`) | CUDA Graph (`graph 1`) |

##### Overall Pipeline Progression (Device-Only Forward Pass)

| Config | CUDA-Event [ms] | Delta vs Prev [us] | Incremental Speedup | Cumulative vs Preset 1 | Speedup vs CPU | NCU Kernel Sum (median) [us] | Custom / cuBLAS Share (NCU) |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU Baseline | 268.0361 | — | — | — | 1.0x | — | — |
| **Preset 1 (Baseline)** | 1.1182 | — | 1.000x | 1.00x | 239.7x | 1693.2 | 90.1% / 9.9% (`1525.3 / 167.9 us`) |
| **Preset 2 (+LN v2)** | 1.0136 | -104.6 | **1.103x** | 1.10x | 264.4x | 1398.6* | 88.0% / 12.0% (`1230.8 / 167.8 us`) |
| **Preset 3 (+Attn v2)** | 1.2277 | +214.1 | **0.826x** (slower) | 0.91x | 218.3x | 1545.8 | 89.1% / 10.9% (`1378.0 / 167.8 us`) |
| **Preset 4 (+Attn v3)** | **0.2370** | **-990.7** (-776.6 vs P2) | **5.180x** (4.28x vs P2) | **4.72x** | **1131.0x** | **275.8** | **39.2% / 60.8%** (`108.2 / 167.6 us`) |
| **Preset 5 (+Res v2)** | 0.2367 | -0.3 | 1.001x (flat) | 4.72x | 1132.4x | 276.6 | 39.4% / 60.6% (`108.9 / 167.7 us`) |
| **Preset 6 (+GELU v2)** | 0.2358 | -0.9 | 1.004x | 4.74x | 1136.7x | 274.3 | 38.9% / 61.1% (`106.7 / 167.7 us`) |
| **Preset 7 (+`qkv_direct`)** | **0.2198** | **-16.0** | **1.073x** | **5.09x** | **1219.5x** | 274.7** | 39.0% / 61.0% (`107.1 / 167.6 us`) |
| **Preset 7 + `graph 1`** | **0.2035** | **-16.3** | **1.080x** | **5.49x** | **1317.1x** | — | Same kernels; ~16 us launch overhead removed |

*\*Methodological note on Preset 1 vs Preset 2 Nsight Compute reports: `block_forward_baseline.ncu-repz` was captured before adding the `int ld` stride parameter to `attention_forward_kernel` (`1360.2 us`, `3.16M` cycles), whereas `block_forward_preset_2.ncu-repz` was captured after that refactor (`1195.5 us`, `2.78M` cycles at the exact same `2.324 GHz` clock). Of the `-294.6 us` NCU drop from Preset 1 to Preset 2, **`-128.8 us`** is LayerNorm v2 (`2 x 64.4 us`) and `-164.7 us` is that Attention v1 recompile. The CUDA-event column (`1.1182 -> 1.0136 ms`, **`-104.6 us`**) runs both presets from the exact same binary and reflects LayerNorm v2's true apples-to-apples gain.*
*\*\*Nsight Compute does not profile `cudaMemcpy2D` D2D copies, so Preset 7's `-16.0 us` gain appears in CUDA-event timing rather than the NCU compute-kernel sum.*

##### End-to-End Progression Including Host<->Device Transfers (`e2e`, 1 MB H2D + 1 MB D2H)

| Config | Host-Clock E2E [ms] | Transfer + Sync Overhead vs `gpu` [us] | Speedup vs Preset 1 `e2e 0` | Speedup vs CPU |
|---|---:|---:|---:|---:|
| Preset 1 `e2e 0` (synchronous, pageable) | 1.3860 | ~268 | 1.00x | 193.4x |
| Preset 1 `e2e 1` (pinned, 1 stream) | 1.2484 | ~130 | 1.11x | 214.7x |
| Preset 7 `e2e 0` (synchronous, pageable) | 0.4939 | ~274 | 2.81x | 542.7x |
| **Preset 7 `e2e 1` (pinned, 1 stream)** | **0.3430** | **~123** | **4.04x** (1.44x vs P7 `e2e 0`) | **781.4x** |

##### Per-Stage Nsight Compute Breakdown: Baseline (Preset 1) vs Final Optimized (Preset 7)

| Pipeline Stage | Preset 1 Grid x Block | Preset 1 Med [us] (% pass) | Preset 1 Occ / SM / DRAM [%] | Preset 7 Grid x Block | Preset 7 Med [us] (% pass) | Preset 7 Occ / SM / DRAM [%] | Stage Speedup |
|---|---|---:|---|---|---:|---|---:|
| 1. **LN1** (custom) | `8 x 128` | 70.56 (4.2%) | 8.3 / 1.3 / 3.3 | `128 x 256` | **6.30** (2.3%) | 44.2 / 12.7 / 26.1 | **11.2x** |
| 2. QKV GEMM (`cuBLAS` `magma`) | `12x16 x 8x16` | 36.38 (2.1%) | 28.0 / 59.1 / 8.3 | `12x16 x 8x16` | 36.29 (13.2%) | 28.0 / 59.1 / 8.2 | 1.00x |
| 3. **Attention** (custom) | `32 x 128` | 1360.16 (80.3%) | 5.6 / 4.4 / 0.8 | `(16,4,8) x 256` | **74.43** (27.1%) | 70.0 / 74.5 / 7.3 | **18.3x** |
| 4. Attn-Proj GEMM (`cuBLAS` `cutlass`) | `64x1x4 x 128` | 23.36 (1.4%) | 28.0 / 39.2 / 11.9 | `64x1x4 x 128` | 23.20 (8.4%) | 28.0 / 39.7 / 11.0 | 1.01x |
| 5. **Residual 1** (custom) | `1024 x 256` | 5.41 (0.3%) | 77.5 / 14.4 / 59.2 | `256 x 256` | 5.66 (2.1%) | 59.6 / 4.3 / 57.7 | 0.96x |
| 6. **LN2** (custom) | `8 x 128` | 70.69 (4.2%) | 8.3 / 1.2 / 3.5 | `128 x 256` | **6.21** (2.3%) | 44.2 / 12.8 / 26.3 | **11.4x** |
| 7. FFN1 GEMM (`cuBLAS` `magma`) | `16x16 x 8x16` | 50.21 (3.0%) | 34.7 / 56.7 / 10.0 | `16x16 x 8x16` | 50.21 (18.3%) | 34.7 / 56.8 / 8.8 | 1.00x |
| 8. **GELU** (custom) | `4096 x 256` | 12.80 (0.8%) | 73.9 / 24.7 / 62.4 | `1024 x 256` | **8.93** (3.3%) | 75.5 / 21.5 / 73.0 | **1.43x** |
| 9. FFN2 GEMM (`cuBLAS` `cutlass`) | `32x1x6 x 128` | 57.95 (3.4%) | 21.5 / 44.1 / 14.5 | `32x1x6 x 128` | 57.92 (21.1%) | 21.5 / 44.1 / 14.9 | 1.00x |
| 10. **Residual 2** (custom) | `1024 x 256` | 5.66 (0.3%) | 77.3 / 14.3 / 57.6 | `256 x 256` | 5.54 (2.0%) | 58.1 / 4.4 / 57.7 | 1.02x |
| **Subtotal: 6 Custom Kernels** | — | **1525.28** (90.1%) | — | — | **107.07** (39.0%) | — | **14.25x** |
| **Subtotal: 4 cuBLAS GEMMs** | — | **167.90** (9.9%) | — | — | **167.62** (61.0%) | — | 1.00x |
| **Total All 10 Kernels (NCU)** | — | **1693.18** (100%) | — | — | **274.69** (100%) | — | **6.16x** |

##### Step-by-Step Analysis of Each Preset

1. **Preset 1 (Baseline — `1.1182 ms`, `239.7x` vs CPU):**
   - Porting the transformer block to the GPU already yields a **240x speedup** over single-threaded C++.
   - However, Nsight Compute immediately exposes a massive imbalance: our 6 custom kernels account for **90.1%** (`1525.3 us`) of all GPU compute time, while the 4 cuBLAS matrix multiplications (the majority of the FLOPs!) take only **9.9%** (`167.9 us`).
   - **Attention v1 alone consumes 80.3% (`1360.2 us`)** of the entire block (`5.6%` occupancy, `4.4%` SM throughput), followed by the two **LayerNorm v1** calls at **8.3%** (`141.3 us` combined, `8.3%` occupancy, `83.6%` L1 thrashing). GELU (`0.8%`) and both Residuals (`0.7%`) are already negligible at this stage.

2. **Preset 2 (+ LayerNorm v2 — `1.0136 ms`, `1.103x` incremental, `-104.6 us`):**
   - Replacing 1-thread-per-row LayerNorm with warp-per-row + register caching + `__shfl_xor_sync` cuts both LN1 (`70.56 -> 6.21 us`) and LN2 (`70.69 -> 6.24 us`) by **11.3x** in Nsight Compute (raising occupancy `8.3% -> 44.2%` and collapsing L1 saturation `83.6% -> 17.2%`).
   - Even though LayerNorm improved by >11x individually, Amdahl's Law caps the whole-block speedup at **1.10x** (`-9.4%`) because Attention v1 now represents **85.5%** of total GPU kernel time.

3. **Preset 3 (+ Attention v2: shared-memory KV tiling only — `1.2277 ms`, `0.826x` incremental, `+214.1 us` regression):**
   - Adding shared-memory KV tiling *without* changing the 1-thread-per-query structure makes the pipeline **21.1% slower** (`1.0136 -> 1.2277 ms` CUDA-event; `1195.5 -> 1342.7 us` NCU median for Attention, plus an outlier pass at `2723.0 us`).
   - **Why:** For `B=8, T=128, NH=4, HS=64`, `K` and `V` are only 1 MB each and already fit inside the RTX 5070's 48 MB L2 cache. Tiling trims L2 throughput slightly (`29.4% -> 26.3%`), but cannot fix `5.8%` occupancy, uncoalesced `Q`/`out` accesses, or `scores[256]` local-memory spilling—while adding `__syncthreads()` barriers and an uneven 64-block/48-SM 2-wave tail.
   - **Lesson:** Measuring every intermediate step in the real pipeline prevented a silent regression; Attention v2 is strictly an educational stepping stone and must not be kept on its own.

4. **Preset 4 (+ Attention v3: tiling + warp-per-query + FlashAttention-style online softmax — `0.2370 ms`, `5.18x` vs P3 / `4.28x` vs P2, `4.72x` cumulative):**
   - **The defining breakthrough of the project.** Combining shared-memory KV tiling with 1 warp per query (`512 x 256`, `2.13` waves/SM) and register-resident per-tile online softmax drops Attention from `1342.7 us` (P3) / `1360.2 us` (P1) down to **`72.86 us`** (**18.4x–18.7x** faster), lifting occupancy to `70.1%`, SM compute throughput to `74.9%`, and shared-memory (L1/TEX) throughput to `93.3%`, while cutting L2 traffic `2.6x` (`26.3% -> 9.9%`).
   - Total Nsight Compute kernel time drops **5.60x** (`1545.8 -> 275.8 us`), and CUDA-event wall-clock time drops **4.28x vs Preset 2** (`1.0136 -> 0.2370 ms`, crossing **1,131x faster than CPU**).
   - **Bottleneck inversion:** Custom kernels plunge from **89.1%** down to **39.2%** of kernel time (`108.2 us`), while the 4 untouched cuBLAS GEMMs (`167.6 us`) become the new dominant component at **60.8%**.

5. **Preset 5 (+ Residual v2: `float4` vectorized — `0.2367 ms`, `1.001x`, flat):**
   - Although Residual v2 delivered a `1.55x` warm-L2 speedup in the standalone test (`N = 1,048,576`, `1024 x 256`, `3.56` waves/SM), inside `block_forward` each residual operates on `ROWS * C = 262,144` floats (**4x smaller**, only 1 MB per tensor).
   - At `N = 262,144`, `float4` shrinks the grid from `1024 x 256` (`3.56` waves/SM, `77.2%` occ) down to **`256 x 256`** (**`0.89` waves/SM**, `59.3%` occ). While SM compute overhead drops **3.3x** (`14.1% -> 4.3%`), the sub-wave grid (<1 wave/SM) and ramp/drain cost offset that gain, leaving both NCU duration (`5.57/5.66 -> 5.73/5.76 us`) and wall-clock time (`0.2370 -> 0.2367 ms`) flat.
   - **Lesson:** Vectorization gains depend strongly on tensor size; at `N = 262K` (~5.6 us each, ~4% of total time), Residual is already too short to move the needle via `float4` alone—it needs **kernel fusion** (Residual + LayerNorm) rather than micro-tuning.

6. **Preset 6 (+ GELU v2: `float4` vectorized + 4-way ILP — `0.2358 ms`, `1.004x` incremental, `4.74x` cumulative):**
   - Unlike Residual, GELU runs on the FFN-expanded tensor `ROWS * FFN = 1,048,576` floats (same 1M size as the standalone test, `1024 x 256`, `3.56` waves/SM).
   - Inside the pipeline, GELU v2 reproduces its standalone win: NCU median drops **`11.26 -> 8.96 us`** (**1.26x** vs P5, **1.43x** vs P1's `12.80 us`), DRAM throughput rises **`58.6% -> 72.5%`**, and occupancy rises `73.8% -> 75.4%`.
   - By Amdahl's Law, speeding up a stage that is only `4.1%` of the optimized pipeline (`11.3 us` of `276.6 us`) translates to a modest `-2.2 us` in NCU (`-0.9 us` median / `-11.9 us` mean in CUDA-event timing, with variance tightening from `sd = 0.0250` to `0.0023 ms`).

7. **Preset 7 (+ `qkv_direct`: eliminating the 3 `cudaMemcpy2D` QKV split copies — `0.2198 ms`, `1.073x` incremental, `-16.0 us`, `5.09x` cumulative):**
   - Instead of copying `[ROWS, 3*C]` out of `b.qkv` into three separate `[ROWS, C]` buffers (`b.q`, `b.k`, `b.v`) via three strided `cudaMemcpy2D` calls (6 MB of global/L2 copy traffic + 3 API calls), `attention_forward_qkv` reads Q, K, and V directly from `b.qkv + {0, C, 2*C}` with row stride `ld = 3*C`. Because each warp still reads 64 contiguous floats (`HS`) within a row, global memory accesses stay **100% coalesced**.
   - **Nsight Compute confirms zero kernel penalty:** Attention v3 median goes from `73.79 us` (P6) to `74.43 us` (P7) — virtually unchanged (`+0.6 us`, within `sd = 2.3 us`), with identical `70.0%` occupancy and `74.5%` SM throughput.
   - **CUDA-event timing reveals the real win:** Dropping the 3 `cudaMemcpy2D` calls saves **`16.0 us`** (`0.2358 -> 0.2198 ms`, **1.073x faster**), making `qkv_direct` the **3rd largest optimization in the entire pipeline** (after Attention v3 and LayerNorm v2)! Even inside a CUDA Graph, Preset 7 (`0.2035 ms`) still beats Preset 6 (`0.2104 ms`) by `6.9 us`, proving the saving comes from both real GPU memory-copy work and reduced driver dispatch overhead.

8. **Closing the Loop with Phase 2 (`Preset 7 + graph 1` and `Preset 7 + e2e 1`):**
   - **CUDA Graph (`Preset 7 + graph 1` -> `0.2035 ms`, `1.080x` over Preset 7 `gpu`, `5.49x` over Preset 1, `1,317.1x` over CPU):** Once the 10 kernels take only ~220 us combined (with 5 of them under 10 us), WDDM CPU launch overhead becomes ~7.5% of runtime. Capturing the single-stream forward pass into a CUDA Graph reclaims **`16.3 us`** (`~1.6 us/kernel`), delivering the fastest device-only forward pass of the project.
   - **End-to-End with Transfers (`Preset 7 + e2e 1` -> `0.3430 ms`, `4.04x` over Preset 1 `e2e 0`, `781.4x` over CPU):** Once compute shrinks from `1.12 ms` to `0.22 ms`, pageable H2D+D2H transfers (`~0.27 ms` for 2 MB) become **55% of total end-to-end latency** (`0.4939 ms` in `e2e 0`). Switching to pinned host memory (`cudaMallocHost` + `cudaMemcpyAsync` on 1 stream) cuts transfer overhead in half (`~123 us`), raising overall end-to-end speedup from `2.81x` to **`4.04x`**.

##### Overall Conclusions & Big Picture

1. **Impact Ranking of Every Optimization (from largest to smallest pipeline impact):**
   1. **GPU port (Preset 1 vs CPU):** **239.7x** (`268.04 -> 1.118 ms`) — moving dense tensor math to 48 SMs + cuBLAS.
   2. **Attention v3 — warp-per-query + KV tiling + online softmax (Preset 4):** **4.28x** vs P2 (`-776.6 us`, cutting custom kernel time by >11x) — fixing the 85% bottleneck.
   3. **LayerNorm v2 — warp-per-row + registers + shuffles (Preset 2):** **1.103x** (`-104.6 us`, 11.3x faster per LN call).
   4. **CUDA Graph capture (`Preset 7 + graph 1`):** **1.080x** (`-16.3 us`) — eliminating per-kernel launch overhead once kernels are short.
   5. **Zero-copy QKV stride (`qkv_direct`, Preset 7):** **1.073x** (`-16.0 us`) — eliminating 3 unnecessary `cudaMemcpy2D` passes without hurting coalescing.
   6. **Pinned memory (`e2e 1` vs `e2e 0`):** **1.44x** end-to-end (`-150.9 us`) when H2D/D2H activation transfers are included.
   7. **GELU v2 (`float4`, Preset 6):** **1.004x** pipeline (`1.26x–1.43x` on GELU itself; capped by Amdahl's Law at 3–4% of total time).
   8. **Residual v2 (`float4`, Preset 5):** **~1.00x** pipeline (beneficial at `N = 1M`, but sub-wave at `block_forward`'s `N = 262K`).
   9. **Negative / rejected optimizations (validated by profiling):**
      - **Attention v2 (KV tiling alone, Preset 3):** **0.826x (21% slower)** — tiling without raising occupancy/coalescing adds barrier & tail overhead when K/V already fit in L2.
      - **Multi-stream batch slicing (`streams N > 1`):** **1.06x–3.10x slower** — slicing a linear chain multiplies kernel launches and shrinks GEMM dimensions without exposing new parallelism.

2. **Amdahl's Law in Action — Where Time Goes Now:**
   - Across Presets 1 -> 7, **our 6 custom kernels became 14.25x faster** in Nsight Compute (`1525.3 -> 107.1 us`), slashing total kernel time **6.16x** (`1693.2 -> 274.7 us`) and live device wall-clock time **5.09x** (`1.1182 -> 0.2198 ms`, or **5.49x** with `graph 1` at `0.2035 ms`).
   - In the final pipeline, **the 4 provided cuBLAS FP32 GEMMs account for 61.0% (`167.6 us`)** of all GPU compute time, while **Attention v3 accounts for 27.1% (`74.4 us`)**. The remaining 5 custom kernels combined (LN1, LN2, Residual 1, Residual 2, GELU) take only **`32.6 us` (11.9%)** total!

3. **What Would Take Performance Even Further (Future Work):**
   - **Kernel fusion (next highest-leverage custom optimization):** Fusing `Residual + LayerNorm` (eliminating 1 kernel launch + 1 MB global write/read round-trip on `resid1`) and fusing `GELU` into an FFN1 cuBLAS epilogue (`cublasLt` `CUBLASLT_EPILOGUE_GELU`) would eliminate 2–3 of the remaining 10 launches and ~5 MB of intermediate memory traffic.
   - **Buffer reuse:** `b.q`, `b.k`, `b.v` are no longer needed at all under Preset 7 (`qkv_direct`), and non-overlapping intermediate activations (`ln1_out`, `attn_out`, `attn_proj_out`, `ln2_out`, `ffn2_out`) can share a small scratch pool to cut device memory footprint.
   - **Mixed precision (FP16 / BF16 + Tensor Cores):** Since cuBLAS FP32 SIMT GEMMs (`magma_sgemmEx` / `cutlass_80_simt_sgemm`) now represent 61% of kernel time—and Attention v3 is compute/smem-bound at `74.5%` SM / `93.0%` L1/TEX—switching to FP16/BF16 Tensor Cores (cuBLAS `cublasGemmEx` + WMMA/FlashAttention-2 register tiling) is the only way to unlock another multi-x leap on the RTX 5070.
   - **CUDA Graph + Pinned Async Pipeline:** Capturing the pinned H2D -> block -> D2H flow for larger batch sizes or multi-layer transformer stacks (where intermediate layers stay on-device and only the first input and final logits cross PCIe) amortizes both transfer and launch overhead across all layers.
