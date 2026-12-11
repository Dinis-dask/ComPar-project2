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
Current Status: Implementation done. Per-kernel profiling (Nsight Compute, V1Streams tests) analysed below. Still missing: the event-timed results of the V1 vs V1Streams tests and of `block_forward` (gpu / streams N / e2e N / graph N), and an Nsight Systems timeline.
Version: "streams"

What was implemented:
- Stream-aware launchers for the 5 kernels (extra `cudaStream_t` overload; original signatures unchanged).
- `block_forward streams N`: the batch is split into N slices of sequences; each slice runs the whole block on its own non-blocking stream (`cudaStreamNonBlocking`), with its own cuBLAS handle (`cublasSetStream`); fork/join with events (`cudaEventRecord` / `cudaStreamWaitEvent`). Valid because every op is row-wise or per-sequence, so slices are independent.
- `block_forward e2e N`: end-to-end time including the activation transfers; N = 0 is the synchronous baseline (pageable memory, `cudaMemcpy`), N >= 1 uses pinned memory (`cudaMallocHost`) + `cudaMemcpyAsync`, so the H2D/D2H copies of one slice overlap the compute of the others (Lecture 10, slides 21-26).
- `block_forward graph N`: the multi-stream DAG captured once in a CUDA Graph and replayed with `cudaGraphLaunch` (Lecture 10, slide 30).
- `V1Streams` tests: each kernel split into 4 row slices on 4 non-blocking streams.

Motivation based on profiling:
The v1 kernels leave most of the GPU idle (e.g. LayerNorm 8 blocks / SoftMax 32 blocks / Attention 32 blocks for 48 SMs, achieved occupancy 5-8%). The hypothesis was that running independent slices of the batch on different streams would let kernels execute concurrently and fill the idle SMs, and that pinned memory + async copies would hide the host<->device transfers.

Results based on profiling (Nsight Compute, RTX 5070, B=8, T=128, version 1):

IMPORTANT methodological note: Nsight Compute serializes kernels and replays each one in isolation to collect its counters, so it measures each stream slice ALONE and cannot show any concurrency between streams. These reports therefore show the cost of one slice, not the effect of the streams.

| Kernel | Full kernel: grid x block | Full kernel [us] | 1 slice (1/4): grid x block | 1 slice [us] | 4 slices in series [us] |
|---|---|---|---|---|---|
| GELU | 4096 x 256 | 12.04 | 1024 x 256 | 4.63 | 18.5 |
| Residual | 4096 x 256 | 20.17 | 1024 x 256 | 5.64 | 22.6 |
| LayerNorm | 8 x 128 | 70.03 | 2 x 128 | 72.58 | 290.3 |
| SoftMax | 32 x 128 | 45.62 | 8 x 128 | 46.82 | 187.3 |
| Attention | 32 x 128 | 1657.6 | 8 x 128 | 1388.7 | 5554.8 |

| Kernel | DRAM Throughput full -> slice [%] | Achieved Occupancy full -> slice [%] |
|---|---|---|
| GELU | 60.7 -> 38.0 | 74.0 -> 73.4 |
| Residual | 83.5 -> 59.6 | 80.8 -> 77.2 |
| LayerNorm | 3.3 -> 1.1 | 8.3 -> 8.3 |
| SoftMax | 9.8 -> 2.8 | 8.2 -> 8.3 |
| Attention | 0.7 -> 0.4 | 5.6 -> 5.6 |

Observations:
- **Latency-bound kernels (LayerNorm, SoftMax, Attention v1): one slice takes as long as the whole kernel** (72.6 vs 70.0 us, 46.8 vs 45.6 us). In v1 one thread processes one row (or one query) sequentially, so the kernel time is set by the work of a single thread, not by the number of rows. Splitting the rows into slices shrinks the grid (8 -> 2 blocks in LayerNorm) but not the per-thread work. Even with perfect concurrency, 4 slices on 4 streams take at best about as long as the single unsplit kernel: the 4 concurrent slices together expose exactly the same blocks (same total parallelism) as the original launch.
- **Attention slice is ~16% faster in isolation** (1388.7 vs 1657.6 us), probably because a slice alone has 4x fewer blocks competing for L1/L2 and memory. When the 4 slices run concurrently that contention comes back, so no real gain is expected from this either.
- **Memory-bound kernels (GELU, Residual): slices use the memory less efficiently** (GELU DRAM 60.7% -> 38.0%, Residual 83.5% -> 59.6%): smaller grids ramp up and drain relatively more. Since the whole kernel was already close to bandwidth-bound, concurrent slices cannot exceed the bandwidth either; at best they match the unsplit kernel, plus the cost of 4 launches instead of 1.
- General conclusion: splitting a data-parallel kernel into N concurrent launches cannot expose more parallelism than the single launch already had; it only adds launch/synchronization overhead. Streams pay off when there is DIFFERENT independent work to overlap: (1) host<->device transfers with computation (the `e2e` mode), (2) independent kernels. The block pipeline is a linear chain of dependent ops, so (2) is limited to the batch slices, which, as shown above, do not add parallelism.

Expected results still to be measured (to confirm with event timings / Nsight Systems):
- `streams N` vs `gpu`: no gain (or slightly slower) for N > 1.
- `e2e N` vs `e2e 0`: gain from pinned memory (`e2e 1`) and possibly from overlapping the copies (`e2e 4`); small in absolute terms, since input and output are only 1 MB each.
- `graph N`: lower launch overhead; more relevant after Phase 3, when kernels take ~6 us and launch cost is no longer negligible.

Summary and conclusion:
For this pipeline and these sizes, batch slicing over CUDA streams does not speed up the computation: the v1 kernels are limited by per-thread sequential work (LayerNorm, SoftMax, Attention) or by memory bandwidth (GELU, Residual), and neither limit changes by splitting the rows across streams. The real fix for the idle SMs is in the kernels themselves (Phase 3: e.g. LayerNorm/SoftMax v2 went from ~8% to 44-76% occupancy and became 7.5-11.4x faster). Streams remain useful for overlapping transfers with computation, and CUDA Graphs for reducing the launch overhead of the many short kernels.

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

#### Using Concurrent Grids — Why It Was Ruled Out Here
---
- **Why not inside a single isolated kernel:** Concurrent grids (Lecture 10-12, slide 77) is meant for launching *different functions* or *independent workloads* into different streams when no single grid saturates the GPU. Splitting one isolated kernel's input into $K$ sub-grids on $K$ streams keeps the total number of thread blocks identical ($K \times (G/K) = G$), so it cannot increase GPU occupancy—it only adds $K\times$ launch overhead and fork/join synchronization cost.
- **Alignment with Phase 2 (Streams) findings:** As shown in the Phase 2 analysis above, even at the pipeline level (`block_forward.cu` `streams` mode), this transformer block is a **linear chain of dependent ops**, so batch slicing across streams does not expose extra total parallelism (at best it can only overlap different stages if slices drift out of lockstep, while shrinking each GEMM/kernel grid and adding launch overhead).
- **Where streams & concurrency DO pay off for this pipeline:**
  1. **Overlapping host<->device transfers with compute** (`block_forward e2e` with pinned memory + `cudaMemcpyAsync`), where DMA copy engines run concurrently with SM compute.
  2. **Reducing launch overhead with CUDA Graphs** (`block_forward graph`), which becomes especially relevant once Phase 3 shrinks kernels to ~6 us.
  3. **Pipeline-level structural optimizations** (kernel fusion such as Residual + LayerNorm, removing the `cudaMemcpy2D` QKV split copies, and buffer reuse) rather than splitting grids across streams.


#### Optimizing the Pipeline
---
Using the best kernels let's optimize the block forward pipeline.
Current Status: Everything is due.