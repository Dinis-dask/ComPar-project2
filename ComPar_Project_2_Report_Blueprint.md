# ComPar Project 2 — Distilled Report Blueprint (4 + 1 Pages)

> **Purpose:** Lean, high-signal bridge between the full technical notes ([ComPar Project 2 Notes.md](file:///c:/Users/joaof/Documents/NOVA_FCT/Mestrado_1/ComPar/ComPar-project2/ComPar%20Project%202%20Notes.md)) and the final **4-page LaTeX report (+1 page bibliography, acknowledgements, individual contributions, comments)**. Every number below is verified, internally consistent, and mapped to a specific section, table, or figure.

---

## 0. Core Storyline & Page Budget

### Unifying Performance Engineering Narrative
1. **Double Amdahl's Law Bottleneck Inversion:** On the single-threaded CPU (`268.04 ms`), the 4 naive GEMMs take ~93% of runtime. Porting to GPU + cuBLAS (**Preset 1**, `1.118 ms`, **239.7x**) flips the bottleneck so the 6 naive custom CUDA kernels consume **90.1%** of GPU compute time (**Attention v1 alone: 80.3%**). After Phase 3 kernel optimizations (**Preset 7**, `0.220 ms`, **1,219.5x vs CPU**), the 6 custom kernels shrink **14.25x** (`1525.3 -> 107.1 us`) and the bottleneck flips *back* to the 4 provided FP32 cuBLAS GEMMs (**61.0%**), with Attention v3 at **27.1%** and the remaining 5 custom kernels at just **11.9%** combined.
2. **Profiling-Driven Decisions (Positive *and* Negative Results):** Every optimization is evaluated against both locked-clock Nsight Compute counters and live CUDA-event timings. Negative/flat results — block-size sweeps, Attention v2 (KV tiling alone: **-21% slower**), Softmax v3 (online normalizer: **flat**), Residual v2 (`float4`: **flat** wall-clock), and multi-stream batch slicing (`streams N > 1`: **up to 3.1x slower**) — are diagnosed quantitatively rather than hidden, while the true pipeline levers — **Attention v3 (`18.4x`)**, **LayerNorm v2 (`11.4x`)**, **zero-copy `qkv_direct` (`1.07x`)**, **CUDA Graph `graph 1` (`1.08x`, `0.2035 ms`, `1,317x vs CPU`)**, and **pinned async transfers `e2e 1` (`1.44x` E2E)** — are isolated cleanly.

### 4 + 1 Page Allocation Map

| Page | Sections | Est. Space | Visuals (Tables / Figures) |
|---|---|---:|---|
| **Page 1** | Title + Abstract; **Sec 1.** Setup, Workload & Methodology; **Sec 2.** Phase 1 Baseline & Bottleneck Diagnosis | 1.0 p | Inline setup summary; **Table 1** (3-way Master Kernel Table starts top of P2 or bottom of P1) |
| **Page 2** | **Sec 3.** Phase 3 Kernel Optimizations (LayerNorm/Softmax v2–v3, Attention v2–v3, GELU/Residual v2) | 1.0 p | **Table 1** (Master 3-Way Kernel Comparison); **Fig. 1** (Per-Kernel Speedup & SM/DRAM/Occ Shift) |
| **Page 3** | **Sec 4.** Phase 2 Asynchronous Execution, Streams & CUDA Graphs; start **Sec 5.** Pipeline Integration | 1.0 p | **Table 2** (Phase 2 `block_forward` Scaling); **Fig. 2** (`streams N` vs `graph N` vs `e2e N` on Preset 7) |
| **Page 4** | **Sec 5.** End-to-End Preset Ladder & Bottleneck Inversion; **Sec 6.** Conclusions & Future Work | 1.0 p | **Table 3** (Incremental Preset 1→7 + `graph 1` Ladder); **Fig. 3** (Stacked NCU Stage Breakdown P1 vs P7) |
| **Page 5** | *(Uncounted)* Bibliography, Acknowledgements, Individual Contributions, Comments | ≤ 1.0 p | 4–5 references + contribution split |

---

## 1. Introduction, Workload & Methodology *(~0.65 page)*

### Key Points to Write
- **Objective:** Accelerate forward-pass inference of a single pre-LN, GPT-2-style causal transformer block (`LN1 -> QKV GEMM -> Causal MHA -> Attn-Proj GEMM -> Res1 -> LN2 -> FFN1 GEMM -> GELU -> FFN2 GEMM -> Res2`) in FP32 CUDA. Four dense projections use provided `cublasSgemm`; we implement and optimize **GELU, Residual Addition, LayerNorm, Softmax (standalone), and Causal Multi-Head Attention**, plus the end-to-end pipeline.
- **Model Dimensions:** `B = 8`, `T = 128` (`ROWS = B*T = 1024`), `C = 256`, `NH = 4`, `HS = 64`, `FFN = 4C = 1024` (activation tensors: 1.05 MB for `[ROWS, C]`, 4.19 MB for `[ROWS, FFN]`, 3.15 MB for interleaved QKV).
- **Hardware & Toolchain:**
  - **GPU:** NVIDIA GeForce RTX 5070 (Blackwell GB205, `sm_120`), 48 SMs (6,144 CUDA cores), 48 max warps / 1,536 threads / 65,536 regs / 128 KB unified L1+smem per SM, 48 MB L2, 12 GB GDDR7 (672 GB/s peak).
  - **CPU Baseline:** AMD Ryzen 9 9900X (single-threaded C++, MSVC 19.52 Release `/O2`). CUDA 13.5, Windows 11 (WDDM).
- **Dual Measurement Methodology (crucial to state upfront!):**
  1. **Nsight Compute (`ncu`):** Locked clocks (~2.32 GHz), cold L2 (flushed between replays), serialized launches, compute kernels only — isolates hardware counters (`Occ`, `SM%`, `L1/TEX%`, `L2%`, `DRAM%`). Medians are used where WDDM/profiler outlier launches occur.
  2. **Live CUDA-Event / Host-Clock (`*_test.exe`, `block_forward.exe`):** Unlocked boost clocks, warm 48 MB L2 (matching consecutive pipeline stages), median of 5 warmed runs — captures `cudaMemcpy2D`, WDDM launch overhead, stream concurrency, CUDA Graphs, and PCIe transfers (`e2e`). *Explain briefly:* live wall-clock times can beat NCU kernel sums because unlocked boost clocks + warm L2 hits reduce execution time below cold-L2 locked-clock NCU replays.
- **Correctness Validation (1 concise sentence):** All `26/26` GoogleTest unit tests (including 4-stream and non-multiple-of-4 tail cases) and all 7 `block_forward` presets (`gpu`/`streams`/`e2e`/`graph`) pass against the CPU oracle (`max abs diff <= 1.43e-06` per kernel, `<= 9.06e-06` end-to-end vs `tol = 2e-2`).

---

## 2. Phase 1 — Baseline CUDA Implementations & Bottleneck Diagnosis *(~0.45 page)*

### Key Points to Write
- **Baseline (`v1`) Mappings:**
  - *Element-wise:* GELU & Residual use 1 thread/scalar (`4096 x 256` for `N = 1M`, `14.22` waves/SM, `74–81%` occupancy).
  - *Row/Query-wise:* LayerNorm (`8 x 128`), Softmax (`32 x 128`), and Attention (`32 x 128`) use 1 thread per row or query.
- **Root Bottlenecks Exposed by `ncu`:**
  1. **Severe under-utilization** in LayerNorm (`8` blocks → 40/48 SMs idle, `8.3%` occ), Softmax (`32` blocks, `8.2%` occ), and Attention (`32` blocks, `5.6%` occ, `4.2%` SM).
  2. **Uncoalesced strided accesses & redundant passes:** Adjacent threads stride by `C` floats (1,024 B / 512 B), saturating L1 (`84.4%` LN, `82.9%` Softmax); LayerNorm reads `x` 3x, Softmax performs 5 global/cache accesses per element, and Attention spills `scores[256]` (1 KB/thread) to local memory while read-modify-writing `out[t]` `t+1` times with causal warp divergence.
- **Block-Size Sweep (Why Tuning Alone Failed):** On RTX 5070, 100% theoretical occupancy requires block sizes dividing 1,536 threads/SM (`64, 96, 128, 192, 256, 384, 512`). Testing finer blocks before algorithm redesign confirmed block-size tuning cannot fix the root bottlenecks: Attention v1 (`128 -> 96` threads) *worsened* achieved occupancy (`5.60% -> 4.33%`), while Residual (`80.8% -> 81.9%`) and GELU (`74.0% -> 73.9%`) barely moved (`256 -> 128`). Thus, reduction/attention kernels require **finer parallelization granularity** (warp-per-row/query + tiling), while element-wise kernels require **higher per-thread memory efficiency** (`float4`).

---

## 3. Phase 3 — Kernel-Level Optimizations & Three-Way Comparison *(~1.1 pages)*

### Table 1 (LaTeX-Ready): Three-Way Per-Kernel Comparison (CPU vs. CUDA v1 vs. Optimized CUDA)

| Kernel (Shape) | CPU [us] | v1 NCU / Live [us] | Opt NCU / Live [us] | Opt vs v1 (NCU / Live) | Opt vs CPU (NCU / Live) | v1 → Opt Key Metric Shift (NCU) |
|---|---:|---:|---:|---:|---:|---|
| **LayerNorm** (`1024×256`) | 214.0 | 69.95 / 55.8 | **v2: 6.16** / 9.1 | **11.4x** / 6.1x | **34.7x** / 23.5x | Occ `8.3→44.2%`, L1 `84→18%`, DRAM `3→28%` |
| **Softmax** (`4096×128`) | 774.0 | 45.66 / 37.6 | **v2: 6.08** / 7.5 | **7.5x** / 5.0x | **127.3x** / 103.2x | Occ `8.2→76.0%`, L1 `83→42%`, DRAM `10→54%` |
| **Attention** (`8×128×4×64`) | 7,076.5 | 1358.9 / 837.2 | **v3: 73.73** / **60.7** | **18.4x** / **13.8x** | **96.0x** / **116.6x** | Occ `5.6→70.2%`, SM `4→75%`, L2 `26→10%` |
| **GELU** (`1,048,576`) | 10,405.8 | 11.26 / 12.0 | **v2: 9.02** / **8.5** | **1.25x** / **1.41x** | **1,154x** / **1,224x** | DRAM `60.7→74.9%`, SM `25.6→23.0%` |
| **Residual** (`1,048,576`) | 144.1 | 15.46 / 8.6 | **v2: 15.65** / 8.6 | 0.99x / 1.00x | 9.2x / 16.8x | DRAM `83.6→84.1%`, SM `19.3→5.8%` (-3.3x) |

*(Footnote: NCU durations are medians; live timings are 5-run warmed medians where sub-10 us kernels include ~1–3 us WDDM jitter. Intermediate versions: Softmax v3 = `6.05 us` NCU [flat]; Attention v2 = `1420.0 us` NCU / `1049.7 us` live [regression].)*

### Concise Sub-Analyses (One Tight Paragraph Each)
1. **LayerNorm (`v2`, 11.4x) & Softmax (`v2`, 7.5x; `v3`, flat):**
   - **Design (`v2`):** Map 1 warp (32 lanes) per row, 8 warps/block (`256` threads) → grids expand to `128` (LN) and `512` (Softmax) blocks. Lane `l` handles `l, l+32, ...` (coalesced 128 B loads/stores), caching `C/32` floats in registers (`8` LN, `4` Softmax) for **1 global read + 1 write** with zero spilling. Reductions use butterfly `__shfl_xor_sync` (no shared memory, no `__syncthreads()`).
   - **Result & Roofline Insight:** L1 thrashing collapses (`84% -> 18%` LN; `83% -> 42%` Softmax) and DRAM becomes the limiting resource. Softmax v2 achieves `685 GB/s` logical bandwidth (>672 GB/s DRAM peak) because the 48 MB L2 absorbs the 2.1 MB output writes while DRAM serves the cold read. LayerNorm v2 caps at `44.2%` occ (`27.6%` DRAM) because `1024` rows expose only `1024/2304 = 0.44` waves/SM across 48 SMs (uneven 2 vs 3 blocks/SM).
   - **Why Softmax `v3` (Online Normalizer) Was Flat (`6.12 -> 6.10 us`):** Merging max+sum into one shuffle pass adds extra `expf` calls (`10` vs `4` per lane, raising SM throughput `31.1% -> 38.7%`) without saving any global reads — because `v2` *already* kept the 128-element row in registers. Online normalization pays off only when $C$ exceeds register capacity (e.g., vocabulary Softmax or Attention score matrices).
2. **Causal Multi-Head Attention (`v2` → regression; `v3` → 18.4x NCU / 13.8x live):**
   - **Why `v2` (KV Shared-Memory Tiling Alone) Regressed (`1358.9 -> 1420.0 us` NCU, `837.2 -> 1049.7 us` live):** Keeping 1 thread/query with `64 x 64` grid and `8.19 KB` `s_tile` did cut L2 throughput (`26.4% -> 23.9%`), proving K/V reuse works. However, at `B=8, T=128`, K and V are only 1 MB each and already fit in the 48 MB L2, so tiling could not overcome `5.8%` occupancy, uncoalesced `Q`/`out`, and `scores[256]` local-memory spills — while adding `__syncthreads()` barriers and a 64-block/48-SM tail.
   - **Why `v3` (KV Tiling + Warp-per-Query + FlashAttention-Style Online Softmax) Succeeded (`73.73 us` NCU, `60.7 us` live):** Mapping 1 warp/query (`8` warps/block → `512 x 256`, `2.13` waves/SM) with `Q`/`O` in registers (`40` regs/thread), `16.38 KB` bank-conflict-free `s_K`/`s_V` tiles (`BKV = 32 == WARP_SIZE`), warp-shuffle dot products (eliminating causal divergence), and per-tile parallel `expf` online softmax (eliminating `scores[MAX_T]` spills and the `MAX_T` cap) fixes every bottleneck simultaneously: occupancy jumps **`5.6% -> 70.2%`**, SM compute **`4.2% -> 74.5%`** (17.7x), L2 drops **2.7x** (`26.4% -> 9.8%`), and L1/shared-memory reaches **`92.4%`**.
3. **GELU (`v2`, 1.25x–1.41x) & Residual Addition (`v2`, 1.00x wall-clock, -3.3x SM overhead):**
   - **Design:** 128-bit `float4` loads/stores (`LDG.E.128`/`STG.E.128`, `__restrict__`, 16 B alignment check + tail handling) cut threads and memory instructions 4x (`4096 -> 1024` blocks, `3.56` waves/SM) with zero occupancy loss (`100%` theoretical at 32–40 regs/thread).
   - **Why GELU Improved (`11.26 -> 9.02 us` NCU; `12.0 -> 8.5 us` live):** v1 only reached `60.7%` DRAM due to per-thread `tanhf` latency; 4-way ILP + `float4` lifted DRAM to `74.9%` (+14.1 pp).
   - **Why Residual Stayed Flat (`15.46 -> 15.65 us` NCU; `8.6 -> 8.6 us` warmed live):** v1 was *already* saturated at the physical memory ceiling (`83.6%` cold DRAM; `~1.46 TB/s` warm L2). Vectorization still slashed SM instruction overhead **3.3x** (`19.3% -> 5.8%`), confirming a textbook roofline ceiling — and inside `block_forward` (`N = 262K`), `float4` drops the grid below 1 wave (`256 x 256`, `0.89` waves/SM), reinforcing that Residual needs **fusion**, not micro-tuning.

---

## 4. Phase 2 — Asynchronous Execution, CUDA Streams & CUDA Graphs *(~0.75 page)*

### Implementation Summary
- Added `cudaStream_t` overloads for all 5 launchers; implemented `block_forward` modes: `streams N` (batch split into `N` slices across `cudaStreamNonBlocking` streams, 1 cuBLAS handle/stream, event fork/join), `e2e N` (host-clock timing including 1.05 MB H2D + 1.05 MB D2H; `N=0` pageable sync vs `N>=1` `cudaMallocHost` pinned + `cudaMemcpyAsync` breadth-first), and `graph N` (`cudaStreamBeginCapture` + `cudaGraphLaunch`).

### Table 2 (LaTeX-Ready): `block_forward` Phase 2 Scaling (Preset 1 vs. Preset 7)

| Mode | Preset 1 (All v1) [ms] | vs Base | Preset 7 (Best + `qkv_direct`) [ms] | vs Base |
|---|---:|---|---:|---|
| `gpu` (default stream) | 1.1182 | 1.00x | 0.2198 | 1.00x |
| `streams 2` / `4` / `8` | 1.2305 / 1.3602 / 1.4362 | 1.10x – 1.28x slower | 0.2334 / 0.3614 / 0.6857 | 1.06x – 3.12x slower |
| `e2e 0` (sync, pageable) | 1.3860 | 1.00x (e2e base) | 0.4939 | 1.00x (e2e base) |
| **`e2e 1` (pinned, 1 stream)** | **1.2484** | **1.11x faster** | **0.3430** | **1.44x faster** |
| `e2e 2` / `4` / `8` (pinned) | 1.2620 / 2.0991 / 1.8346 | 1.10x faster → 1.51x slower | 0.3689 / 0.5178 / 0.8500 | 1.34x faster → 1.72x slower |
| **`graph 1` (CUDA Graph, 1s)** | 1.1276 | 1.01x (flat) | **0.2035** | **1.08x faster** |
| `graph 2` / `4` / `8` | 2.6942 / 2.9613 / 3.0280 | 2.41x – 2.71x slower* | 0.2215 / 0.2491 / 0.2572 | 1.01x – 1.17x slower |

*\*Preset 1 multi-stream graphs regress due to captured `cudaMemcpy2DAsync` D2D nodes absent in Preset 7.*

### Key Takeaways to Emphasize
1. **Why Batch Slicing Over Streams (`N > 1`) Fails for Compute:** Isolated NCU slice profiles show latency-bound v1 slices take ~1x full duration (`72.6 vs 70.0 us` LN, `1320 vs 1359 us` Attn) while bandwidth-bound slices lose DRAM efficiency (`60.7% -> 38.0%` GELU). Live 4-stream tests prove real concurrency (v1 LN/Attn stay ~1x, not 4x), but hit a **~20 us WDDM launch-overhead floor** on all <10 us kernels (`2.3x–2.7x` slower). In `block_forward`, slicing multiplies launches `10 → 10N` and shrinks GEMM rows (`1024 → 128`), slowing Preset 7 up to **3.12x** at `N = 8`. *(Nuanced exception: standalone Attention v3 speeds up `60.7 -> 46.9 us` (**1.29x**) across 4 streams by overlapping its 32-block wave-3 tail across 20 reps, though this disappears in the full block.)*
2. **Pinned Memory (`e2e 1`) Cuts Transfer Overhead in Half (`1.44x` E2E on Preset 7):** After Phase 3 shrinks compute to `0.22 ms`, pageable 2 MB transfers (`~0.27 ms`) become **55% of E2E latency**. Pinned memory (`cudaMallocHost` + `cudaMemcpyAsync`) removes the driver staging copy, saving **`~151 us`** (`0.4939 -> 0.3430 ms`, **4.04x** over Preset 1 `e2e 0`). At only 1 MB/direction (~60 us each), `N >= 2` adds more launch overhead than overlap recovers.
3. **CUDA Graphs (`graph 1`) Eliminate Dispatch Overhead (`1.08x` on Preset 7 → `0.2035 ms`):** Capturing the 10-kernel DAG reclaims **`16.3 us`** (`~1.6 us/kernel`) of WDDM launch overhead — negligible on slow Preset 1 (<1.5%) but impactful once kernels are optimized. Comparing `graph 8` (`0.257 ms`) vs `streams 8` (`0.686 ms`) isolates dispatch overhead directly (**2.67x** faster replay).

---

## 5. End-to-End Pipeline Integration & Amdahl's Law Analysis *(~0.85 page)*

### Table 3 (LaTeX-Ready): Incremental Preset Progression (`block_forward`, CPU = `268.04 ms`)

| Config (Incremental Change) | Live [ms] | Incr. Speedup | Cumul. vs P1 | vs CPU | NCU Sum [us] | Custom / cuBLAS Share (NCU) |
|---|---:|---:|---:|---:|---:|---|
| CPU Reference | 268.036 | — | — | 1.0x | — | ~7% / ~93% (naive GEMMs) |
| **P1:** Baseline (all v1 + 3×`Memcpy2D`) | 1.1182 | 1.000x | 1.00x | 239.7x | 1,693.2 | 90.1% / 9.9% (`1525 / 168 us`) |
| **P2:** + LayerNorm v2 | 1.0136 | 1.103x | 1.10x | 264.4x | 1,398.6* | 88.0% / 12.0% |
| **P3:** + Attention v2 (KV tiling only) | 1.2277 | **0.826x** | 0.91x | 218.3x | 1,545.8 | 89.1% / 10.9% |
| **P4:** + Attention v3 (full opt) | **0.2370** | **4.28x** *(vs P2)* | **4.72x** | **1,131x** | **275.8** | **39.2% / 60.8%** (`108 / 168 us`) |
| **P5:** + Residual v2 (`float4`) | 0.2367 | 1.001x | 4.72x | 1,132x | 276.6 | 39.4% / 60.6% |
| **P6:** + GELU v2 (`float4` + ILP) | 0.2358 | 1.004x | 4.74x | 1,137x | 274.3 | 38.9% / 61.1% |
| **P7:** + `qkv_direct` (no QKV split) | **0.2198** | **1.073x** | **5.09x** | **1,220x** | 274.7** | **39.0% / 61.0%** (`107 / 168 us`) |
| **P7 + `graph 1`:** + CUDA Graph | **0.2035** | **1.080x** | **5.49x** | **1,317x** | — | Same kernels; `-16.3 us` dispatch |

*(Footnotes: \*P2 NCU includes Attention v1 recompile with `ld` parameter; live column uses the same binary for apples-to-apples `-104.6 us`. \*\*`ncu` excludes `cudaMemcpy2D`, so `qkv_direct`'s `-16.0 us` appears in live timing. End-to-end with PCIe transfers: **P7 `e2e 1` = `0.3430 ms`**, **4.04x** vs P1 `e2e 0`, **781x** vs CPU.)*

### Key Pipeline Points
- **Zero-Copy `qkv_direct` (Preset 7, `-16.0 us`, 3rd largest GPU win):** Reading Q, K, V directly from interleaved `[ROWS, 3*C]` with row stride `ld = 3*C = 768` floats (`3072 B`, 128-byte aligned) removes three `cudaMemcpy2D` calls (6 MB D2D traffic) with **zero kernel penalty** (`73.79 -> 74.43 us` NCU, 100% coalesced 64-float head loads). Even inside a CUDA Graph, P7 beats P6 by `6.9 us`.
- **Per-Stage NCU Transformation (P1 → P7):** LN1+LN2 (`141.3 -> 12.5 us`, **11.3x**), Attention (`1360.2 -> 74.4 us`, **18.3x**), GELU (`12.8 -> 8.9 us`, **1.43x**), Res1+Res2 (`11.1 -> 11.2 us`, **0.99x**). Total custom kernel time drops **14.25x** (`1525.3 -> 107.1 us`), shifting total NCU time **6.16x** (`1693.2 -> 274.7 us`).
- **Final Bottleneck Profile:** 4 provided cuBLAS FP32 GEMMs = **61.0%** (`167.6 us`: FFN2 `57.9`, FFN1 `50.2`, QKV `36.3`, Attn-Proj `23.2 us`); Attention v3 = **27.1%** (`74.4 us`); other 5 custom kernels combined = **11.9%** (`32.6 us`).

---

## 6. Conclusions & Future Work *(~0.35 page)*

- **Summary:** Systematic profiling-driven optimization accelerated the transformer block **5.49x** over the naive CUDA baseline (`1.118 -> 0.2035 ms`, **1,317x** over CPU) device-only and **4.04x** end-to-end with transfers (`1.386 -> 0.343 ms`, **781x** over CPU), with custom kernel compute sped up **14.25x**.
- **Next High-Leverage Optimizations:**
  1. **Kernel Fusion:** Fuse `Residual + LayerNorm` and `FFN1 GEMM + GELU` (`cublasLt` epilogue) to remove 2–3 launches and ~5 MB of intermediate global/L2 round-trips.
  2. **Scratch Buffer Reuse:** Drop unused `b.q`/`b.k`/`b.v` allocations under `qkv_direct` and alias non-overlapping activations.
  3. **FP16/BF16 + Tensor Cores:** Now that FP32 SIMT cuBLAS GEMMs (`61%`) and compute/smem-bound Attention v3 (`27%`, `74.5%` SM / `92.4%` L1/smem) dominate, Tensor Cores (`cublasGemmEx` + WMMA/FlashAttention-2 register tiling) are required for the next multi-x leap.

---

## 7. Recommended Figures (Exact Data Ready to Plot)

1. **Figure 1 (Page 2) — Per-Kernel NCU Speedup & Architectural Shift (`v1` vs. Best Opt):**
   - *Panel A (Bar chart, log or linear speedup vs v1):* Attention `18.4x`, LayerNorm `11.4x`, Softmax `7.5x`, GELU `1.25x`, Residual `0.99x` (annotate Attention v2 `0.96x`, Softmax v3 `1.00x`).
   - *Panel B (Grouped bars, % of peak for Attention / LN / Softmax / GELU / Residual):*
     - Achieved Occ: `5.6→70.2`, `8.3→44.2`, `8.2→76.0`, `74.0→75.4`, `80.8→81.2`
     - SM Throughput: `4.2→74.5`, `1.3→13.1`, `3.8→31.1`, `25.6→23.0`, `19.3→5.8`
     - DRAM Throughput: `0.7→7.1`, `3.3→27.6`, `9.8→53.8`, `60.7→74.9`, `83.6→84.1`
2. **Figure 2 (Page 3) — Phase 2 Stream, Graph & E2E Scaling on Preset 7 (`ms` vs. `N ∈ {1, 2, 4, 8}`):**
   - `streams N`: `[0.2208, 0.2334, 0.3614, 0.6857]` (dashed baseline `gpu = 0.2198`)
   - `graph N`: `[0.2035, 0.2215, 0.2491, 0.2572]` (clearly highlights `2.67x` gap vs `streams 8` and `0.2035` optimum at `N=1`)
   - `e2e N` (pinned): `[0.3430, 0.3689, 0.5178, 0.8500]` (dashed baseline `e2e 0 pageable = 0.4939`)
3. **Figure 3 (Page 4) — Pipeline Progression & Bottleneck Inversion (Stacked Bar, NCU Median `us` + Live `ms` Line):**
   - Stacked NCU bars for **P1** (`1693 us`: Attn `1360`, LN `141`, GELU+Res `24`, cuBLAS `168`) vs **P2** (`1399 us`) vs **P3** (`1546 us`) vs **P4** (`276 us`) vs **P7** (`275 us`: Attn `74`, LN `13`, GELU+Res `20`, cuBLAS `168`).
   - Overlay or paired bar showing live CUDA-event progression: `P1 1.118 -> P2 1.014 -> P3 1.228 -> P4 0.237 -> P7 0.220 -> P7+graph1 0.204 ms`.

---

## 8. Decluttering Guide: What to Cut vs. Keep for the 4-Page Limit

| Cut from the Report (Keep in Full Notes Only) | Keep in the 4-Page Report |
|---|---|
| Full textbook formulas/definitions for GPT-2 training, token/pos embeddings, and basic Softmax/LN/GELU equations | 1-line operation pipeline diagram + reference parameters `(B, T, C, NH, HS, FFN)` |
| Full table of all divisors/non-divisors of 1,536 threads/SM (`144..1152`) | 2-sentence summary of the `b576`/`b768` block-size sweep results |
| Separate full NCU tables for *every* kernel + full 10-row P1 vs P7 table + full isolated slice NCU table | **3 compact tables only:** Master 3-Way Kernel Table (Table 1), Phase 2 Scaling (Table 2), Preset 1→7+graph Ladder (Table 3), plus **3 figures** |
| Per-launch outlier IDs (`launch #37`, `pass #5`, etc.) and recompile forensics | One concise methodological footnote noting medians are used due to occasional WDDM outliers and `ncu` excludes `cudaMemcpy2D` |
| Long per-kernel `Next Steps` lists | One unified, prioritized Future Work paragraph at the end of Section 6 |

---

## 9. Page 5 Checklist (Separate Uncounted Page per PDF Section 4)

- **Bibliography:**
  1. Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), OpenAI, 2019.
  2. Milakov & Gimelshein, *Online normalizer calculation for softmax*, arXiv:1805.02867, 2018.
  3. Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS 2022.
  4. NVIDIA, *Using CUDA Warp-Level Primitives* & *CUDA C++ Best Practices Guide*.
  5. Course lecture slides (*Computação Paralela* Lectures 10–12).
- **Acknowledgements:** Course staff, starter-kit authors, tools used.
- **Individual Contributions:** Explicit per-member breakdown of Phase 1, Phase 2, Phase 3, profiling, and report writing (directly determines the `0.5S` individual grade component!).
- **Comments:** Brief reflection on hardware differences (RTX 5070 + Nsight Compute on Windows WDDM vs cluster GPU + `nvprof`, and absence of `nsys`).
