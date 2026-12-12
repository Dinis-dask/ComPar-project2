# ComPar Project 2 — Distilled Report Blueprint (4 + 1 Pages)

> **Purpose:** Lean, high-signal bridge between the full technical notes ([ComPar Project 2 Notes.md](file:///c:/Users/joaof/Documents/NOVA_FCT/Mestrado_1/ComPar/ComPar-project2/ComPar%20Project%202%20Notes.md)) and the final **4-page LaTeX report (+1 page bibliography, acknowledgements, individual contributions, comments)**. Every number below is verified, internally consistent, and mapped to a specific section, table, or figure.

---

## 0. Core Storyline & Page Budget

### Unifying Performance Engineering Narrative
1. **Double Amdahl's Law Bottleneck Inversion:** On the single-threaded CPU (`268.04 ms`), the 4 naive GEMMs take ~93% of runtime. Porting to GPU + cuBLAS (**Preset 1**, `1.118 ms`, **239.7x**) flips the bottleneck so the 6 naive custom CUDA kernels consume **88.2%** of warm-L2 GPU compute time (**Attention v1 alone: 77.5%**, Nsight Systems). After Phase 3 kernel optimizations (**Preset 7**, `0.220 ms`, **1,220x vs CPU**), the 6 custom kernels shrink **14.03x** (`951.1 → 67.8 us`) and the bottleneck flips *back* to the 4 provided FP32 cuBLAS GEMMs (**65.0%**), with Attention v3 at **29.6%** and the remaining 5 custom kernels at just **5.4%** (`10.4 us`) combined.
2. **Profiling-Driven Decisions with Zero-Overlap Tooling:** Nsight Compute (`ncu`) owns **per-kernel hardware microarchitecture** (occupancy, SM/L1/L2/DRAM %, registers, spills), Nsight Systems (`nsys`) owns **system-wide warm-L2 timelines** (pipeline stage shares, `cudaMemcpy2D` D2D cost, stream concurrency, cuBLAS split-K behavior, PCIe copy-engine bandwidth, and inter-kernel dispatch gaps), and unprofiled live timings provide clean wall-clock speedups. Negative, flat, and ceiling-limited results — block-size sweeps (`1.00–1.01x` on GELU/Residual; modest `1.07–1.26x` L1-relief at lower `4.3–6.1%` occupancy on LN/Softmax/Attention), Attention v2 (KV tiling alone: **-21% slower**), Softmax v3 (online normalizer: **flat**), Residual v2 (`float4`: **flat** wall-clock), and multi-stream batch slicing (`streams N > 1`: **up to 3.12x slower**, proven by `nsys` to trigger 52-kernel cuBLAS split-K inflation + `1.01x` host-starved concurrency) — are diagnosed quantitatively rather than hidden, while the true pipeline levers — **Attention v3 (`18.4x` NCU / `14.6x` warm-L2)**, **LayerNorm v2 (`11.4x` NCU / `25.0x` warm-L2)**, **zero-copy `qkv_direct` (`1.073x`, `14.1 → 1.9 us` QKV gap)**, **CUDA Graph `graph 1` (`1.080x`, `0.2035 ms`, `1,317x vs CPU`, `0.16 us` gaps, `96%` active)**, and **pinned async transfers `e2e 1` (`1.44x` E2E, `36–38 GB/s` DMA)** — are isolated cleanly.

### 4 + 1 Page Allocation Map

| Page | Sections | Est. Space | Visuals (Tables / Figures) |
|---|---|---:|---|
| **Page 1** | Title + Abstract; **Sec 1.** Setup, Workload & Methodology; **Sec 2.** Phase 1 Baseline & Bottleneck Diagnosis | 1.0 p | Inline setup summary; **Table 1** (3-way Master Kernel Table starts top of P2 or bottom of P1) |
| **Page 2** | **Sec 3.** Phase 3 Kernel Optimizations (LayerNorm/Softmax v2–v3, Attention v2–v3, GELU/Residual v2) | 1.0 p | **Table 1** (Master 3-Way Kernel Comparison); **Fig. 1** (Per-Kernel Speedup & SM/DRAM/Occ Shift) |
| **Page 3** | **Sec 4.** Phase 2 Asynchronous Execution, Streams & CUDA Graphs; start **Sec 5.** Pipeline Integration | 1.0 p | **Table 2** (Phase 2 `block_forward` Scaling); **Fig. 2** (`streams N` vs `graph N` vs `e2e N` on Preset 7) |
| **Page 4** | **Sec 5.** End-to-End Preset Ladder & Bottleneck Inversion; **Sec 6.** Conclusions & Future Work | 1.0 p | **Table 3** (Incremental Preset 1→7 + `graph 1` Ladder); **Fig. 3** (Warm-L2 `nsys` Breakdown + Live Ladder) |
| **Page 5** | *(Uncounted)* Bibliography, Acknowledgements, Individual Contributions, Comments | ≤ 1.0 p | 4–5 references + contribution split |

---

## 1. Introduction, Workload & Methodology *(~0.65 page)*

### Key Points to Write
- **Objective:** Accelerate forward-pass inference of a single pre-LN, GPT-2-style causal transformer block (`LN1 -> QKV GEMM -> Causal MHA -> Attn-Proj GEMM -> Res1 -> LN2 -> FFN1 GEMM -> GELU -> FFN2 GEMM -> Res2`) in FP32 CUDA. Four dense projections use provided `cublasSgemm`; we implement and optimize **GELU, Residual Addition, LayerNorm, Softmax (standalone), and Causal Multi-Head Attention**, plus the end-to-end pipeline.
- **Model Dimensions:** `B = 8`, `T = 128` (`ROWS = B*T = 1024`), `C = 256`, `NH = 4`, `HS = 64`, `FFN = 4C = 1024` (activation tensors: 1.05 MB for `[ROWS, C]`, 4.19 MB for `[ROWS, FFN]`, 3.15 MB for interleaved QKV).
- **Hardware & Toolchain:**
  - **GPU:** NVIDIA GeForce RTX 5070 (Blackwell GB205, `sm_120`), 48 SMs (6,144 CUDA cores), 48 max warps / 1,536 threads / 65,536 regs / 128 KB unified L1+smem per SM, 48 MB L2, 12 GB GDDR7 (672 GB/s peak).
  - **CPU Baseline:** AMD Ryzen 9 9900X (single-threaded C++, MSVC 19.52 Release `/O2`). CUDA 13.5, Windows 11 (WDDM).
- **Three-Regime Non-Overlapping Measurement Methodology (crucial to state upfront!):**
  1. **Nsight Compute (`ncu`) — Per-Kernel Hardware Microarchitecture (Phase 1 & 3):** Locked clocks (~2.32 GHz), cold L2 (flushed between replays), serialized launches — isolates hardware counters (`Occ`, `SM%`, `L1/TEX%`, `L2%`, `DRAM%`, registers, spills). Medians handle rare WDDM outliers.
  2. **Nsight Systems (`nsys`, `--trace=cuda,cublas`, `--cuda-graph-trace=node`) — System-Wide Timeline (Phase 2 & Final Pipeline):** Unlocked boost clocks, warm 48 MB L2 — measures warm-L2 stage durations, `cudaMemcpy2D` D2D cost, inter-kernel idle gaps, stream concurrency, cuBLAS split-K launches, host API submission overhead, and PCIe copy-engine H2D/D2H bandwidth.
  3. **Live Unprofiled CUDA-Event / Host-Clock (`*_test.exe`, `block_forward.exe`):** Zero-CUPTI-overhead wall-clock timings (median of 5 warmed runs) for canonical speedups across all 7 presets and `N`-stream sweeps.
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
- **Block-Size Sweep Across All 5 Kernels (Why Tuning Alone Is Insufficient):** On RTX 5070, 100% theoretical occupancy requires block sizes dividing 1,536 threads/SM (`64, 96, 128, 192, 256, 384, 512`). Testing finer blocks before algorithm redesign exposed two distinct behaviors:
  1. **Element-wise (`256 → 128`, `b576`):** Both GELU (`74.0% → 73.8%` occ, `11.26 → 11.17 us`, `1.01x`) and Residual (`80.8% → 81.5%` occ, `15.46 → 15.49 us`, `1.00x`) stayed completely flat (same `14.22` waves/SM).
  2. **Row/query-wise (`128 → 96`, `b768`):** Because grids stayed `< 48` SMs (`8 → 11` LN; `32 → 43` Softmax/Attention), shrinking from 4 to 3 warps/block *lowered* per-SM occupancy (`8.32% → 6.05%` LN, `8.25% → 6.07%` Softmax, `5.60% → 4.32%` Attention), yet spreading work across 34–38% more SMs relieved per-SM L1 contention (`L1: 84→76%` LN, `83→78%` Softmax, `54→45%` Attention) for a modest **`1.23x` LN (`69.95 → 56.93 us`), `1.26x` Softmax (`45.66 → 36.26 us`), and `1.07x` Attention (`1358.9 → 1270.0 us`)** speedup. Still leaving `5–37` SMs idle and uncoalesced reads intact, block tuning is dwarfed by Phase 3 granularity redesigns (`7.5x–18.4x`).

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

### Key Takeaways to Emphasize (Directly Proven by Nsight Systems)
1. **Why Multi-Stream Compute Slicing (`streams N > 1`) Fails:** Live 4-stream standalone tests prove concurrency (v1 LN/Attn stay ~1x) but hit a **~20 us WDDM launch floor** on all <10 us kernels (`2.3x–2.7x` slower; lone exception: standalone Attention v3 `60.7 → 46.9 us`, `1.29x` via 32-block wave-3 tail overlap). Inside `block_forward`, **Nsight Systems (`streams 4` vs `graph 4`)** reveals two compounding penalties: (i) shrinking GEMM rows (`1024 → 256`) forces cuBLAS onto CUTLASS split-K + 12 extra `splitKreduce_kernel` launches, inflating launches **10 → 52/pass** (`5.2x`) and total GPU kernel work **1.79x** (`194.2 → 347.7 us/pass`); (ii) submitting 72 API calls/pass (`613.3 us/pass` host span) starves the GPU (`43.3%` idle), collapsing kernel concurrency to **`1.01x`**. Capturing the same 52-kernel DAG in `graph 4` removes host starvation and unlocks **`2.64x` true hardware concurrency** (`86.9%` GPU active), yet `graph 1` still wins due to split-K work inflation and 4-slice SM/cache contention (`Attention v3`: `23.4 → 37.0 us/slice`).
2. **Pinned Memory (`e2e 1`) Halves Transfer Overhead (`1.44x` E2E on Preset 7):** Nsight Systems shows pageable `e2e 0` achieves `34.0 / 34.9 us` (`30.8 / 30.0 GB/s`) on the copy engine, **but** synchronous `cudaMemcpy` blocks the host for **`397.7 us/pass`**, creating a **`308.4 us` inter-pass GPU idle gap** (`51.4%` active). Pinned `cudaMallocHost` + `cudaMemcpyAsync` (`e2e 1`) lifts DMA bandwidth ~20% (`28.9 / 27.8 us` at **`36.3 / 37.8 GB/s`**) and cuts host copy API time to **`20.2 us/pass`**, more than halving the idle gap (`140.6 us`, `65.9%` active) and saving **`~151 us`** live (`0.4939 → 0.3430 ms`, **4.04x** vs P1 `e2e 0`). In `e2e 4`, 4× 256 KB copies yield only **`1.0%` (`0.62 us/pass`) copy-compute overlap** while 52 kernels + 8 copies/pass collapse GPU active time to `24.1%`.
3. **CUDA Graphs (`graph 1`) Collapse Dispatch Gaps (`1.080x` on Preset 7 → `0.2035 ms`):** Nsight Systems (`--cuda-graph-trace=node`) shows all **7 non-memset inter-kernel gaps collapsing from `1.6–2.9 us` down to `0.16 us`** (12–17x), cutting total within-pass gaps **`23.18 → 8.42 us`** (`-14.8 us`, leaving only two `3.6–3.7 us` cuBLAS split-K `cudaMemsetAsync` gaps), lifting GPU active time **`86.0% → 96.0%`**, and cutting host submission **4.45x** (`192.3 → 43.2 us/pass`, `14 → 1` call). On slow Preset 1 (`1.12 ms`), `~16 us` is noise (<1.5%). Comparing `graph 8` (`0.257 ms`) vs `streams 8` (`0.686 ms`) isolates dispatch overhead directly (**2.67x** faster replay).

---

## 5. End-to-End Pipeline Integration & Amdahl's Law Analysis *(~0.85 page)*

### Table 3 (LaTeX-Ready): Incremental Preset Progression (`block_forward`, CPU = `268.04 ms`)

| Config (Incremental Change) | Live [ms] | Incr. Speedup | Cumul. vs P1 | vs CPU | `nsys` Warm-L2 Span [us] | Custom / cuBLAS Share |
|---|---:|---:|---:|---:|---:|---|
| CPU Reference | 268.036 | — | — | 1.0x | — | ~7% / ~93% (naive GEMMs) |
| **P1:** Baseline (all v1 + 3×`Memcpy2D`) | 1.1182 | 1.000x | 1.00x | 239.7x | `1,117.0` (`1,079` kern + `35` D2D/gap) | **88.2% / 11.8%** (`nsys`) |
| **P2:** + LayerNorm v2 | 1.0136 | 1.103x | 1.10x | 264.4x | *(NCU: LN `-129 us`, 11.3x)* | 88.0% / 12.0% (`ncu`) |
| **P3:** + Attention v2 (KV tiling only) | 1.2277 | **0.826x** | 0.91x | 218.3x | *(NCU: Attn `+147 us`, 5.8% occ)* | 89.1% / 10.9% (`ncu`) |
| **P4:** + Attention v3 (full opt) | **0.2370** | **4.28x** *(vs P2)* | **4.72x** | **1,131x** | *(NCU: Attn `1343→73 us`, 70% occ)* | 39.2% / 60.8% (`ncu`) |
| **P5:** + Residual v2 (`float4`) | 0.2367 | 1.001x | 4.72x | 1,132x | *(NCU: `0.89` waves/SM, SM `-3.3x`)* | 39.4% / 60.6% (`ncu`) |
| **P6:** + GELU v2 (`float4` + ILP) | 0.2358 | 1.004x | 4.74x | 1,137x | `228.6` (`193` kern + `36` D2D/gap) | **34.9% / 65.1%** (`nsys`) |
| **P7:** + `qkv_direct` (no QKV split) | **0.2198** | **1.073x** | **5.09x** | **1,220x** | **`216.3`** (`194` kern + `23` gap) | **35.0% / 65.0%** (`nsys`) |
| **P7 + `graph 1`:** + CUDA Graph | **0.2035** | **1.080x** | **5.49x** | **1,317x** | **`201.2`** (`192` kern + **`8.4`** gap) | **34.8% / 65.2%** (`nsys`) |

*(Footnotes: Live times are 5-run unprofiled medians from one binary. `nsys` gives warm-L2 pass spans and exact D2D/gap costs for P1, P6, P7, and P7+`graph 1`; P2–P5 show `ncu` kernel attribution without duplicating `nsys` timings. End-to-end with PCIe transfers: **P7 `e2e 1` = `0.3430 ms`**, **4.04x** vs P1 `e2e 0`, **781x** vs CPU.)*

### Key Pipeline Points
- **Zero-Copy `qkv_direct` (Preset 7, `-16.0 us`, 3rd largest GPU win):** Reading Q, K, V directly from interleaved `[ROWS, 3*C]` with 128-byte-aligned stride `ld = 3*C = 768` floats removes three `cudaMemcpy2D` calls. **Nsight Systems** measures their exact cost in P6: `4.89 us` D2D copy (`642.5 GB/s`) **+ `9.24 us` inter-copy gaps** = **`14.13 us`** GPU gap between QKV GEMM and Attention (`35.6 us/pass` host API). P7 collapses that gap **`14.13 → 1.89 us`** (`-12.24 us`) with negligible Attention v3 impact (`57.06 → 57.39 us` warm-L2 `nsys`; identical `70.0%` occ / `74.5%` SM in `ncu`). Even inside a CUDA Graph, P7 beats P6 by `6.9 us`.
- **Per-Stage Warm-L2 Transformation (`nsys`, P1 → P7):** LN1+LN2 (`106.1 → 4.25 us`, **25.0x**), Attention (`836.0 → 57.4 us`, **14.6x**), GELU (`5.73 → 3.60 us`, **1.59x**), Res1+Res2 (`3.38 → 2.56 us`, **1.32x**). Total custom kernel time drops **14.03x** (`951.1 → 67.8 us`), cutting total warm-L2 kernel time **5.57x** (`1078.8 → 193.6 us`).
- **Final Warm-L2 Bottleneck Profile (`nsys`):** 4 provided cuBLAS FP32 GEMMs = **65.0%** (`125.8 us`: FFN2 `44.2`, FFN1 `37.9`, QKV `26.8`, Attn-Proj `16.7 us`); Attention v3 = **29.6%** (`57.4 us`) — **94.6% combined**; other 5 custom kernels combined = **5.4%** (`10.4 us`), plus `8.4 us` remaining cuBLAS split-K memset gaps inside `graph 1`.

---

## 6. Conclusions & Future Work *(~0.35 page)*

- **Summary:** Systematic profiling-driven optimization accelerated the transformer block **5.49x** over the naive CUDA baseline (`1.118 → 0.2035 ms`, **1,317x** over CPU) device-only and **4.04x** end-to-end with transfers (`1.386 → 0.343 ms`, **781x** over CPU), with warm-L2 custom kernel compute sped up **14.03x**.
- **Next High-Leverage Optimizations:**
  1. **Kernel Fusion:** Fuse `Residual + LayerNorm` and `FFN1 GEMM + GELU` (`cublasLt` epilogue) to remove 2–3 launches and ~5 MB of intermediate global/L2 round-trips.
  2. **Scratch Buffer Reuse:** Drop unused `b.q`/`b.k`/`b.v` allocations under `qkv_direct` and alias non-overlapping activations.
  3. **FP16/BF16 + Tensor Cores:** Now that FP32 SIMT cuBLAS GEMMs (`65.0%`) and compute/smem-bound Attention v3 (`29.6%`, `74.5%` SM / `92.4%` L1/smem) represent **94.6%** of warm-L2 compute, Tensor Cores (`cublasGemmEx` + WMMA/FlashAttention-2 register tiling) are required for the next multi-x leap.

---

## 7. Recommended Figures (Exact Data Ready to Plot)

1. **Figure 1 (Page 2) — Per-Kernel NCU Speedup & Architectural Shift (`v1` vs. Best Opt):**
   - *Panel A (Bar chart, speedup vs v1):* Attention `18.4x`, LayerNorm `11.4x`, Softmax `7.5x`, GELU `1.25x`, Residual `0.99x` (annotate Attention v2 `0.96x`, Softmax v3 `1.00x`).
   - *Panel B–D (Grouped bars, % of peak for Attention / LN / Softmax / GELU / Residual):*
     - Achieved Occ: `5.6→70.2`, `8.3→44.2`, `8.2→76.0`, `74.0→75.4`, `80.8→81.2`
     - SM Throughput: `4.2→74.5`, `1.3→13.1`, `3.8→31.1`, `25.6→23.0`, `19.3→5.8`
     - DRAM Throughput: `0.7→7.1`, `3.3→27.6`, `9.8→53.8`, `60.7→74.9`, `83.6→84.1`
2. **Figure 2 (Page 3) — Phase 2 Stream, Graph & E2E Scaling on Preset 7 (`ms` vs. `N ∈ {1, 2, 4, 8}`):**
   - `streams N`: `[0.2208, 0.2334, 0.3614, 0.6857]` (dashed baseline `gpu = 0.2198`)
   - `graph N`: `[0.2035, 0.2215, 0.2491, 0.2572]` (clearly highlights `2.67x` gap vs `streams 8` and `0.2035` optimum at `N=1`)
   - `e2e N` (pinned): `[0.3430, 0.3689, 0.5178, 0.8500]` (dashed baseline `e2e 0 pageable = 0.4939`)
3. **Figure 3 (Page 4) — Pipeline Progression & Bottleneck Inversion (Warm-L2 `nsys` Breakdown + Live `ms` Ladder):**
   - *Panel A (Stacked `nsys` bars, us):* **P1** (`1,114 us`: cuBLAS `128`, Attn `836`, LN+GELU+Res `115`, D2D `5`, Gaps `31`), **P6** (`229 us`: cuBLAS `126`, Attn `57`, Other `10`, D2D `5`, Gaps `31`), **P7** (`217 us`: cuBLAS `126`, Attn `57`, Other `10`, Gaps `23`), **P7+grp1** (`201 us`: cuBLAS `125`, Attn `57`, Other `10`, Gaps `8`).
   - *Panel B (Live CUDA-event ladder, ms):* `P1 1.118 → P2 1.014 → P3 1.228 → P4 0.237 → P5 0.237 → P6 0.236 → P7 0.220 → P7+grp1 0.204 ms`.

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
- **Comments:** Brief reflection on hardware/tooling differences (RTX 5070 + complementary `ncu` & `nsys` on Windows WDDM vs cluster GPU + `nvprof`, and how pairing `ncu` with `nsys` cleanly separated per-kernel microarchitecture from system-level timelines, copies, and dispatch overhead).
