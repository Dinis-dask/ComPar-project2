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
Current Status: Implementation is done and profiling results have been collected, analysis is due.
Version: "streams"
Motivation based on profiling:
TODO
Results based on profiling:
TODO
Summary and conclusion:
TODO

###  Phase 3: Kernel Optimization
---
#### Optimizing Kernel Implementations
---
##### LayerNorm & SoftMax Optimization: One WARP per row, row kept in registers
Version: v2
Motivation based on profiling:
TODO
Results based on profiling:
TODO
Summary and conclusion:
TODO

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

Another problem which might occur, even with 100% theoretical occupancy, is that we may not be assigning enough tasks to fill the blocks we have... In that case, we might want to increase the number of blocks, so that we have more, smaller blocks, which can fit the SMs' capacity or, if that doesn't solve the problem, we might infer that there are function, which simply do not expose enough parallelism to saturate the GPU and will therefore try alternatives like Concurrent grids.

#### Baseline Operation Bottlenecks:
---
##### Masked Multi Head Self Attention
Baseline Block Count: 576

Theoretical Occupancy [%]	100
Theoretical Active Warps per SM [warp]	48
Achieved Occupancy [%]	5.59
Achieved Active Warps Per SM [warp]	2.68

The clear limit here is grid size, let's try increasing the block count to see if we can increase achieved occupancy.

Block Count: 768

Theoretical Occupancy [%]	100
Theoretical Active Warps per SM [warp]	48
Achieved Occupancy [%]	4.33
Achieved Active Warps Per SM [warp]	2.08

We can't, actually it worsened the result, therefore we must find another way of throwing more computations at the SMs. As seen on the lectures we will try using Concurrent grids.

##### SoftMax
Baseline Block Count: 576

Theoretical Occupancy [%]	100
Theoretical Active Warps per SM [warp]	48
Achieved Occupancy [%]	8.24
Achieved Active Warps Per SM [warp]	3.96

We didn't test these block counts as Layer Normalization had no TODOs indicating we should optimize them, and it seems to be a very similar situation to the one we saw at Masked Multi Head Self Attention. We will therefore try applying the same methods.

##### Layer Normalization
Baseline Block Count: 576

Theoretical Occupancy [%]	100
Theoretical Active Warps per SM [warp]	48
Achieved Occupancy [%]	8.32
Achieved Active Warps Per SM [warp]	3.99

We didn't test these block counts as Layer Normalization had no TODOs indicating we should optimize them, and it seems to be a very similar situation to the one we saw at Masked Multi Head Self Attention. We will therefore try applying the same methods.

##### Residual Addition
Notes:
-> No Synchronization needed

Baseline Block Count: 288

Theoretical Occupancy [%]	100
Theoretical Active Warps per SM [warp]	48
Achieved Occupancy [%]	80.97
Achieved Active Warps Per SM [warp]	38.87

Not as acute of a drop in occupancy as in Masked Multi Head Self Attention and the block count is lower, we may get away with increasing the number of blocks, let's try it.

Block Count: 576

Theoretical Occupancy [%]	100
Theoretical Active Warps per SM [warp]	48
Achieved Occupancy [%]	81.92
Achieved Active Warps Per SM [warp]	39.32

It did improve, but ever so slightly (around 1%), which is clearly not enough, we might also need to consider using Concurrent grids.

##### GELU Activation Function
Notes:
-> No Synchronization needed

Baseline Block Count: 288

Theoretical Occupancy [%]	100
Theoretical Active Warps per SM [warp]	48
Achieved Occupancy [%]	74.06
Achieved Active Warps Per SM [warp]	35.55

Not as acute of a drop in occupancy as in Masked Multi Head Self Attention, but also slightly more than in Residual Addition, the block count is low though, we may get away with increasing the number of blocks, let's try it.

Block Count: 576

Theoretical Occupancy [%]	100
Theoretical Active Warps per SM [warp]	48
Achieved Occupancy [%]	73.94
Achieved Active Warps Per SM [warp]	35.49

This time we also observe a decrease in achieved occupancy here, therefore block count alone will probably not help us much, let's try applying Concurrent grids here too.

#### Using Concurrent Grids
---
Current Status: Everything is due.