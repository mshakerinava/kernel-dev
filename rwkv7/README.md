# RWKV7 Layer Implementations

This package contains optimized implementations of the RWKV7 recurrent layer.

## Modules

### RWKV7 Specific
- `rwkv7.triton_impl`: **Triton Standard**. Fused kernel. Best for small state dimensions (D <= 64).
- `rwkv7.triton_minimal`: **Triton Minimal**. Memory-efficient implementation using checkpointing. Scales better to large D.
- `rwkv7.triton_block_impl`: **Block-Parallel Triton**. Splits state matrix for parallelism. 
- `rwkv7.torch_impl`: **PyTorch Reference**. Sequential loop. Correct but slow. Use for verification.
- `rwkv7.jax_impl`: **JAX Implementation**. Uses associative scan.

### Generic LRNN
- `lrnn.lrnn_triton`: **Generic LRNN Kernel**. Implements general $y_t = C x_t + d, x_t = A x_{t-1} + b$ recurrence.
- `lrnn.rwkv7_layer`: **RWKV7 via LRNN**. Adapter to run RWKV7 using the generic kernel. Slower due to explicit materialization of the transition matrix, but demonstrates generality.

## Usage

```python
import torch
from rwkv7 import rwkv7_forward_triton
from rwkv7.triton_minimal import attn_triton_minimal_with_grad

# Inputs: B=Batch, H=Head, T=Time, D=Channel
r = torch.randn(B, H, T, D).cuda().bfloat16()
# ... (initialize other inputs)

# Run Triton Standard
out = rwkv7_forward_triton(r, w, k, v, a, b, s0)

# Run Triton Minimal (with Gradient Support)
out, sT = attn_triton_minimal_with_grad(r, w, k, v, a, b, s0)
```

## Benchmark Results

### Training Benchmark (Forward + Backward)

Measured on NVIDIA A100-SXM4-80GB. Correctness verified against PyTorch reference.
**Config**: `(B=8, H=64, T=4096, D=64)`, `dtype=bfloat16`.

| Implementation | Time (ms) | Speedup vs Torch | Memory | Notes |
|---|---|---|---|---|
| **Triton Standard** | **106.87 ms** | **200x** | High ($O(T D^2)$) | Fastest for small D. Fixed 64-bit addressing support. |
| **Triton Minimal** | **188.19 ms** | 117x | Low ($O(TD)$) | Checkpointed. Safe for large D. |
| **JAX** | 320.97 ms | 68x | High ($O(T D^2)$) | Uses associative scan. Generic form. |
| **RWKV7 (LRNN)** | 5,698.92 ms | 3.8x | Huge (Exposes $A$) | Generic kernel overhead. Used chunking to avoid OOM. |
| **Torch Reference** | > 22,000 ms | 1x | Low | Slow Python loop. |

### Forward-Only Benchmarks (Legacy)

*From previous measurements on A100.*

| Kernel (Dtype) | (8,64,4k) | (8,128,4k) | (8,256,4k) |
|---|---|---|---|
| **Triton (BF16)** | 5.21 ms | 15.20 ms | 54.81 ms |
| **JAX (BF16)** | 105.27 ms | 118.59 ms | 239.81 ms |

**Notes:**
- **Triton Standard** ensures `float32` accumulation for tensor cores even with `bfloat16` inputs to avoid precision loss.
- **LRNN** is slower because it must materialize the full $B \times T \times D \times D$ transition matrix $A$, consuming massive memory bandwidth (approx 32GB/pass for T=4096), whereas fused RWKV7 kernels perform this implicitly in registers.
