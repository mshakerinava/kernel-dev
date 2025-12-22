import torch
import time
from lrnn.rwkv7_layer import rwkv7_lrnn
from rwkv7.torch_impl import rwkv7_forward_torch
from rwkv7.triton_minimal import attn_triton_minimal_with_grad
from rwkv7.triton_impl import rwkv7_triton

def benchmark_rwkv7_lrnn(B, H, T, D, dtype=torch.bfloat16, chunk_size=8, num_iters=10):
    print(f"\nBenchmarking RWKV7 (LRNN) | B={B} H={H} T={T} D={D} dtype={dtype}")
    print(f"Chunk Size (Heads): {chunk_size}")
    
    device = torch.device('cuda')
    
    # Initialize inputs
    # Note: We allocate full inputs to simulate realistic memory pressure outside the kernel,
    # but process in chunks.
    scale = 0.1
    r = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    w = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    k = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    v = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    a = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    b = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    s0 = (torch.randn(B, H, D, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)

    # Flatten inputs to (B*H, ...) to ease chunking loops
    # B,H -> N=B*H
    N = B * H
    r_flat = r.view(N, T, D)
    w_flat = w.view(N, T, D)
    k_flat = k.view(N, T, D)
    v_flat = v.view(N, T, D)
    a_flat = a.view(N, T, D)
    b_flat = b.view(N, T, D)
    s0_flat = s0.view(N, D, D)

    # Warmup
    print("Warmup...")
    for _ in range(3):
        for i in range(0, N, chunk_size):
            end = min(i + chunk_size, N)
            
            # Slice inputs. Reshape back to (Chunk, 1, T, D) for the function which expects (B, H, ...)
            # We treat the chunk as effective batch size B_sub=1, H_sub=ChunkSize?
            # Or B_sub=ChunkSize, H_sub=1?
            # rwkv7_lrnn expects (B, H, T, D).
            # Let's say B_sub = (end-i), H_sub = 1.
            B_sub = end - i
            
            y_chunk = rwkv7_lrnn(
                r_flat[i:end].view(B_sub, 1, T, D),
                w_flat[i:end].view(B_sub, 1, T, D),
                k_flat[i:end].view(B_sub, 1, T, D),
                v_flat[i:end].view(B_sub, 1, T, D),
                a_flat[i:end].view(B_sub, 1, T, D),
                b_flat[i:end].view(B_sub, 1, T, D),
                s0_flat[i:end].view(B_sub, 1, D, D)
            )
            # In real training we would backward here.
            loss = y_chunk.float().sum()
            loss.backward()
    
    torch.cuda.synchronize()
    
    # Measure
    print("Measuring...")
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    start_event.record()
    for _ in range(num_iters):
        # Gradient Accumulation Loop
        # In a real scenario, we usually zero_grad per step or accumulate.
        # Here we just run forward+backward.
        # To avoid graph memory explosion over chunks, we backward immediately.
        
        for i in range(0, N, chunk_size):
            end = min(i + chunk_size, N)
            B_sub = end - i
            
            y_chunk = rwkv7_lrnn(
                r_flat[i:end].view(B_sub, 1, T, D),
                w_flat[i:end].view(B_sub, 1, T, D),
                k_flat[i:end].view(B_sub, 1, T, D),
                v_flat[i:end].view(B_sub, 1, T, D),
                a_flat[i:end].view(B_sub, 1, T, D),
                b_flat[i:end].view(B_sub, 1, T, D),
                s0_flat[i:end].view(B_sub, 1, D, D)
            )
            
            loss = y_chunk.float().sum()
            loss.backward()
            
    end_event.record()
    torch.cuda.synchronize()
    
    total_time_ms = start_event.elapsed_time(end_event)
    avg_time_ms = total_time_ms / num_iters
    
    print(f"Total time (fwd+bwd): {avg_time_ms:.2f} ms")
    return avg_time_ms


def benchmark_rwkv7_torch(B, H, T, D, dtype=torch.bfloat16, num_iters=5):
    print(f"\nBenchmarking RWKV7 (Torch Ref) | B={B} H={H} T={T} D={D} dtype={dtype}")
    # Torch impl is sequential and slow, but memory efficient.
    # No chunking needed for OOM, but maybe for speed? No, benchmarking total speed.
    
    device = torch.device('cuda')
    
    # Init inputs
    scale = 0.1
    r = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    w = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    k = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    v = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    a = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    b = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    s0 = (torch.randn(B, H, D, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    
    # Warmup
    # Reduce warmup for Torch as it's very slow (1.2s per call)
    print("Warmup...")
    for _ in range(1):
        y = rwkv7_forward_torch(r, w, k, v, a, b, s0)
        loss = y.float().sum()
        loss.backward()
        
    torch.cuda.synchronize()
    
    # Measure
    print("Measuring...")
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    start_event.record()
    for _ in range(num_iters):
        y = rwkv7_forward_torch(r, w, k, v, a, b, s0)
        loss = y.float().sum()
        loss.backward()
    end_event.record()
    torch.cuda.synchronize()
    
    total_time_ms = start_event.elapsed_time(end_event)
    avg_time_ms = total_time_ms / num_iters
    
    print(f"Total time (fwd+bwd): {avg_time_ms:.2f} ms")
    return avg_time_ms


def benchmark_rwkv7_generic(name, func, B, H, T, D, dtype=torch.bfloat16, permute_input=False, num_iters=10):
    print(f"\nBenchmarking {name} | B={B} H={H} T={T} D={D} dtype={dtype}")
    device = torch.device('cuda')
    
    scale = 0.1
    # Create inputs (B, H, T, D)
    r = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    w = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    k = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    v = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    a = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    b = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)
    s0 = (torch.randn(B, H, D, D, device=device, dtype=torch.float32) * scale).to(dtype).requires_grad_(True)

    # Setup inputs for call
    if permute_input:
        # Permute (B, H, T, D) -> (B, T, H, D)
        args = (
            r.permute(0, 2, 1, 3), w.permute(0, 2, 1, 3), 
            k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3), 
            a.permute(0, 2, 1, 3), b.permute(0, 2, 1, 3), 
            s0 # s0 is (B, H, D, D) -> Expected by minimal?
            # minimal line 292: s0 = torch.zeros(B, H, C, C). It expects (B, H, C, C). 
            # Yes, standard shapes for s0.
        )
    else:
        args = (r, w, k, v, a, b, s0)

    # Warmup
    print("Warmup...")
    for _ in range(5):
        y = func(*args)
        if isinstance(y, tuple): y = y[0] # minimal returns (y, sT)
        loss = y.float().sum()
        loss.backward(retain_graph=True) # Retain graph? No, let it free. But inputs need grads.
        # Actually inputs.grad accumulates. We don't verify correctness here, just speed.
        # Zero grads to avoid overhead? No, overwriting grad is fine.
    
    torch.cuda.synchronize()
    
    print("Measuring...")
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    start_event.record()
    for _ in range(num_iters):
        y = func(*args)
        if isinstance(y, tuple): y = y[0]
        loss = y.float().sum()
        loss.backward()
    end_event.record()
    torch.cuda.synchronize()
    
    total_time_ms = start_event.elapsed_time(end_event)
    avg_time_ms = total_time_ms / num_iters
    print(f"Total time (fwd+bwd): {avg_time_ms:.2f} ms")
    return avg_time_ms


if __name__ == "__main__":
    configs = [
        # (B, H, T, D, chunk_size)
        (8, 64, 4096, 64, 8),
        (8, 32, 4096, 128, 8),
        (8, 16, 4096, 256, 2),
        (1, 16, 32768, 256, 2)
    ]

    print(f"{'Kernel':<15} | {'Config':<20} | {'Time (ms)':<10}")
    print("-" * 50)
    
    for B, H, T, D, chunk in configs:
        conf_str = f"({B},{D},{T//1024}k)"
        
        # 1. Triton Minimal (New)
        torch.cuda.empty_cache()
        try:
             benchmark_rwkv7_generic("Triton Minimal", attn_triton_minimal_with_grad, B, H, T, D, dtype=torch.bfloat16, permute_input=True)
        except Exception as e:
             print(f"Triton Minimal {conf_str} Failed: {e}")

        # 2. Triton Standard (Reference impl)
        torch.cuda.empty_cache()
        try:
             benchmark_rwkv7_generic("Triton Std", rwkv7_triton, B, H, T, D, dtype=torch.bfloat16, permute_input=False)
        except Exception as e:
             print(f"Triton Std {conf_str} Failed: {e}")

        # 3. LRNN (Our impl)
        torch.cuda.empty_cache()
        try:
             benchmark_rwkv7_lrnn(B, H, T, D, dtype=torch.bfloat16, chunk_size=chunk, num_iters=5)
        except Exception as e:
             print(f"LRNN {conf_str} Failed: {e}")
        
        # 4. Torch Reference
        torch.cuda.empty_cache()
        try:
             # Reduce iters for torch on large seq
             iters = 2 if T > 5000 else 5
             benchmark_rwkv7_torch(B, H, T, D, dtype=torch.bfloat16, num_iters=iters)
        except Exception as e:
             print(f"Torch {conf_str} Failed: {e}")

