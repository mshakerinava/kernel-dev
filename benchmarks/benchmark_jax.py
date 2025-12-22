import jax
import jax.numpy as jnp
import time
from rwkv7.jax_impl import rwkv7_forward_jax

def benchmark_jax(B, H, T, D, num_iters=10):
    print(f"\nBenchmarking JAX (BF16) | B={B} H={H} T={T} D={D}")
    
    key = jax.random.PRNGKey(0)
    
    # Initialize inputs (bfloat16)
    r = jax.random.normal(key, (B, H, T, D), dtype=jnp.bfloat16)
    w = jax.random.normal(key, (B, H, T, D), dtype=jnp.bfloat16)
    k = jax.random.normal(key, (B, H, T, D), dtype=jnp.bfloat16)
    v = jax.random.normal(key, (B, H, T, D), dtype=jnp.bfloat16)
    a = jax.random.normal(key, (B, H, T, D), dtype=jnp.bfloat16)
    b = jax.random.normal(key, (B, H, T, D), dtype=jnp.bfloat16)
    s0 = jax.random.normal(key, (B, H, D, D), dtype=jnp.bfloat16)
    
    def loss_fn(r, w, k, v, a, b, s0):
        out = rwkv7_forward_jax(r, w, k, v, a, b, s0)
        return jnp.sum(out)
    
    # JIT compile forward + backward
    step_fn = jax.jit(jax.grad(loss_fn))
    
    print("Warmup...")
    # Trigger compilation
    grads = step_fn(r, w, k, v, a, b, s0)
    for g in grads: g.block_until_ready()
    
    # Additional warmup for stability
    for _ in range(3):
        grads = step_fn(r, w, k, v, a, b, s0)
        for g in grads: g.block_until_ready()
        
    print("Measuring...")
    start_time = time.time()
    for _ in range(num_iters):
        grads = step_fn(r, w, k, v, a, b, s0)
        for g in grads: g.block_until_ready()
    end_time = time.time()
    
    avg_time_ms = (end_time - start_time) * 1000 / num_iters
    print(f"Total time (fwd+bwd): {avg_time_ms:.2f} ms")
    return avg_time_ms

if __name__ == "__main__":
    configs = [
        (8, 64, 4096, 64),
        #(8, 32, 4096, 128), 
        #(8, 16, 4096, 256),
       # (1, 16, 32768, 256) # Might OOM in JAX too if not careful, let's try.
    ]
    
    # Run larger (1,256,32k) separately or in try/except
    
    for B, H, T, D in configs:
        try:
            benchmark_jax(B, H, T, D, num_iters=5)
        except Exception as e:
            print(f"JAX ({B},{D},{T//1024}k) Failed: {e}")

    # Try 32k
    # try:
    #      # Reduce iters
    #      benchmark_jax(1, 16, 32768, 256, num_iters=2)
    # except Exception as e:
    #      print(f"JAX (1,256,32k) Failed: {e}")
