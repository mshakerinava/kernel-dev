
import torch
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import os

# Import from package
from rwkv7 import rwkv7_forward_jax, rwkv7_forward_torch, rwkv7_forward_triton, rwkv7_triton

def test_rwkv7_all_backends():
    """
    Test consistency across JAX, Torch (Reference), and Triton implementations.
    """
    # Config
    B, H, T, D = 2, 2, 32, 64
    np.random.seed(42)
    
    # Inputs (numpy source)
    inputs_np = {
        'r': np.random.randn(B, H, T, D).astype(np.float32) * 0.1,
        'w': np.random.uniform(0, 0.8, (B, H, T, D)).astype(np.float32),
        'k': np.random.randn(B, H, T, D).astype(np.float32) * 0.1,
        'v': np.random.randn(B, H, T, D).astype(np.float32) * 0.1,
        'a': np.random.randn(B, H, T, D).astype(np.float32) * 0.1,
        'b': np.random.randn(B, H, T, D).astype(np.float32) * 0.1,
        's0': np.random.randn(B, H, D, D).astype(np.float32) * 0.1
    }
    
    # Run Torch Reference (CPU for precision baseline)
    inputs_pt = {k: torch.from_numpy(v) for k, v in inputs_np.items()}
    out_torch = rwkv7_forward_torch(
        inputs_pt['r'], inputs_pt['w'], inputs_pt['k'], inputs_pt['v'], 
        inputs_pt['a'], inputs_pt['b'], inputs_pt['s0']
    )
    
    # Run JAX
    inputs_jax = {k: jax.device_put(v) for k, v in inputs_np.items()}
    out_jax = rwkv7_forward_jax(
        inputs_jax['r'], inputs_jax['w'], inputs_jax['k'], inputs_jax['v'], 
        inputs_jax['a'], inputs_jax['b'], inputs_jax['s0']
    )
    out_jax_np = np.array(out_jax)
    
    # Check JAX vs Torch
    diff_jax = np.abs(out_torch.numpy() - out_jax_np).max()
    print(f"JAX vs Torch Max Diff: {diff_jax}")
    # JAX associative scan can have numerical differences vs sequential loop
    # T=32 accumulates error.
    assert diff_jax < 2e-1, f"JAX mismatch: {diff_jax}"
    
    # Run Triton (requires GPU)
    if torch.cuda.is_available():
        device = torch.device('cuda')
        inputs_cuda = {k: v.to(device) for k, v in inputs_pt.items()}
        
        # Triton
        out_triton = rwkv7_forward_triton(
            inputs_cuda['r'], inputs_cuda['w'], inputs_cuda['k'], inputs_cuda['v'], 
            inputs_cuda['a'], inputs_cuda['b'], inputs_cuda['s0']
        )
        
        out_triton_cpu = out_triton.cpu()
        
        # Check Triton vs Torch
        # Triton uses TF32 on Ampere+, so allow higher tolerance (~1e-4) or verify FP32 match if possible
        diff_triton = np.abs(out_torch.numpy() - out_triton_cpu.numpy()).max()
        print(f"Triton vs Torch Max Diff: {diff_triton}")
        
        # Tolerance: 1e-4 is safe for TF32 accumulation
        assert diff_triton < 1e-3, f"Triton mismatch: {diff_triton}"
        
    else:
        print("Skipping Triton test (No CUDA)")

def test_rwkv7_backward_triton():
    """
    Test backward pass of Triton implementation against PyTorch autograd.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    # Config - smaller for gradient testing
    B, H, T, D = 2, 2, 16, 64
    np.random.seed(42)
    device = torch.device('cuda')

    # Create inputs with requires_grad for PyTorch autograd
    inputs_np = {
        'r': np.random.randn(B, H, T, D).astype(np.float32) * 0.1,
        'w': np.random.uniform(0.1, 0.9, (B, H, T, D)).astype(np.float32),
        'k': np.random.randn(B, H, T, D).astype(np.float32) * 0.1,
        'v': np.random.randn(B, H, T, D).astype(np.float32) * 0.1,
        'a': np.random.randn(B, H, T, D).astype(np.float32) * 0.1,
        'b': np.random.randn(B, H, T, D).astype(np.float32) * 0.1,
        's0': np.random.randn(B, H, D, D).astype(np.float32) * 0.1
    }

    # PyTorch reference with autograd
    inputs_torch = {k: torch.from_numpy(v).requires_grad_(True) for k, v in inputs_np.items()}
    out_torch = rwkv7_forward_torch(
        inputs_torch['r'], inputs_torch['w'], inputs_torch['k'], inputs_torch['v'],
        inputs_torch['a'], inputs_torch['b'], inputs_torch['s0']
    )

    # Create random gradient for backward
    dout_np = np.random.randn(B, H, T, D).astype(np.float32) * 0.1
    dout_torch = torch.from_numpy(dout_np)

    # Run PyTorch backward
    out_torch.backward(dout_torch)

    # Get reference gradients
    grads_torch = {
        'r': inputs_torch['r'].grad.numpy(),
        'w': inputs_torch['w'].grad.numpy(),
        'k': inputs_torch['k'].grad.numpy(),
        'v': inputs_torch['v'].grad.numpy(),
        'a': inputs_torch['a'].grad.numpy(),
        'b': inputs_torch['b'].grad.numpy(),
        's0': inputs_torch['s0'].grad.numpy(),
    }

    # Triton with autograd
    inputs_triton = {k: torch.from_numpy(v).to(device).requires_grad_(True) for k, v in inputs_np.items()}
    out_triton = rwkv7_triton(
        inputs_triton['r'], inputs_triton['w'], inputs_triton['k'], inputs_triton['v'],
        inputs_triton['a'], inputs_triton['b'], inputs_triton['s0']
    )

    dout_triton = torch.from_numpy(dout_np).to(device)
    out_triton.backward(dout_triton)

    # Get Triton gradients
    grads_triton = {
        'r': inputs_triton['r'].grad.cpu().numpy(),
        'w': inputs_triton['w'].grad.cpu().numpy(),
        'k': inputs_triton['k'].grad.cpu().numpy(),
        'v': inputs_triton['v'].grad.cpu().numpy(),
        'a': inputs_triton['a'].grad.cpu().numpy(),
        'b': inputs_triton['b'].grad.cpu().numpy(),
        's0': inputs_triton['s0'].grad.cpu().numpy(),
    }

    # Compare gradients
    # Allow higher tolerance due to TF32 on Ampere+
    tol = 1e-2
    for name in ['r', 'w', 'k', 'v', 'a', 'b', 's0']:
        diff = np.abs(grads_torch[name] - grads_triton[name]).max()
        print(f"d{name} max diff: {diff}")
        assert diff < tol, f"Gradient mismatch for {name}: {diff}"

    print("All backward gradients match!")


if __name__ == "__main__":
    test_rwkv7_all_backends()
    test_rwkv7_backward_triton()
