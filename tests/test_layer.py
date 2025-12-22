"""
Test RWKV7 layer implementation.
"""

import torch
import pytest
from rwkv7 import RWKV7TimeMix, RWKV7Block, rwkv7_forward_triton_block


def test_triton_block_bf16():
    """Test that the blocked Triton kernel works with bfloat16."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    B, H, T, D = 2, 4, 128, 64
    device = torch.device('cuda')
    dtype = torch.bfloat16

    # Create inputs
    torch.manual_seed(42)
    r = torch.randn(B, H, T, D, device=device, dtype=dtype) * 0.1
    w = torch.rand(B, H, T, D, device=device, dtype=dtype) * 0.8  # Decay factors
    k = torch.randn(B, H, T, D, device=device, dtype=dtype) * 0.1
    v = torch.randn(B, H, T, D, device=device, dtype=dtype) * 0.1
    a = torch.randn(B, H, T, D, device=device, dtype=dtype) * 0.1
    b = torch.randn(B, H, T, D, device=device, dtype=dtype) * 0.1
    s0 = torch.randn(B, H, D, D, device=device, dtype=dtype) * 0.1

    # Run kernel
    out = rwkv7_forward_triton_block(r, w, k, v, a, b, s0)

    # Check output shape and dtype
    assert out.shape == (B, H, T, D)
    assert out.dtype == dtype
    assert not torch.isnan(out).any(), "Output contains NaN"
    assert not torch.isinf(out).any(), "Output contains Inf"

    print(f"BF16 kernel test passed! Output shape: {out.shape}")


def test_triton_block_fp32():
    """Test that the blocked Triton kernel works with float32."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    B, H, T, D = 2, 4, 128, 64
    device = torch.device('cuda')
    dtype = torch.float32

    # Create inputs
    torch.manual_seed(42)
    r = torch.randn(B, H, T, D, device=device, dtype=dtype) * 0.1
    w = torch.rand(B, H, T, D, device=device, dtype=dtype) * 0.8
    k = torch.randn(B, H, T, D, device=device, dtype=dtype) * 0.1
    v = torch.randn(B, H, T, D, device=device, dtype=dtype) * 0.1
    a = torch.randn(B, H, T, D, device=device, dtype=dtype) * 0.1
    b = torch.randn(B, H, T, D, device=device, dtype=dtype) * 0.1
    s0 = torch.randn(B, H, D, D, device=device, dtype=dtype) * 0.1

    # Run kernel
    out = rwkv7_forward_triton_block(r, w, k, v, a, b, s0)

    # Check output shape and dtype
    assert out.shape == (B, H, T, D)
    assert not torch.isnan(out).any(), "Output contains NaN"
    assert not torch.isinf(out).any(), "Output contains Inf"

    print(f"FP32 kernel test passed! Output shape: {out.shape}")


def test_rwkv7_time_mix():
    """Test RWKV7TimeMix layer forward pass."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    B, T, C = 2, 128, 256
    H = 4  # num_heads
    device = torch.device('cuda')
    dtype = torch.bfloat16

    # Create layer
    layer = RWKV7TimeMix(
        hidden_size=C,
        num_heads=H,
        layer_idx=0,
        num_layers=12,
        dtype=dtype,
    ).to(device)

    # Create input
    torch.manual_seed(42)
    x = torch.randn(B, T, C, device=device, dtype=dtype)

    # Forward pass
    out, state = layer(x)

    # Check output
    assert out.shape == (B, T, C), f"Expected {(B, T, C)}, got {out.shape}"
    assert out.dtype == dtype
    assert not torch.isnan(out).any(), "Output contains NaN"
    assert not torch.isinf(out).any(), "Output contains Inf"

    print(f"RWKV7TimeMix test passed! Output shape: {out.shape}")


def test_rwkv7_block():
    """Test RWKV7Block forward pass."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    B, T, C = 2, 128, 256
    H = 4
    device = torch.device('cuda')
    dtype = torch.bfloat16

    # Create block
    block = RWKV7Block(
        hidden_size=C,
        num_heads=H,
        layer_idx=0,
        num_layers=12,
        dtype=dtype,
    ).to(device)

    # Create input
    torch.manual_seed(42)
    x = torch.randn(B, T, C, device=device, dtype=dtype)

    # Forward pass
    out, state = block(x)

    # Check output
    assert out.shape == (B, T, C), f"Expected {(B, T, C)}, got {out.shape}"
    assert out.dtype == dtype
    assert not torch.isnan(out).any(), "Output contains NaN"
    assert not torch.isinf(out).any(), "Output contains Inf"

    print(f"RWKV7Block test passed! Output shape: {out.shape}")


def test_rwkv7_block_large_d():
    """Test RWKV7Block with D=256 (the optimized case)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    B, T, C = 1, 512, 1024  # C=1024, H=4 -> D=256
    H = 4
    device = torch.device('cuda')
    dtype = torch.bfloat16

    # Create block
    block = RWKV7Block(
        hidden_size=C,
        num_heads=H,
        layer_idx=0,
        num_layers=12,
        dtype=dtype,
    ).to(device)

    # Create input
    torch.manual_seed(42)
    x = torch.randn(B, T, C, device=device, dtype=dtype)

    # Forward pass
    out, state = block(x)

    # Check output
    assert out.shape == (B, T, C)
    assert not torch.isnan(out).any(), "Output contains NaN"

    print(f"RWKV7Block D=256 test passed! Output shape: {out.shape}")


if __name__ == "__main__":
    test_triton_block_bf16()
    test_triton_block_fp32()
    test_rwkv7_time_mix()
    test_rwkv7_block()
    test_rwkv7_block_large_d()
    print("\nAll tests passed!")
