"""
RWKV7 Time Mixing Layer Implementation.

Based on the RWKV-7 "Goose" architecture which uses:
- Delta rule with vector-valued gating
- In-context learning rates
- Relaxed value replacement

References:
- https://github.com/BlinkDL/RWKV-LM
- https://github.com/fla-org/flash-linear-attention
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_block_impl import rwkv7_forward_triton_block


class RWKV7TimeMix(nn.Module):
    """
    RWKV7 Time Mixing Layer.

    This layer implements the core recurrent attention mechanism of RWKV7,
    which processes sequences through learned state dynamics.

    Args:
        hidden_size: Model hidden dimension (C)
        num_heads: Number of attention heads (H)
        head_dim: Dimension per head (D). If None, computed as hidden_size // num_heads
        layer_idx: Layer index (affects initialization)
        num_layers: Total number of layers (affects initialization)
        decay_lora_rank: Rank for decay (w) LoRA decomposition
        gate_lora_rank: Rank for gate (g) LoRA decomposition
        a_lora_rank: Rank for attention (a) LoRA decomposition
        dtype: Parameter dtype (default: bfloat16)
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int = None,
        layer_idx: int = 0,
        num_layers: int = 12,
        decay_lora_rank: int = 64,
        gate_lora_rank: int = 128,
        a_lora_rank: int = 64,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim if head_dim is not None else hidden_size // num_heads
        self.layer_idx = layer_idx
        self.num_layers = num_layers

        assert hidden_size == num_heads * self.head_dim, \
            f"hidden_size ({hidden_size}) must equal num_heads * head_dim ({num_heads} * {self.head_dim})"

        # Ratio for layer-dependent initialization
        ratio_0_to_1 = layer_idx / max(num_layers - 1, 1)
        ratio_1_to_almost_0 = 1.0 - (layer_idx / num_layers)

        # Time shift for causal convolution (shift by 1)
        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))

        # Mixing coefficients (learned interpolation between current and shifted input)
        # These control how much of the time-shifted signal to mix in
        ddd = torch.arange(hidden_size, dtype=torch.float32) / hidden_size

        self.x_r = nn.Parameter((1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost_0)).to(dtype))
        self.x_w = nn.Parameter((1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost_0)).to(dtype))
        self.x_k = nn.Parameter((1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost_0) + 0.4 * ratio_0_to_1).to(dtype))
        self.x_v = nn.Parameter((1.0 - torch.pow(ddd, 0.4 * ratio_1_to_almost_0) + 0.6 * ratio_0_to_1).to(dtype))
        self.x_a = nn.Parameter((1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost_0)).to(dtype))
        self.x_g = nn.Parameter((1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost_0)).to(dtype))

        # Decay (w) parameters with LoRA
        self.w0 = nn.Parameter(torch.empty(num_heads, self.head_dim, dtype=dtype))
        self.w1 = nn.Parameter(torch.empty(hidden_size, decay_lora_rank, dtype=dtype))
        self.w2 = nn.Parameter(torch.empty(decay_lora_rank, hidden_size, dtype=dtype))

        # Attention scaling (a) parameters with LoRA
        self.a0 = nn.Parameter(torch.empty(num_heads, self.head_dim, dtype=dtype))
        self.a1 = nn.Parameter(torch.empty(hidden_size, a_lora_rank, dtype=dtype))
        self.a2 = nn.Parameter(torch.empty(a_lora_rank, hidden_size, dtype=dtype))

        # Gate (g) parameters with LoRA
        self.g1 = nn.Parameter(torch.empty(hidden_size, gate_lora_rank, dtype=dtype))
        self.g2 = nn.Parameter(torch.empty(gate_lora_rank, hidden_size, dtype=dtype))

        # Key normalization scaling factors
        self.k_k = nn.Parameter(torch.empty(num_heads, self.head_dim, dtype=dtype))
        self.k_a = nn.Parameter(torch.empty(num_heads, self.head_dim, dtype=dtype))

        # Receptance-key bias (per-head)
        self.r_k = nn.Parameter(torch.empty(num_heads, self.head_dim, dtype=dtype))

        # Linear projections (no bias, following RWKV convention)
        self.receptance = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)
        self.key = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)
        self.value = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)
        self.output = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)

        # Group normalization (per-head normalization)
        self.ln_x = nn.GroupNorm(num_heads, hidden_size, eps=1e-5, dtype=dtype)

        # Initialize parameters
        self._init_parameters()

    def _init_parameters(self):
        """Initialize parameters following RWKV7 conventions."""
        layer_scale = (1 + self.layer_idx) / self.num_layers

        def orthogonal_init_(tensor, gain=1.0):
            """Orthogonal init that works with bf16 by using fp32 internally."""
            with torch.no_grad():
                dtype = tensor.dtype
                tensor_fp32 = tensor.float()
                nn.init.orthogonal_(tensor_fp32, gain=gain)
                tensor.copy_(tensor_fp32.to(dtype))

        # Decay initialization: starts negative to ensure decay < 1
        nn.init.uniform_(self.w0, -2.0, -0.5)
        orthogonal_init_(self.w1, gain=0.1)
        nn.init.zeros_(self.w2)

        # Attention scaling initialization
        nn.init.uniform_(self.a0, -0.5, 0.5)
        orthogonal_init_(self.a1, gain=0.1)
        nn.init.zeros_(self.a2)

        # Gate initialization
        orthogonal_init_(self.g1, gain=0.1)
        nn.init.zeros_(self.g2)

        # Key normalization
        nn.init.uniform_(self.k_k, 0.5, 1.0)
        nn.init.uniform_(self.k_a, 0.0, 0.5)

        # Receptance-key bias
        nn.init.uniform_(self.r_k, -0.5, 0.5)

        # Linear layer initialization
        for module in [self.receptance, self.key, self.value, self.output]:
            orthogonal_init_(module.weight, gain=1.0 / math.sqrt(self.num_layers))

    def forward(
        self,
        hidden_states: torch.Tensor,
        state: torch.Tensor = None,
        return_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Forward pass of the RWKV7 time mixing layer.

        Args:
            hidden_states: Input tensor of shape (B, T, C)
            state: Optional initial state of shape (B, H, D, D). If None, initialized to zeros.
            return_state: Whether to return the final state

        Returns:
            output: Output tensor of shape (B, T, C)
            state: Final state of shape (B, H, D, D) if return_state=True, else None
        """
        B, T, C = hidden_states.shape
        H, D = self.num_heads, self.head_dim

        dtype = hidden_states.dtype
        device = hidden_states.device

        # Initialize state if not provided
        if state is None:
            state = torch.zeros(B, H, D, D, dtype=dtype, device=device)

        # Time shift: compute shifted difference
        x = hidden_states
        xx = self.time_shift(x) - x

        # Compute mixed features for each projection
        # xr = x + xx * self.x_r, etc.
        xr = x + xx * self.x_r
        xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        xa = x + xx * self.x_a
        xg = x + xx * self.x_g

        # Project to r, k, v
        r = self.receptance(xr)  # (B, T, C)
        k = self.key(xk)         # (B, T, C)
        v = self.value(xv)       # (B, T, C)

        # Compute decay w with LoRA and soft-clamping
        # w = -softplus(-(w0 + tanh(xw @ w1) @ w2)) - 0.5
        w_lora = (torch.tanh(xw @ self.w1) @ self.w2).view(B, T, H, D)
        w = self.w0 + w_lora
        w = -F.softplus(-w) - 0.5  # Ensures w < -0.5, so exp(w) < ~0.6

        # Compute attention scaling a with LoRA and sigmoid
        a_lora = ((xa @ self.a1) @ self.a2).view(B, T, H, D)
        a = torch.sigmoid(self.a0 + a_lora)

        # Compute gate g with LoRA and sigmoid
        g = torch.sigmoid(xg @ self.g1) @ self.g2  # (B, T, C)

        # Reshape for multi-head processing: (B, T, C) -> (B, H, T, D)
        r = r.view(B, T, H, D).transpose(1, 2)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)
        w = w.transpose(1, 2)  # Already (B, T, H, D) -> (B, H, T, D)
        a = a.transpose(1, 2)

        # Normalize keys (L2 normalization per head)
        k_norm = F.normalize(k, p=2, dim=-1)

        # Scale keys: k = k * (1 + (a - 1) * k_a)
        k_scaled = k_norm * (1.0 + (a - 1.0) * self.k_a.view(1, H, 1, D))

        # Compute b (negative normalized k scaled by k_k) and a_out (b * a)
        # In RWKV7: b = -kk, a_out = kk * a where kk = normalize(k) * k_k
        kk = k_norm * self.k_k.view(1, H, 1, D)
        b_param = -kk
        a_param = kk * a

        # Apply decay (exp) to w for the recurrence
        w_exp = torch.exp(w)

        # Run the RWKV7 recurrence kernel
        # state_{t+1} = state_t * diag(w) + (state_t @ a) * b^T + k * v^T
        # output_t = state_{t+1} @ r
        out = rwkv7_forward_triton_block(
            r=r.contiguous(),
            w=w_exp.contiguous(),
            k=k_scaled.contiguous(),
            v=v.contiguous(),
            a=a_param.contiguous(),
            b=b_param.contiguous(),
            s0=state.contiguous(),
        )

        # Reshape output: (B, H, T, D) -> (B, T, H, D) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # Apply group normalization
        out = self.ln_x(out.transpose(1, 2)).transpose(1, 2)

        # Add receptance-key interaction (residual correction)
        # out = out + r_k * (r * k).sum(dim=-1, keepdim=True)
        r_flat = r.transpose(1, 2).contiguous().view(B, T, C)
        k_flat = k_scaled.transpose(1, 2).contiguous().view(B, T, C)
        rk = (r_flat.view(B, T, H, D) * k_flat.view(B, T, H, D)).sum(dim=-1, keepdim=True)
        out = out + (rk * self.r_k.view(1, 1, H, D)).view(B, T, C)

        # Apply output gating
        out = self.output(out * g)

        # Compute final state if needed
        final_state = None
        if return_state:
            # The state after processing all T tokens
            # This would require modifying the kernel to return final state
            # For now, we approximate by running one more step or returning input state
            # TODO: Add kernel support for returning final state
            final_state = state

        return out, final_state


class RWKV7Block(nn.Module):
    """
    A complete RWKV7 block with time mixing and channel mixing (FFN).

    Args:
        hidden_size: Model hidden dimension
        num_heads: Number of attention heads
        intermediate_size: FFN intermediate dimension (default: 4 * hidden_size)
        layer_idx: Layer index
        num_layers: Total number of layers
        dtype: Parameter dtype
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int = None,
        layer_idx: int = 0,
        num_layers: int = 12,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        intermediate_size = intermediate_size or hidden_size * 4

        # Layer norms (pre-norm architecture)
        self.ln1 = nn.LayerNorm(hidden_size, eps=1e-5, dtype=dtype)
        self.ln2 = nn.LayerNorm(hidden_size, eps=1e-5, dtype=dtype)

        # Time mixing (attention equivalent)
        self.time_mix = RWKV7TimeMix(
            hidden_size=hidden_size,
            num_heads=num_heads,
            layer_idx=layer_idx,
            num_layers=num_layers,
            dtype=dtype,
        )

        # Channel mixing (FFN)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype),
            nn.GELU(),
            nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        state: torch.Tensor = None,
        return_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Forward pass of the RWKV7 block.

        Args:
            hidden_states: Input tensor of shape (B, T, C)
            state: Optional time mixing state
            return_state: Whether to return the final state

        Returns:
            output: Output tensor of shape (B, T, C)
            state: Final state if return_state=True
        """
        # Time mixing with residual
        residual = hidden_states
        hidden_states = self.ln1(hidden_states)
        hidden_states, state = self.time_mix(hidden_states, state, return_state)
        hidden_states = residual + hidden_states

        # Channel mixing with residual
        residual = hidden_states
        hidden_states = self.ln2(hidden_states)
        hidden_states = residual + self.ffn(hidden_states)

        return hidden_states, state
