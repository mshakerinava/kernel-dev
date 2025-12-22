import torch
from .lrnn_triton import lrnn_triton

def rwkv7_lrnn(r, w, k, v, a, b, s0):
    """
    RWKV7 implementation using the generic LRNN kernel.
    
    Args:
        r, w, k, v, a, b: (B, H, T, D)
        s0: (B, H, D, D) - Initial state
        
    Returns:
        y: (B, H, T, D) - Output
    """
    B, H, T, D = w.shape
    
    # --- 1. Construct LRNN Parameters ---
    
    # A_t = diag(w_t) + b_t @ a_t.T
    # Note: RWKV7 logic in kernel was `state * w_t + sab`. `sab = (state @ a) * b_t`.
    # Transposed (column vector x): x_new = (diag(w) + b @ a.T) x.
    # Dimensions:
    # w: (B, H, T, D) -> diag -> (B, H, T, D, D)
    # b: (B, H, T, D) -> (B, H, T, D, 1)
    # a: (B, H, T, D) -> (B, H, T, 1, D)
    # b @ a.T -> (B, H, T, D, D)
    
    w_diag = torch.diag_embed(w)
    ba = torch.matmul(b.unsqueeze(-1), a.unsqueeze(-2))
    A_shared = w_diag + ba # (B, H, T, D, D)
    
    # Expand A to match the "batch of D vectors" structure.
    # We treat each of the D rows of the state matrix as an independent LRNN state vector x.
    # There are B*H*D such vectors.
    # A is shared across the D vectors of the same head.
    # A_shared: (B, H, T, D, D) -> (B, H, 1, T, D, D) -> expand -> (B, H, D, T, D, D)
    # Then flatten B, H, D. And add dummy H=1 for lrnn_triton expectation.
    # lrnn_triton expects (B, H, T, Dx, Dx).
    # here B_lrnn = B*H*D, H_lrnn = 1.
    
    A_lrnn = A_shared.unsqueeze(2).expand(B, H, D, T, D, D).reshape(B*H*D, 1, T, D, D)
    
    # beta_t = v_{t, i} * k_t
    # v.unsqueeze(-1) * k.unsqueeze(-2) -> (B, H, T, D(row), D(vec))
    # Permute to (B, H, D(row), T, D(vec)).
    # Flatten -> (B*H*D, 1, T, D)
    
    beta_lrnn = (v.unsqueeze(-1) * k.unsqueeze(-2)).permute(0, 1, 3, 2, 4).reshape(B*H*D, 1, T, D)
    
    # C_lrnn -> (B*H*D, 1, T, 1, D)
    
    C_lrnn = r.unsqueeze(-2).unsqueeze(2).expand(B, H, D, T, 1, D).reshape(B*H*D, 1, T, 1, D)
    
    # d_bias = 0
    # Shape (B*H*D, 1, T, 1)
    d_lrnn = torch.zeros(B*H*D, 1, T, 1, device=w.device, dtype=w.dtype)
    
    # x0
    # s0: (B, H, D, D).
    # Flatten to (B*H*D, 1, D).
    x0_lrnn = s0.reshape(B*H*D, 1, D)
    
    # --- 2. Call LRNN ---
    # y_out: (B*H*D, 1, T, 1)
    # x_out: (B*H*D, 1, T, D) (states)
    y_out_raw = lrnn_triton(A_lrnn, beta_lrnn, C_lrnn, d_lrnn, x0_lrnn)
    
    # --- 3. Reshape Output ---
    # y_out_raw: (B*H*D, 1, T, 1) -> (B, H, D, T)
    # We want (B, H, T, D).
    # Reshape to (B, H, D, T). (Dropping dummy H=1 and D_y=1)
    # Permute to (B, H, T, D).
    
    y_out = y_out_raw.reshape(B, H, D, T).permute(0, 1, 3, 2)
    
    return y_out
