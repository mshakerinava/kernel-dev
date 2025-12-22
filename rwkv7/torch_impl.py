import torch

def rwkv7_forward_torch(r, w, k, v, a, b, s0):
    """
    PyTorch reference implementation of the RWKV7 layer.
    
    This implementation uses a sequential loop over time steps and standard PyTorch operations.
    It serves as a correctness baseline for optimized Triton/JAX kernels.
    
    Args:
        r:  (B, H, T, D) Receptance
        w:  (B, H, T, D) Decay
        k:  (B, H, T, D) Replacement key
        v:  (B, H, T, D) Value
        a:  (B, H, T, D) Removal key
        b:  (B, H, T, D) In-context learning rate
        s0: (B, H, D, D) Initial state matrix
        
    Returns:
        out: (B, H, T, D) Output tensor
    """
    B, H, T, D = r.shape
    state = s0.clone()
    out = torch.zeros_like(r)
    
    for t in range(T):
        # 1. Update term from a and b
        # sab = (state @ a_t) * b_t^T (outer product-like interaction)
        # Dimensions: state (B,H,D,D), a (B,H,D), b (B,H,D)
        # Using einsum: 'bhik' (state) * 'bhk' (a) * 'bhj' (b) -> 'bhij'
        sab = torch.einsum('bhik,bhk,bhj->bhij', state, a[:, :, t], b[:, :, t])
        
        # 2. Update state
        # S_{t+1} = S_t @ diag(w_t) + sab + v_t k_t^T
        # k_t v_t^T is outer product of k and v
        state = state * w[:, :, t, None, :] + sab + torch.einsum('bhj,bhi->bhij', k[:, :, t], v[:, :, t])
        
        # 3. Compute output
        # out_t = r_t @ state
        # 'bhj' (r) * 'bhij' (state) -> 'bhi' (out)
        out[:, :, t] = torch.einsum('bhj,bhij->bhi', r[:, :, t], state)
        
    return out
