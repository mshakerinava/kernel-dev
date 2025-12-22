import torch
import triton
import triton.language as tl


@triton.jit
def rwkv_forward_kernel(r, w, k, v, a, b, S, out, T: tl.constexpr, d: tl.constexpr):
    """
    Triton kernel for RWKV7 forward pass.
    
    Operates on a single sequence (Batch, Head) index determined by program_id(0).
    Iterates sequentially over T steps, keeping the state in registers/shared memory.
    """
    pid_bh = tl.program_id(0).to(tl.int64)
    
    # Calculate pointers
    r_ptr = r + pid_bh * d * T
    w_ptr = w + pid_bh * d * T
    k_ptr = k + pid_bh * d * T
    v_ptr = v + pid_bh * d * T
    a_ptr = a + pid_bh * d * T
    b_ptr = b + pid_bh * d * T
    S_ptr = S + pid_bh * d * d
    out_ptr = out + pid_bh * d * T
    
    offsets_d = tl.arange(0, d) # d must be a power of 2
    
    # Load initial state
    # (D, D) matrix
    state = tl.load(S_ptr + offsets_d[:, None] * d + offsets_d[None, :]).to(tl.float32)
    
    for t in range(T):
        # --- Load inputs for step t ---
        r_t = tl.load(r_ptr + offsets_d).to(tl.float32)
        w_t = tl.load(w_ptr + offsets_d).to(tl.float32) # (D,) vector now
        k_t = tl.load(k_ptr + offsets_d[None, :]).to(tl.float32) # (1, D)
        v_t = tl.load(v_ptr + offsets_d[:, None]).to(tl.float32) # (D, 1)
        a_t = tl.load(a_ptr + offsets_d[:, None]).to(tl.float32) # (D, 1)
        b_t = tl.load(b_ptr + offsets_d[None, :]).to(tl.float32) # (1, D)
        
        # --- Compute State Update ---
        # sab = (state @ a) * b_t
        # state (D,D) @ a (D,1) -> (D,1)
        # (D,1) * b_t (1,D) -> (D,D) via broadcasting
        sab = tl.dot(state, a_t) * b_t
        
        # kv = v_t * k_t (Outer product)
        # (D,1) * (1,D) -> (D,D) via broadcasting
        kv = v_t * k_t
        
        # State update: S_{t+1} = S_t * diag(w_t) + sab + kv
        # S_t (D,D) * w_t (D) -> Broadcast columns
        state = state * w_t[None, :] + sab + kv
        
        # --- Compute Output ---
        # out_val = S_{t+1} @ r_t^T (Note: r_t loaded as row vector (D,))
        # Using S @ r_t (as column vector)
        # state (D, D) @ r_t (D, 1) -> (D, 1)
        out_val = tl.dot(state, r_t[:, None]) 
        
        # --- Store Result ---
        # --- Store Result ---
        tl.store(out_ptr + offsets_d[:, None], out_val.to(out_ptr.dtype.element_ty))
        
        # --- Advance pointers ---
        r_ptr += d
        w_ptr += d
        k_ptr += d
        v_ptr += d
        a_ptr += d
        b_ptr += d
        out_ptr += d


def rwkv7_forward_triton(r, w, k, v, a, b, s0):
    """
    Triton implementation helper function.
    Launches the RWKV7 kernel.
    
    Args:
        r, k, v, a, b: (B, H, T, D)
        w: (B, H, T, D)
        s0: (B, H, D, D)    
    """
    B, H, T, D = k.shape
    out = torch.empty_like(r)
    
    # Ensure inputs are contiguous for proper pointer math
    r, w, k, v, a, b = [x.contiguous() for x in [r, w, k, v, a, b]]
    s0 = s0.contiguous()
    
    # Grid: One kernel per (Batch * Head) sequence
    grid = (B * H,)
    rwkv_forward_kernel[grid](r, w, k, v, a, b, s0, out, T=T, d=D)
    
    return out


@triton.jit
def rwkv_backward_kernel(
    r, w, k, v, a, b, s0, dout,
    dr, dw, dk, dv, da, db, ds0,
    states,  # workspace buffer (B*H, T+1, D, D)
    T: tl.constexpr, d: tl.constexpr
):
    """
    Triton kernel for RWKV7 backward pass.

    Two-phase approach:
    1. Forward pass to reconstruct and store all intermediate states
    2. Backward pass to compute gradients
    """
    pid_bh = tl.program_id(0).to(tl.int64)

    # Calculate pointers for inputs
    r_ptr = r + pid_bh * d * T
    w_ptr = w + pid_bh * d * T
    k_ptr = k + pid_bh * d * T
    v_ptr = v + pid_bh * d * T
    a_ptr = a + pid_bh * d * T
    b_ptr = b + pid_bh * d * T
    s0_ptr = s0 + pid_bh * d * d
    dout_ptr = dout + pid_bh * d * T

    # Calculate pointers for outputs
    dr_ptr = dr + pid_bh * d * T
    dw_ptr = dw + pid_bh * d * T
    dk_ptr = dk + pid_bh * d * T
    dv_ptr = dv + pid_bh * d * T
    da_ptr = da + pid_bh * d * T
    db_ptr = db + pid_bh * d * T
    ds0_ptr = ds0 + pid_bh * d * d

    # States buffer: (B*H, T+1, D, D)
    states_ptr = states + pid_bh * (T + 1) * d * d

    offsets_d = tl.arange(0, d)

    # ========== Phase 1: Forward pass to store states ==========
    state = tl.load(s0_ptr + offsets_d[:, None] * d + offsets_d[None, :]).to(tl.float32)

    # Store initial state (states[0])
    tl.store(states_ptr + offsets_d[:, None] * d + offsets_d[None, :], state)

    for t in range(T):
        r_t = tl.load(r_ptr + t * d + offsets_d).to(tl.float32)
        w_t = tl.load(w_ptr + t * d + offsets_d).to(tl.float32)
        k_t = tl.load(k_ptr + t * d + offsets_d[None, :]).to(tl.float32)
        v_t = tl.load(v_ptr + t * d + offsets_d[:, None]).to(tl.float32)
        a_t = tl.load(a_ptr + t * d + offsets_d[:, None]).to(tl.float32)
        b_t = tl.load(b_ptr + t * d + offsets_d[None, :]).to(tl.float32)

        sab = tl.dot(state, a_t) * b_t
        kv = v_t * k_t
        state = state * w_t[None, :] + sab + kv

        # Store state at t+1: states[t+1]
        state_offset = (t + 1) * d * d
        tl.store(states_ptr + state_offset + offsets_d[:, None] * d + offsets_d[None, :], state)

    # ========== Phase 2: Backward pass ==========
    # Initialize gradient state dS = zeros
    dS = tl.zeros((d, d), dtype=tl.float32)

    for t_rev in range(T):
        t = T - 1 - t_rev  # t goes from T-1 down to 0

        # Load inputs for this timestep
        r_t = tl.load(r_ptr + t * d + offsets_d).to(tl.float32)
        w_t = tl.load(w_ptr + t * d + offsets_d).to(tl.float32)
        k_t = tl.load(k_ptr + t * d + offsets_d).to(tl.float32)
        v_t = tl.load(v_ptr + t * d + offsets_d).to(tl.float32)
        a_t = tl.load(a_ptr + t * d + offsets_d).to(tl.float32)
        b_t = tl.load(b_ptr + t * d + offsets_d).to(tl.float32)
        dout_t = tl.load(dout_ptr + t * d + offsets_d).to(tl.float32)

        # Load states: S_{t+1} and S_t
        S_next_offset = (t + 1) * d * d
        S_curr_offset = t * d * d
        S_next = tl.load(states_ptr + S_next_offset + offsets_d[:, None] * d + offsets_d[None, :]).to(tl.float32)
        S_curr = tl.load(states_ptr + S_curr_offset + offsets_d[:, None] * d + offsets_d[None, :]).to(tl.float32)

        # Contribution to dS from output: out_t = S_{t+1} @ r_t
        # dS += dout_t[:, None] @ r_t[None, :] (outer product)
        dS += dout_t[:, None] * r_t[None, :]

        # dr_t = S_{t+1}^T @ dout_t
        # S_next is (D, D), dout_t is (D,)
        # S_next^T @ dout_t = (dout_t^T @ S_next)^T
        dr_t = tl.dot(tl.trans(S_next), dout_t[:, None])
        tl.store(dr_ptr + t * d + offsets_d[:, None], dr_t)

        # Recompute sa = S_curr @ a_t for gradient computation
        sa = tl.dot(S_curr, a_t[:, None])  # (D, 1)

        # dw_t = sum over rows of (dS * S_curr) for each column
        # dw_t[j] = sum_i dS[i,j] * S_curr[i,j]
        dw_t = tl.sum(dS * S_curr, axis=0)  # (D,)
        tl.store(dw_ptr + t * d + offsets_d, dw_t)

        # For sab = (S_curr @ a_t) * b_t = sa * b_t (broadcasting)
        # dsa = dS @ b_t (sum over columns weighted by b_t)
        dsa = tl.dot(dS, b_t[:, None])  # (D, 1)

        # db_t = sa^T @ dS = sum over rows of (dS * sa)
        # db_t[j] = sum_i dS[i,j] * sa[i]
        db_t = tl.sum(dS * sa, axis=0)  # (D,)
        tl.store(db_ptr + t * d + offsets_d, db_t)

        # da_t = S_curr^T @ dsa
        da_t = tl.dot(tl.trans(S_curr), dsa)  # (D, 1)
        tl.store(da_ptr + t * d + offsets_d[:, None], da_t)

        # For kv = v_t @ k_t^T
        # dv_t = dS @ k_t
        dv_t = tl.dot(dS, k_t[:, None])  # (D, 1)
        tl.store(dv_ptr + t * d + offsets_d[:, None], dv_t)

        # dk_t = v_t^T @ dS = sum over rows of (dS * v_t)
        # dk_t[j] = sum_i dS[i,j] * v_t[i]
        dk_t = tl.sum(dS * v_t[:, None], axis=0)  # (D,)
        tl.store(dk_ptr + t * d + offsets_d, dk_t)

        # Propagate dS back to dS_t
        # dS_t = dS * w_t (broadcast) + dsa @ a_t^T
        dS = dS * w_t[None, :] + dsa * a_t[None, :]

    # Store ds0
    tl.store(ds0_ptr + offsets_d[:, None] * d + offsets_d[None, :], dS)


def rwkv7_backward_triton(r, w, k, v, a, b, s0, dout):
    """
    Triton implementation of RWKV7 backward pass.

    Args:
        r, w, k, v, a, b: (B, H, T, D) - inputs from forward
        s0: (B, H, D, D) - initial state
        dout: (B, H, T, D) - gradient of loss w.r.t. output

    Returns:
        Gradients w.r.t. all inputs: dr, dw, dk, dv, da, db, ds0
    """
    B, H, T, D = r.shape

    # Ensure inputs are contiguous
    r, w, k, v, a, b = [x.contiguous() for x in [r, w, k, v, a, b]]
    s0 = s0.contiguous()
    dout = dout.contiguous()

    # Allocate output gradients
    dr = torch.empty_like(r)
    dw = torch.empty_like(w)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    da = torch.empty_like(a)
    db = torch.empty_like(b)
    ds0 = torch.empty_like(s0)

    # Allocate workspace for states: (B*H, T+1, D, D)
    states = torch.empty(B * H, T + 1, D, D, device=r.device, dtype=r.dtype)

    grid = (B * H,)
    rwkv_backward_kernel[grid](
        r, w, k, v, a, b, s0, dout,
        dr, dw, dk, dv, da, db, ds0,
        states,
        T=T, d=D
    )

    return dr, dw, dk, dv, da, db, ds0


class RWKV7TritonFunction(torch.autograd.Function):
    """
    Autograd Function for RWKV7 Triton implementation.
    Enables automatic differentiation with custom forward/backward kernels.
    """

    @staticmethod
    def forward(ctx, r, w, k, v, a, b, s0):
        out = rwkv7_forward_triton(r, w, k, v, a, b, s0)
        ctx.save_for_backward(r, w, k, v, a, b, s0)
        return out

    @staticmethod
    def backward(ctx, dout):
        r, w, k, v, a, b, s0 = ctx.saved_tensors
        dr, dw, dk, dv, da, db, ds0 = rwkv7_backward_triton(r, w, k, v, a, b, s0, dout)
        return dr, dw, dk, dv, da, db, ds0


def rwkv7_triton(r, w, k, v, a, b, s0):
    """
    RWKV7 forward pass with autograd support via Triton kernels.

    Args:
        r, w, k, v, a, b: (B, H, T, D)
        s0: (B, H, D, D)

    Returns:
        out: (B, H, T, D)
    """
    return RWKV7TritonFunction.apply(r, w, k, v, a, b, s0)
