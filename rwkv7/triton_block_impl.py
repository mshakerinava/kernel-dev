import torch
import triton
import triton.language as tl


def get_autotune_configs():
    """Generate autotuning configurations for different block sizes."""
    configs = []
    for BS in [32, 64, 128]:
        for num_warps in [4, 8]:
            configs.append(
                triton.Config({'BS': BS}, num_warps=num_warps)
            )
    return configs


@triton.autotune(
    configs=get_autotune_configs(),
    key=['D', 'T'],
)
@triton.jit
def rwkv_forward_block_kernel(
    r_ptr, w_ptr, k_ptr, v_ptr, a_ptr, b_ptr, S_ptr, out_ptr,
    T: tl.constexpr, D: tl.constexpr, BS: tl.constexpr,
    USE_FP32_STATE: tl.constexpr,
):
    """
    Block-parallel Triton kernel for RWKV7 forward pass.

    Splits the D rows of the state matrix into blocks of size BS.
    Each program handles the state evolution of a block of rows.

    Grid: (B * H * num_blocks,) where num_blocks = D // BS

    Supports both FP32 and BF16 inputs. When USE_FP32_STATE=True, state
    accumulation is done in FP32 for better numerical stability with BF16 inputs.
    """
    pid = tl.program_id(0)
    num_blocks = D // BS

    # Decompose pid into (batch*head, row_block)
    pid_bh = pid // num_blocks
    block_idx = pid % num_blocks
    row_start = block_idx * BS

    # Calculate base pointers for this (batch, head) pair
    r_base = r_ptr + pid_bh * D * T
    w_base = w_ptr + pid_bh * D * T
    k_base = k_ptr + pid_bh * D * T
    v_base = v_ptr + pid_bh * D * T
    a_base = a_ptr + pid_bh * D * T
    b_base = b_ptr + pid_bh * D * T
    S_base = S_ptr + pid_bh * D * D
    out_base = out_ptr + pid_bh * D * T

    # Offsets
    offsets_bs = tl.arange(0, BS)  # [0, 1, ..., BS-1]
    offsets_d = tl.arange(0, D)    # [0, 1, ..., D-1]
    row_offsets = row_start + offsets_bs  # Actual row indices for this block

    # Load initial state block: S[row_start:row_start+BS, :] with shape (BS, D)
    # S is stored row-major: S[i, j] at offset i*D + j
    state_block = tl.load(S_base + row_offsets[:, None] * D + offsets_d[None, :])

    # Convert state to FP32 for accumulation if needed
    if USE_FP32_STATE:
        state_block = state_block.to(tl.float32)

    # Pointers that advance each timestep
    r_cur = r_base
    w_cur = w_base
    k_cur = k_base
    v_cur = v_base
    a_cur = a_base
    b_cur = b_base
    out_cur = out_base

    for t in range(T):
        # --- Load inputs for step t ---
        # r_t: full (D,) vector needed for output computation
        r_t = tl.load(r_cur + offsets_d)  # (D,)

        # w_t: full (D,) vector for diagonal scaling
        w_t = tl.load(w_cur + offsets_d)  # (D,)

        # k_t: full (D,) as row vector (1, D) for outer product
        k_t = tl.load(k_cur + offsets_d[None, :])  # (1, D)

        # v_t: only BS elements for this row block, as column vector (BS, 1)
        v_block = tl.load(v_cur + row_offsets[:, None])  # (BS, 1)

        # a_t: full (D,) as column vector (D, 1) for state @ a_t
        a_t = tl.load(a_cur + offsets_d[:, None])  # (D, 1)

        # b_t: full (D,) as row vector (1, D) for broadcasting
        b_t = tl.load(b_cur + offsets_d[None, :])  # (1, D)

        # Convert to FP32 for computation if using FP32 state
        if USE_FP32_STATE:
            r_t = r_t.to(tl.float32)
            w_t = w_t.to(tl.float32)
            k_t = k_t.to(tl.float32)
            v_block = v_block.to(tl.float32)
            a_t = a_t.to(tl.float32)
            b_t = b_t.to(tl.float32)

        # --- Compute State Update ---
        # sab = (state_block @ a_t) * b_t
        # state_block (BS, D) @ a_t (D, 1) -> (BS, 1)
        # (BS, 1) * b_t (1, D) -> (BS, D)
        sab = tl.dot(state_block, a_t) * b_t

        # kv_block = v_block * k_t (Outer product for this row block)
        # (BS, 1) * (1, D) -> (BS, D)
        kv_block = v_block * k_t

        # State update: S_{t+1} = S_t * diag(w_t) + sab + kv
        # state_block (BS, D) * w_t (1, D) -> (BS, D)
        state_block = state_block * w_t[None, :] + sab + kv_block

        # --- Compute Output ---
        # out_block = state_block @ r_t
        # state_block (BS, D) @ r_t (D, 1) -> (BS, 1)
        out_block = tl.dot(state_block, r_t[:, None])

        # --- Store Result ---
        tl.store(out_cur + row_offsets[:, None], out_block)

        # --- Advance pointers ---
        r_cur += D
        w_cur += D
        k_cur += D
        v_cur += D
        a_cur += D
        b_cur += D
        out_cur += D


def rwkv7_forward_triton_block(r, w, k, v, a, b, s0, use_fp32_state=None):
    """
    Block-parallel Triton implementation with autotuning.

    Splits state matrix rows into blocks for parallel processing.
    Block size is automatically tuned based on D and T.

    Args:
        r, k, v, a, b: (B, H, T, D)
        w: (B, H, T, D)
        s0: (B, H, D, D)
        use_fp32_state: If True, accumulate state in FP32. If None, auto-detect
                        based on input dtype (True for bf16/fp16, False for fp32).

    Returns:
        out: (B, H, T, D)
    """
    B, H, T, D = k.shape

    # Auto-detect whether to use FP32 state accumulation
    if use_fp32_state is None:
        use_fp32_state = r.dtype in (torch.bfloat16, torch.float16)

    out = torch.empty_like(r)

    # Ensure inputs are contiguous for proper pointer math
    r, w, k, v, a, b = [x.contiguous() for x in [r, w, k, v, a, b]]
    s0 = s0.contiguous()

    # Grid function that adapts to autotuned BS
    def grid(meta):
        num_blocks = D // meta['BS']
        return (B * H * num_blocks,)

    rwkv_forward_block_kernel[grid](
        r, w, k, v, a, b, s0, out,
        T=T, D=D,
        USE_FP32_STATE=use_fp32_state,
    )

    return out
