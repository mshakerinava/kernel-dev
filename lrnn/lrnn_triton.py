import torch
import triton
import triton.language as tl


@triton.jit
def lrnn_forward_kernel(A, b, C, d, x0, x, y, T, d_x: tl.constexpr, d_y: tl.constexpr, d_x_pow2: tl.constexpr, d_y_pow2: tl.constexpr):
    """
    Triton kernel for LRNN forward pass.
    
    Operates on a single sequence (Batch, Head) index determined by program_id(0).
    Iterates sequentially over T steps, keeping the state in registers/shared memory.

    Args:
        A:  (B, H, T, D_x, D_x) transition matrix
        b:  (B, H, T, D_x)      transition bias
        C:  (B, H, T, D_y, D_x) output matrix
        d:  (B, H, T, D_y)      output bias
        x0: (B, H, D_x)         initial state
        x:  (B, H, T, D_x)      state
        y:  (B, H, T, D_y)      output
    """
    pid_bh = tl.program_id(0).to(tl.int64)
    
    # Calculate pointers
    A_ptr = A + pid_bh * (T * d_x * d_x)
    b_ptr = b + pid_bh * (T * d_x)
    C_ptr = C + pid_bh * (T * d_y * d_x)
    d_ptr = d + pid_bh * (T * d_y)
    x0_ptr = x0 + pid_bh * d_x
    x_ptr = x + pid_bh * (T * d_x)
    y_ptr = y + pid_bh * (T * d_y)
    
    offsets_d_x = tl.arange(0, d_x_pow2)
    offsets_d_y = tl.arange(0, d_y_pow2)

    # Load initial state
    # (D, 1) vector
    x_t = tl.load(x0_ptr + offsets_d_x[:, None], mask=offsets_d_x[:, None] < d_x).to(tl.float32)
    
    for t in range(T):
        # --- Load inputs for step t ---
        A_t = tl.load(A_ptr + offsets_d_x[:, None] * d_x + offsets_d_x[None, :], mask=(offsets_d_x[:, None] < d_x) & (offsets_d_x[None, :] < d_x)).to(tl.float32)
        b_t = tl.load(b_ptr + offsets_d_x, mask=offsets_d_x < d_x).to(tl.float32)
        C_t = tl.load(C_ptr + offsets_d_y[:, None] * d_x + offsets_d_x[None, :], mask=(offsets_d_y[:, None] < d_y) & (offsets_d_x[None, :] < d_x)).to(tl.float32)
        d_t = tl.load(d_ptr + offsets_d_y, mask=offsets_d_y < d_y).to(tl.float32)
        
        # --- Compute State Update ---
        # x_t = tl.dot(A_t, x_t) + b_t[:, None]
        x_t = tl.sum(A_t * tl.trans(x_t), axis=1)[:, None] + b_t[:, None]
        
        # --- Compute Output ---
        # y_t = tl.dot(C_t, x_t) + d_t[:, None]
        y_t = tl.sum(C_t * tl.trans(x_t), axis=1)[:, None] + d_t[:, None]
        
        # --- Store Result ---
        tl.store(x_ptr + offsets_d_x[:, None], x_t, mask=offsets_d_x[:, None] < d_x)
        tl.store(y_ptr + offsets_d_y[:, None], y_t, mask=offsets_d_y[:, None] < d_y)
        
        # --- Advance pointers ---
        A_ptr += d_x * d_x
        b_ptr += d_x
        C_ptr += d_y * d_x
        d_ptr += d_y
        x_ptr += d_x
        y_ptr += d_y



@triton.jit
def lrnn_backward_kernel(
    A, b, C, d_bias, x0, x, dy,
    dA, db, dC, dd, dx0,
    T, d_x: tl.constexpr, d_y: tl.constexpr, d_x_pow2: tl.constexpr, d_y_pow2: tl.constexpr
):
    """
    Triton kernel for LRNN backward pass.
    """
    pid_bh = tl.program_id(0).to(tl.int64)

    # Calculate pointers
    A_ptr = A + pid_bh * (T * d_x * d_x)
    b_ptr = b + pid_bh * (T * d_x)
    C_ptr = C + pid_bh * (T * d_y * d_x)
    d_ptr = d_bias + pid_bh * (T * d_y)
    x0_ptr = x0 + pid_bh * d_x
    x_ptr = x + pid_bh * (T * d_x)
    dy_ptr = dy + pid_bh * (T * d_y)

    dA_ptr = dA + pid_bh * (T * d_x * d_x)
    db_ptr = db + pid_bh * (T * d_x)
    dC_ptr = dC + pid_bh * (T * d_y * d_x)
    dd_ptr = dd + pid_bh * (T * d_y)
    dx0_ptr = dx0 + pid_bh * d_x

    offsets_d_x = tl.arange(0, d_x_pow2)
    offsets_d_y = tl.arange(0, d_y_pow2)

    # Initialize dx_next (gradient w.r.t state at t+1) to zeros
    dx_next = tl.zeros((d_x,), dtype=tl.float32)

    for t_rev in range(T):
        t = T - 1 - t_rev
        
        # Load inputs for step t
        dy_t = tl.load(dy_ptr + t * d_y + offsets_d_y, mask=offsets_d_y < d_y).to(tl.float32)
        x_t = tl.load(x_ptr + t * d_x + offsets_d_x, mask=offsets_d_x < d_x).to(tl.float32)
        
        # Load x_{t-1}. If t=0, load x0
        if t > 0:
            x_prev = tl.load(x_ptr + (t - 1) * d_x + offsets_d_x, mask=offsets_d_x < d_x).to(tl.float32)
        else:
            x_prev = tl.load(x0_ptr + offsets_d_x, mask=offsets_d_x < d_x).to(tl.float32)
            
        C_t = tl.load(C_ptr + t * (d_y * d_x) + offsets_d_y[:, None] * d_x + offsets_d_x[None, :], mask=(offsets_d_y[:, None] < d_y) & (offsets_d_x[None, :] < d_x)).to(tl.float32)
        A_t = tl.load(A_ptr + t * (d_x * d_x) + offsets_d_x[:, None] * d_x + offsets_d_x[None, :], mask=(offsets_d_x[:, None] < d_x) & (offsets_d_x[None, :] < d_x)).to(tl.float32)

        # dd[t] = dy[t]
        tl.store(dd_ptr + t * d_y + offsets_d_y, dy_t, mask=offsets_d_y < d_y)

        # dC[t] = dy[t] @ x[t].T
        dC_t = dy_t[:, None] * x_t[None, :]
        tl.store(dC_ptr + t * (d_y * d_x) + offsets_d_y[:, None] * d_x + offsets_d_x[None, :], dC_t, mask=(offsets_d_y[:, None] < d_y) & (offsets_d_x[None, :] < d_x))

        # dx[t] contribution from output: C[t].T @ dy[t]
        # dx_curr = tl.dot(tl.trans(C_t), dy_t[:, None]).reshape((d_x,))
        dx_curr = tl.sum(C_t * dy_t[:, None], axis=0)
        
        # Add gradient from next step: dx[t] += dx_next
        dx_curr = dx_curr + dx_next

        # db[t] = dx[t]
        tl.store(db_ptr + t * d_x + offsets_d_x, dx_curr, mask=offsets_d_x < d_x)

        # dA[t] = dx[t] @ x[t-1].T
        dA_t = dx_curr[:, None] * x_prev[None, :]
        tl.store(dA_ptr + t * (d_x * d_x) + offsets_d_x[:, None] * d_x + offsets_d_x[None, :], dA_t, mask=(offsets_d_x[:, None] < d_x) & (offsets_d_x[None, :] < d_x))

        # Compute dx[t-1] (to be used in next iteration): A[t].T @ dx[t]
        # dx_next = tl.dot(tl.trans(A_t), dx_curr[:, None]).reshape((d_x,))
        dx_next = tl.sum(A_t * dx_curr[:, None], axis=0)

    # Store dx0
    tl.store(dx0_ptr + offsets_d_x, dx_next, mask=offsets_d_x < d_x)


def lrnn_forward_triton(A, b, C, d, x0):
    B, H, T, Dx, _ = A.shape
    Dy = C.shape[3]
    
    # Check constraints ? (simplified for now)
    
    y = torch.empty((B, H, T, Dy), device=A.device, dtype=A.dtype)
    x = torch.empty((B, H, T, Dx), device=A.device, dtype=A.dtype)
    
    # Contiguous
    A = A.contiguous()
    b = b.contiguous()
    C = C.contiguous()
    d = d.contiguous()
    x0 = x0.contiguous()
    
    grid = (B * H,)
    lrnn_forward_kernel[grid](
        A, b, C, d, x0, x, y,
        T=T, d_x=Dx, d_y=Dy,
        d_x_pow2=triton.next_power_of_2(Dx),
        d_y_pow2=triton.next_power_of_2(Dy)
    )
    return y, x


def lrnn_backward_triton(A, b, C, d, x0, x, dy):
    B, H, T, Dx, _ = A.shape
    Dy = C.shape[3]
    
    A = A.contiguous()
    b = b.contiguous()
    C = C.contiguous()
    d = d.contiguous()
    x0 = x0.contiguous()
    x = x.contiguous()
    dy = dy.contiguous()
    
    dA = torch.empty_like(A)
    db = torch.empty_like(b)
    dC = torch.empty_like(C)
    dd = torch.empty_like(d)
    dx0 = torch.empty_like(x0)
    
    grid = (B * H,)
    lrnn_backward_kernel[grid](
        A, b, C, d, x0, x, dy,
        dA, db, dC, dd, dx0,
        T=T, d_x=Dx, d_y=Dy,
        d_x_pow2=triton.next_power_of_2(Dx),
        d_y_pow2=triton.next_power_of_2(Dy)
    )
    
    return dA, db, dC, dd, dx0


class LRNNFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, b, C, d, x0):
        y, x = lrnn_forward_triton(A, b, C, d, x0)
        ctx.save_for_backward(A, b, C, d, x0, x)
        return y

    @staticmethod
    def backward(ctx, dy):
        A, b, C, d, x0, x = ctx.saved_tensors
        dA, db, dC, dd, dx0 = lrnn_backward_triton(A, b, C, d, x0, x, dy)
        return dA, db, dC, dd, dx0


def lrnn_triton(A, b, C, d, x0):
    return LRNNFunction.apply(A, b, C, d, x0)
