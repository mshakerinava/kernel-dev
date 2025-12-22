import jax
import jax.numpy as jnp
from jax.lax import associative_scan

def compose(lhs, rhs):
    """
    Composes two affine transformations (M, X) for associative scan.
    
    Given:
        lhs = (M0, X0) corresponding to y = M0 @ x + X0
        rhs = (M1, X1) corresponding to z = M1 @ y + X1
        
    The composition is:
        z = M1 @ (M0 @ x + X0) + X1
          = (M1 @ M0) @ x + (M1 @ X0 + X1)
          
    Args:
        lhs: Tuple (M0, X0)
        rhs: Tuple (M1, X1)
        
    Returns:
        Tuple (M_composed, X_composed)
    """
    M0, X0 = lhs
    M1, X1 = rhs
    return (M1 @ M0, M1 @ X0 + X1)

def rwkv7_forward_jax(r, w, k, v, a, b, s0):
    """
    JAX implementation of the RWKV7 layer using parallel associative scan.
    
    This implementation converts the sequential recurrence:
        S_{t+1} = S_t (w_t I + a_t b_t^T) + k_t v_t^T
    into an associative scan form by operating on the transposed state Y = S^T.
    
    Args:
        r:  (B, H, T, D) Receptance
        w:  (B, H, T, D) Decay
        k:  (B, H, T, D) Key
        v:  (B, H, T, D) Value
        a:  (B, H, T, D) In-context decay factor a
        b:  (B, H, T, D) In-context decay factor b
        s0: (B, H, D, D) Initial state matrix
        
    Returns:
        out: (B, H, T, D) Output tensor
    """
    # Map over Batch (axis 0) and Head (axis 1)
    return jax.vmap(jax.vmap(_rwkv7_forward_single))(r, w, k, v, a, b, s0)

def _rwkv7_forward_single(r, w, k, v, a, b, s0):
    """
    Single sequence RWKV7 forward pass.
    
    Args:
        r, k, v, a, b: (T, D)
        w: (T, D)
        s0: (D, D)
    """
    T, D = k.shape
    
    # Mathematical Transformation:
    # We track Y_t = S_t^T.
    # The update rule for S is: S_{t+1} = S_t @ diag(w_t) + a_t b_t^T + k_t v_t^T
    # Transposing gives: Y_{t+1} = diag(w_t) @ Y_t + b_t a_t^T + v_t k_t^T
    # This is an affine transformation Y_{t+1} = M_t @ Y_t + X_t
    
    # 1. Construct M_t = diag(w_t) + b_t a_t^T
    eye = jnp.eye(D, dtype=w.dtype)
    M_w = w[:, :, None] * eye[None, :, :]  # (T, D, D) - w is on diagonal
    M_ba = jnp.einsum('td,te->tde', b, a)     # (T, D, D)
    M = M_w + M_ba
    
    # 2. Construct X_t = v_t k_t^T (Note: k and v are swapped relative to S update because of transpose)
    X = jnp.einsum('td,te->tde', k, v)        # (T, D, D)
    
    # 3. Parallel Associative Scan
    # Computes prefix compositions (M_acc[t], X_acc[t]) which transform Y_0 to Y_{t+1}
    M_acc, X_acc = associative_scan(compose, (M, X), axis=0)
    
    # 4. Compute State Y_{t+1} at each step
    # Y_{t+1} = M_acc[t] @ Y_0 + X_acc[t]
    Y_0 = s0.T
    Y_out = jnp.einsum('tde,ed->tde', M_acc, Y_0) + X_acc
    
    # 5. Compute Output
    # The output is out_t = S_{t+1}^T @ r_t = Y_{t+1} @ r_t
    # Y_out[t] is (D, D), r[t] is (D,)
    out = jnp.einsum('tde,td->te', Y_out, r)
    
    return out
