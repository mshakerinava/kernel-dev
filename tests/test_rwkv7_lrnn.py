import torch
import torch.nn.functional as F
from lrnn.lrnn_triton import lrnn_triton

def lrnn_ref(A, b, C, d, x0):
    B, H, T, Dx, _ = A.shape
    Dy = C.shape[3]
    y = []
    x_t = x0.clone()
    for t in range(T):
        A_t = A[:, :, t]
        b_t = b[:, :, t]
        C_t = C[:, :, t]
        d_t = d[:, :, t]
        
        # x_t = A_t @ x_{t-1} + b_t
        # Operations are batched: (B, H, Dx, Dx) @ (B, H, Dx, 1) -> (B, H, Dx, 1)
        # But x_t is (B, H, Dx). Need to unsqueeze/squeeze or use matmul carefully.
        # A_t: (B, H, Dx, Dx)
        # x_t: (B, H, Dx) -> (B, H, Dx, 1)
        
        x_t_uns = x_t.unsqueeze(-1)
        x_next = torch.matmul(A_t, x_t_uns).squeeze(-1) + b_t
        x_t = x_next
        
        # y_t = C_t @ x_t + d_t
        # C_t: (B, H, Dy, Dx)
        x_t_uns = x_t.unsqueeze(-1) # Re-unsqueeze new state
        y_t = torch.matmul(C_t, x_t_uns).squeeze(-1) + d_t
        y.append(y_t)
        
    y = torch.stack(y, dim=2) # (B, H, T, Dy)
    return y

def test_lrnn(dtype=torch.float32):
    torch.manual_seed(42)
    B, H, T, Dx, Dy = 2, 2, 16, 16, 16
    device = "cuda"
    
    print(f"\n=== Testing dtype: {dtype} ===")
    
    # Initialize in float32 then cast, to ensure same values as float32 test
    # (though here we just init random)
    A = (torch.randn(B, H, T, Dx, Dx, device=device, dtype=torch.float32) * 0.1).to(dtype).detach().requires_grad_(True)
    b = (torch.randn(B, H, T, Dx, device=device, dtype=torch.float32) * 0.1).to(dtype).detach().requires_grad_(True)
    C = (torch.randn(B, H, T, Dy, Dx, device=device, dtype=torch.float32) * 0.1).to(dtype).detach().requires_grad_(True)
    d_bias = (torch.randn(B, H, T, Dy, device=device, dtype=torch.float32) * 0.1).to(dtype).detach().requires_grad_(True)
    x0 = (torch.randn(B, H, Dx, device=device, dtype=torch.float32) * 0.1).to(dtype).detach().requires_grad_(True)

    # Clone for ref (keep in float32 for reference computation to compare against "ideal")
    # OR run reference in same dtype?
    # Usually we want to compare against high precision reference.
    # But let's check if we want to match reference implementation doing operations in dtype.
    # For now, let's keep ref in float32 to check absolute error against "ground truth" math.
    
    A_ref = A.clone().detach().to(torch.float32).requires_grad_(True)
    b_ref = b.clone().detach().to(torch.float32).requires_grad_(True)
    C_ref = C.clone().detach().to(torch.float32).requires_grad_(True)
    d_ref_bias = d_bias.clone().detach().to(torch.float32).requires_grad_(True)
    x0_ref = x0.clone().detach().to(torch.float32).requires_grad_(True)

    print("Running Triton Forward...")
    y_triton = lrnn_triton(A, b, C, d_bias, x0)
    
    print("Running Ref Forward...")
    y_ref = lrnn_ref(A_ref, b_ref, C_ref, d_ref_bias, x0_ref)
    
    print("Testing Forward Correctness...")
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    if torch.allclose(y_triton.float(), y_ref, atol=tol):
        print("Forward: PASS")
    else:
        print("Forward: FAIL")
        print(f"Max diff: {(y_triton.float() - y_ref).abs().max().item()}")

    print("Running Backward...")
    loss = y_triton.float().sum() # Cast to float for sum to avoid overflow if any, though sum is safe
    loss.backward()
    
    loss_ref = y_ref.sum()
    loss_ref.backward()
    
    print("Testing Backward Correctness...")
    grads = {
        "A": (A.grad, A_ref.grad),
        "b": (b.grad, b_ref.grad),
        "C": (C.grad, C_ref.grad),
        "d": (d_bias.grad, d_ref_bias.grad),
        "x0": (x0.grad, x0_ref.grad)
    }
    
    all_pass = True
    tol_grad = 1e-3 if dtype == torch.float32 else 5e-2
    for name, (g_tri, g_ref) in grads.items():
        if g_tri is None:
            print(f"Backward {name}: FAIL (None)")
            all_pass = False
            continue
            
        if torch.allclose(g_tri.float(), g_ref, atol=tol_grad):
            print(f"Backward {name}: PASS")
        else:
            print(f"Backward {name}: FAIL")
            print(f"Max diff: {(g_tri.float() - g_ref).abs().max().item()}")
            all_pass = False
            
    if all_pass:
        print(f"ALL TESTS PASSED for {dtype}")
    else:
        print(f"SOME TESTS FAILED for {dtype}")



from lrnn.rwkv7_layer import rwkv7_lrnn
from rwkv7.torch_impl import rwkv7_forward_torch
HAS_RWKV7_REF = True

def test_rwkv7_lrnn(dtype=torch.float32):
    if not HAS_RWKV7_REF:
        print("Skipping RWKV7 test due to missing reference.")
        return

    print(f"\n=== Testing RWKV7 (LRNN backend) dtype: {dtype} ===")
    torch.manual_seed(42)
    # Use small dimensions to avoid giant matrix expansion in LRNN layer
    B, H, T, D = 1, 1, 16, 16
    device = "cuda"

    # Init inputs
    scale = 0.1
    r = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).detach().requires_grad_(True)
    w = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).detach().requires_grad_(True)
    k = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).detach().requires_grad_(True)
    v = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).detach().requires_grad_(True)
    a = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).detach().requires_grad_(True)
    b = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) * scale).to(dtype).detach().requires_grad_(True)
    s0 = (torch.randn(B, H, D, D, device=device, dtype=torch.float32) * scale).to(dtype).detach().requires_grad_(True)
    
    # Run LRNN implementation
    print("Running RWKV7 (LRNN)...")
    y_lrnn = rwkv7_lrnn(r, w, k, v, a, b, s0)
    
    # Run Reference implementation
    # Clone inputs for ref to check grads independently
    r_ref = r.clone().detach().requires_grad_(True)
    w_ref = w.clone().detach().requires_grad_(True)
    k_ref = k.clone().detach().requires_grad_(True)
    v_ref = v.clone().detach().requires_grad_(True)
    a_ref = a.clone().detach().requires_grad_(True)
    b_ref = b.clone().detach().requires_grad_(True)
    s0_ref = s0.clone().detach().requires_grad_(True)
    
    print("Running RWKV7 (Ref)...")
    y_ref = rwkv7_forward_torch(r_ref, w_ref, k_ref, v_ref, a_ref, b_ref, s0_ref)
    
    print("Testing Forward Correctness...")
    tol = 1e-4 if dtype == torch.float32 else 5e-2
    if torch.allclose(y_lrnn.float(), y_ref.float(), atol=tol):
        print("Forward: PASS")
    else:
        print("Forward: FAIL")
        diff = (y_lrnn.float() - y_ref.float()).abs().max().item()
        print(f"Max diff: {diff}")
        
    print("Running Backward...")
    loss_lrnn = y_lrnn.float().sum()
    loss_lrnn.backward()
    
    loss_ref = y_ref.float().sum()
    loss_ref.backward()
    
    print("Testing Backward Correctness...")
    grads = {
        "r": (r.grad, r_ref.grad),
        "w": (w.grad, w_ref.grad),
        "k": (k.grad, k_ref.grad),
        "v": (v.grad, v_ref.grad),
        "a": (a.grad, a_ref.grad),
        "b": (b.grad, b_ref.grad),
        "s0": (s0.grad, s0_ref.grad)
    }
    
    all_pass = True
    tol_grad = 1e-3 if dtype == torch.float32 else 5e-2
    for name, (g_test, g_ref) in grads.items():
        if g_test is None:
             print(f"Backward {name}: FAIL (None)")
             all_pass = False
             continue
             
        if torch.allclose(g_test.float(), g_ref.float(), atol=tol_grad):
            print(f"Backward {name}: PASS")
        else:
            print(f"Backward {name}: FAIL")
            diff = (g_test.float() - g_ref.float()).abs().max().item()
            print(f"Max diff: {diff}")
            all_pass = False

    if all_pass:
        print(f"ALL TESTS PASSED for RWKV7 {dtype}")
    else:
        print(f"SOME TESTS FAILED for RWKV7 {dtype}")


if __name__ == "__main__":
    test_lrnn(torch.float32)
    test_lrnn(torch.bfloat16)
    test_rwkv7_lrnn(torch.float32)
    test_rwkv7_lrnn(torch.bfloat16)
