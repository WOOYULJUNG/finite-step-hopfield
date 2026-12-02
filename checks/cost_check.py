# Cost of ||J_T(v)||_2 for a batch of states, J_T = M^T diag(h) M (d x d, PSD), CPU torch, 8 threads.
# (i) build J (d x d) and eigvalsh; (ii) Gram form: lmax(M^T D M) = lmax(D^1/2 M M^T D^1/2) (N x N); (iii) power iteration J u = M^T (h * (M u)).
import torch, time
torch.set_num_threads(8); torch.manual_seed(0)
B, K, d, N = 256, 5, 784, 128
M = (torch.randn(N, d)/d**0.5*3).requires_grad_(True)
V = torch.randn(B*K, d)
def h_of(V): return 1 - torch.tanh(V@M.T)**2          # (BK, N)
def full():
    h = h_of(V); J = torch.einsum('ni,bn,nj->bij', M, h, M); return torch.linalg.eigvalsh(J)[:, -1]
def gram():
    s = h_of(V).sqrt(); G = s[:, :, None]*(M@M.T)[None]*s[:, None, :]; return torch.linalg.eigvalsh(G)[:, -1]
def power(it=30):
    h = h_of(V); u = torch.randn(B*K, d); u = u/u.norm(dim=1, keepdim=True)
    with torch.no_grad():
        for _ in range(it):
            w = (h*(u@M.T))@M; u = w/w.norm(dim=1, keepdim=True)
    w = (h*(u@M.T))@M; return (u*w).sum(1)              # Rayleigh quotient, differentiable at the final vector
def fwd_only():
    v = V[:B]
    for k in range(K): v = 0.5*v + 0.5*torch.tanh(v@M.T)@M
    return v.sum()
for name, f in [("forward K=5 (no penalty)", fwd_only), ("full d x d eigvalsh", full), ("Gram N x N eigvalsh", gram), ("power iteration 30", power)]:
    for rep in range(2):
        M.grad = None; t = time.time(); out = f(); out.sum().backward() if out.dim() else out.backward(); dt = time.time()-t
    print(f"{name:28s} forward+backward {dt*1000:8.1f} ms  (B*K = {B*K} states)")
with torch.no_grad():
    a, b, c = full(), gram(), power(30)
print("max |full - gram| =", (a-b).abs().max().item(), "; max rel |full - power30| =", ((a-c).abs()/a).max().item())
with torch.no_grad():
    for it in (10, 30, 100):
        c = power(it); r = (b-c).abs()/b
        print(f"power {it:3d} it: median rel err {r.median().item():.4f}, 99th pct {r.quantile(0.99).item():.4f}, max {r.max().item():.4f}")
