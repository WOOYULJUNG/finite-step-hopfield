# Train and evaluate one model of "Deep Neural Networks as Finite-Step Hopfield Dynamics" (Jung, Bang, Yoo, Zhang;
# ICLR 2026 Workshop on New Frontiers in Associative Memory). Reimplementation from the paper (Eq. 1-4, 9; Appendix E).
# Paper: N = 128, K in {1,3,5}, alpha = 1 (K=1) or 0.5 (K=3,5), linear classifier on v_K, cross-entropy, Adam, 100 epochs,
#        final model, 10 seeds, additive Gaussian noise std 0.25 at test time only.
# Not stated in the paper and chosen here: v_0 = x (784 pixels in [0,1]), no bias in T, M ~ N(0, 1/d), Adam lr 1e-3, batch 128.
# The three penalties share one form, lam * relu(x - m)^2 with m = 1, lam = 1, and differ only in the estimate x of the
# Jacobian size: JacQ = upper q-quantile (q = 0.9) of lambda_max(J_T) over the states v_0..v_{K-1} of the batch,
#                JacF = mean Frobenius norm ||J_T||_F over the same states (an upper bound of ||J_T||_2),
#                Lip  = L_Phi ||M||_2^2 (a global upper bound of ||J_T||_2).
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
import torchvision

p = argparse.ArgumentParser()
p.add_argument('--act', default='tanh', choices=['tanh', 'sigmoid', 'relu'])
p.add_argument('--method', default='base', choices=['base', 'jacf', 'lip', 'jacq'])
p.add_argument('--K', type=int, default=5)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--epochs', type=int, default=100)
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--bs', type=int, default=128)
p.add_argument('--N', type=int, default=128)
p.add_argument('--q', type=float, default=0.9)
p.add_argument('--m', type=float, default=1.0)
p.add_argument('--lam', type=float, default=1.0)
p.add_argument('--noise', type=float, default=0.25)
p.add_argument('--data', default='./data', help='MNIST root (downloaded on first use)')
p.add_argument('--out', default='./runs', help='directory for the result json and the checkpoint')
p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
a = p.parse_args()
dev = a.device
torch.manual_seed(a.seed); np.random.seed(a.seed)
name = f'{a.act}_{a.method}_K{a.K}_s{a.seed}'
os.makedirs(a.out, exist_ok=True)

tr = torchvision.datasets.MNIST(a.data, train=True, download=True)
te = torchvision.datasets.MNIST(a.data, train=False, download=True)
Xtr = (tr.data.float() / 255.).reshape(-1, 784).to(dev); Ytr = tr.targets.to(dev)
Xte = (te.data.float() / 255.).reshape(-1, 784).to(dev); Yte = te.targets.to(dev)
d, N, K = 784, a.N, a.K
alpha = 1.0 if K == 1 else 0.5
L_PHI = {'tanh': 1.0, 'sigmoid': 0.25, 'relu': 1.0}[a.act]

def sig(u):
    return {'tanh': torch.tanh, 'sigmoid': torch.sigmoid, 'relu': F.relu}[a.act](u)
def hdiag(u):  # diagonal of the Hessian of Phi at u
    if a.act == 'tanh': return 1 - torch.tanh(u) ** 2
    if a.act == 'sigmoid': s = torch.sigmoid(u); return s * (1 - s)
    return (u > 0).float()
def phi(u):  # potential with sigma = grad Phi
    if a.act == 'tanh': return (u.abs() + F.softplus(-2 * u.abs()) - np.log(2)).sum(1)  # log cosh, stable
    if a.act == 'sigmoid': return F.softplus(u).sum(1)
    return 0.5 * (F.relu(u) ** 2).sum(1)
def T(M, v): return sig(v @ M.T) @ M
def step(M, v): return (1 - alpha) * v + alpha * T(M, v)
def traj(M, v):
    vs = [v]
    for _ in range(K): vs.append(step(M, vs[-1]))
    return vs
def energy(M, v): return 0.5 * (v * v).sum(1) - phi(v @ M.T)

def lmax(M, V, iters=20, grad=True):
    """Largest eigenvalue of J_T(v) = M^T diag(h) M for each row of V, via the N x N matrix S M M^T S (S = diag(sqrt h))."""
    MMt = M @ M.T
    s = hdiag(V @ M.T).clamp(min=1e-12).sqrt()   # clamp > 0 keeps the sqrt gradient finite at saturated units
    with torch.no_grad():
        sd, G = s.detach(), MMt.detach()
        u = torch.randn_like(sd); u = u / u.norm(dim=1, keepdim=True).clamp(min=1e-12)
        for _ in range(iters):
            w = sd * ((sd * u) @ G); u = w / w.norm(dim=1, keepdim=True).clamp(min=1e-12)
    if not grad: s, MMt = s.detach(), MMt.detach()
    return (u * (s * ((s * u) @ MMt))).sum(1)  # Rayleigh quotient at the top eigenvector: gradient of lambda_max

def frob(M, V):
    MMt = M @ M.T; h = hdiag(V @ M.T)
    return ((h @ (MMt ** 2)) * h).sum(1).clamp(min=1e-12).sqrt()  # ||J_T||_F = ||S M M^T S||_F

M = torch.nn.Parameter(torch.randn(N, d, device=dev) / d ** 0.5)
W = torch.nn.Linear(d, 10).to(dev)
opt = torch.optim.Adam([M, *W.parameters()], a.lr)
log = []
u_lip = torch.randn(N, device=dev); u_lip = u_lip / u_lip.norm()
t0 = time.time()
n = len(Xtr)
for ep in range(a.epochs):
    perm = torch.randperm(n, device=dev); tot = {'ce': 0., 'pen': 0., 'x': 0.}; nb = 0
    for i in range(0, n, a.bs):
        idx = perm[i:i + a.bs]; vs = traj(M, Xtr[idx])
        ce = F.cross_entropy(W(vs[-1]), Ytr[idx]); pen = torch.zeros((), device=dev); x = torch.zeros((), device=dev)
        if a.method != 'base':
            states = torch.cat(vs[:-1])
            if a.method == 'jacq': x = torch.quantile(lmax(M, states), a.q)
            elif a.method == 'jacf': x = frob(M, states).mean()
            elif a.method == 'lip':  # ||M||_2^2 by power iteration on M M^T with a persistent vector (as in spectral norm)
                with torch.no_grad():
                    G = (M @ M.T).detach()
                    for _ in range(5): u_lip = G @ u_lip; u_lip = u_lip / u_lip.norm()
                x = L_PHI * (u_lip @ (M @ M.T) @ u_lip)
            pen = a.lam * F.relu(x - a.m) ** 2
        loss = ce + pen
        opt.zero_grad(); loss.backward(); opt.step()
        tot['ce'] += ce.item(); tot['pen'] += pen.item(); tot['x'] += x.item(); nb += 1
    if ep % 10 == 9 or ep == 0:
        log.append({'ep': ep + 1, **{k: v / nb for k, v in tot.items()}, 'sec': round(time.time() - t0)})
        print(name, log[-1], flush=True)

# ---------------- evaluation of the final model ----------------
@torch.no_grad()
def acc(x): return (W(traj(M, x)[-1]).argmax(1) == Yte).float().mean().item()
g = torch.Generator(device=dev).manual_seed(10_000 + a.seed)
noise = torch.randn(Xte.shape, generator=g, device=dev)
res = dict(name=name, act=a.act, method=a.method, K=K, seed=a.seed, alpha=alpha, q=a.q, m=a.m, lam=a.lam,
           epochs=a.epochs, train_sec=round(time.time() - t0))
res['clean'] = acc(Xte); res['noisy'] = acc(Xte + a.noise * noise)
with torch.no_grad():
    pred0 = W(traj(M, Xte)[-1]).argmax(1)
    res['noise_sweep'] = {}
    for sd in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5):
        pr = W(traj(M, Xte + sd * noise)[-1]).argmax(1)
        res['noise_sweep'][str(sd)] = dict(acc=(pr == Yte).float().mean().item(), keep=(pr == pred0).float().mean().item())

    # trajectory diagnostics on 2,000 test inputs, clean and noisy
    nd = 2000; x0 = Xte[:nd]; xn = x0 + a.noise * noise[:nd]
    q = lambda t, pp: float(torch.quantile(t.flatten().float(), pp))
    diag = {}
    for tag, xx in (('clean', x0), ('noisy', xn)):
        vs = traj(M, xx); E = torch.stack([energy(M, v) for v in vs])
        rises = ((E[1:] - E[:-1]) > 1e-6 * E[:-1].abs().clamp(min=1)).sum().item()
        lm = torch.stack([lmax(M, v, iters=50, grad=False) for v in vs[:-1]])  # (K, nd)
        resid = ((vs[-1] - T(M, vs[-1])).norm(dim=1) / vs[-1].norm(dim=1).clamp(min=1e-12))
        u = torch.randn(xx.shape, generator=g, device=dev); u = 1e-3 * u / u.norm(dim=1, keepdim=True)
        vp = traj(M, xx + u)
        rho = (vp[-1] - vs[-1]).norm(dim=1) / 1e-3
        bound = torch.prod(1 - alpha + alpha * lm, 0)
        diag[tag] = dict(energy_rises=int(rises), n_steps=K * nd,
                         E0_med=q(E[0], .5), EK_med=q(E[-1], .5),
                         lmax_q50=q(lm, .5), lmax_q90=q(lm, .9), lmax_q99=q(lm, .99), lmax_max=float(lm.max()),
                         frac_lmax_gt1=float((lm > 1).float().mean()),
                         lmax_q90_by_k=[q(lm[k], .9) for k in range(K)],
                         rhoK_med=q(rho, .5), rhoK_q90=q(rho, .9),
                         bound_med=q(bound, .5), bound_q90=q(bound, .9),
                         fp_resid_med=q(resid, .5))
    # worst-direction K-step amplification: top singular value of dv_K/dv_0 (power iteration with jvp / vjp), 500 inputs
    with torch.enable_grad():
        f = lambda v: traj(M.detach(), v)[-1]
        xs = x0[:500]; w = torch.randn(xs.shape, generator=g, device=dev); w = w / w.norm(dim=1, keepdim=True)
        for _ in range(30):
            _, Aw = torch.func.jvp(f, (xs,), (w,)); _, vjp = torch.func.vjp(f, xs); (AtAw,) = vjp(Aw)
            w = AtAw / AtAw.norm(dim=1, keepdim=True).clamp(min=1e-12)
        _, Aw = torch.func.jvp(f, (xs,), (w,))
    diag['clean']['smaxK_med'] = q(Aw.norm(dim=1), .5); diag['clean']['smaxK_q90'] = q(Aw.norm(dim=1), .9)
    res['diag'] = diag
    res['normM2'] = float(torch.linalg.matrix_norm(M, 2) ** 2)
res['log'] = log
json.dump(res, open(f'{a.out}/{name}.json', 'w'), indent=1)
torch.save({'M': M.detach().cpu(), 'W': W.state_dict(), 'args': vars(a)}, f'{a.out}/{name}.pt')
print('DONE', name, json.dumps({k: res[k] for k in ('clean', 'noisy', 'train_sec')}), flush=True)
