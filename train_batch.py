# Batched version of train.py: one process trains every (method, seed) model for one (activation, K) at once.
# Each model has its own init, its own minibatch order and its own penalty; Adam is elementwise, so the models do not
# interact and behave as separate runs. Their random streams differ from train.py (and the readout bias starts at zero),
# so a model here is not bit-identical to the train.py run with the same seed.
# Model and penalty definitions are those of train.py (see its header).
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
import torchvision

p = argparse.ArgumentParser()
p.add_argument('--act', default='tanh', choices=['tanh', 'sigmoid', 'relu'])
p.add_argument('--K', type=int, default=5)
p.add_argument('--methods', default='base,jacf,lip,jacq')
p.add_argument('--seeds', type=int, default=10)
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
os.makedirs(a.out, exist_ok=True)
methods = a.methods.split(',')
models = [(mth, s) for mth in methods for s in range(a.seeds)]
S = len(models)
meth_idx = torch.tensor([methods.index(m) for m, _ in models], device=dev)

tr = torchvision.datasets.MNIST(a.data, train=True, download=True)
te = torchvision.datasets.MNIST(a.data, train=False, download=True)
Xtr = (tr.data.float() / 255.).reshape(-1, 784).to(dev); Ytr = tr.targets.to(dev)
Xte = (te.data.float() / 255.).reshape(-1, 784).to(dev); Yte = te.targets.to(dev)
d, N, K = 784, a.N, a.K
alpha = 1.0 if K == 1 else 0.5
L_PHI = {'tanh': 1.0, 'sigmoid': 0.25, 'relu': 1.0}[a.act]

def sig(u): return {'tanh': torch.tanh, 'sigmoid': torch.sigmoid, 'relu': F.relu}[a.act](u)
def hdiag(u):
    if a.act == 'tanh': return 1 - torch.tanh(u) ** 2
    if a.act == 'sigmoid': s = torch.sigmoid(u); return s * (1 - s)
    return (u > 0).float()
def phi(u):
    if a.act == 'tanh': return (u.abs() + F.softplus(-2 * u.abs()) - np.log(2)).sum(-1)
    if a.act == 'sigmoid': return F.softplus(u).sum(-1)
    return 0.5 * (F.relu(u) ** 2).sum(-1)
# batched over models: M (S,N,d), v (S,B,d)
def T(M, v): return sig(v @ M.transpose(1, 2)) @ M
def step(M, v): return (1 - alpha) * v + alpha * T(M, v)
def traj(M, v):
    vs = [v]
    for _ in range(K): vs.append(step(M, vs[-1]))
    return vs
def energy(M, v): return 0.5 * (v * v).sum(-1) - phi(v @ M.transpose(1, 2))
def lmax(M, V, iters=20, grad=True):
    MMt = M @ M.transpose(1, 2)                       # (S,N,N)
    s = hdiag(V @ M.transpose(1, 2)).clamp(min=1e-12).sqrt()  # (S,B,N); clamp > 0 keeps the sqrt gradient finite
    with torch.no_grad():
        sd, G = s.detach(), MMt.detach()
        u = torch.randn_like(sd); u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        for _ in range(iters):
            w = sd * ((sd * u) @ G); u = w / w.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    if not grad: s, MMt = s.detach(), MMt.detach()
    return (u * (s * ((s * u) @ MMt))).sum(-1)       # (S,B)
def frob(M, V):
    MMt = M @ M.transpose(1, 2); h = hdiag(V @ M.transpose(1, 2))
    return ((h @ (MMt ** 2)) * h).sum(-1).clamp(min=1e-12).sqrt()

gens = [torch.Generator(device=dev).manual_seed(1000 * methods.index(m) + s) for m, s in models]
M0 = torch.stack([torch.randn(N, d, generator=gens[i], device=dev) / d ** 0.5 for i in range(S)])
W0 = torch.stack([(torch.rand(d, 10, generator=gens[i], device=dev) * 2 - 1) / d ** 0.5 for i in range(S)])
M = torch.nn.Parameter(M0); Wt = torch.nn.Parameter(W0); bt = torch.nn.Parameter(torch.zeros(S, 1, 10, device=dev))
def readout(v): return v @ Wt + bt
opt = torch.optim.Adam([M, Wt, bt], a.lr)
n = len(Xtr); log = []; t0 = time.time()
is_q, is_f, is_l = [(meth_idx == methods.index(mm)).float() if mm in methods else torch.zeros(S, device=dev)
                    for mm in ('jacq', 'jacf', 'lip')]
# each penalty is computed only for the models that use it: a penalty computed for every model and multiplied by 0
# turns an infinite sqrt gradient at a saturated unit into NaN for all models in the batch
iq, i_f, il = [torch.nonzero(t, as_tuple=True)[0] for t in (is_q, is_f, is_l)]
u_lip = torch.randn(len(il), N, 1, device=dev); u_lip = u_lip / u_lip.norm(dim=1, keepdim=True)
for ep in range(a.epochs):
    perms = torch.stack([torch.randperm(n, generator=gens[i], device=dev) for i in range(S)])
    tot = torch.zeros(3, S, device=dev); nb = 0
    for i in range(0, n, a.bs):
        idx = perms[:, i:i + a.bs]
        vs = traj(M, Xtr[idx]); y = Ytr[idx]
        ce = F.cross_entropy(readout(vs[-1]).reshape(-1, 10), y.reshape(-1), reduction='none').reshape(S, -1).mean(1)
        states = torch.cat(vs[:-1], 1)
        x = torch.zeros(S, device=dev)
        if len(iq): x = x.index_add(0, iq, torch.quantile(lmax(M[iq], states[iq]), a.q, dim=1))
        if len(i_f): x = x.index_add(0, i_f, frob(M[i_f], states[i_f]).mean(1))
        if len(il):
            Ml = M[il]
            with torch.no_grad():
                G = (Ml @ Ml.transpose(1, 2)).detach()
                for _ in range(5): u_lip = G @ u_lip; u_lip = u_lip / u_lip.norm(dim=1, keepdim=True)
            x = x.index_add(0, il, L_PHI * (u_lip.transpose(1, 2) @ (Ml @ Ml.transpose(1, 2)) @ u_lip).reshape(-1))
        pen = a.lam * F.relu(x - a.m) ** 2 * (is_q + is_f + is_l)
        loss = (ce + pen).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        tot += torch.stack([ce.detach(), pen.detach(), x.detach()]); nb += 1
    if ep % 10 == 9 or ep == 0:
        tt = (tot / nb).cpu().numpy()
        log.append(dict(ep=ep + 1, sec=round(time.time() - t0),
                        **{mm: dict(ce=float(tt[0][meth_idx.cpu().numpy() == j].mean()), pen=float(tt[1][meth_idx.cpu().numpy() == j].mean()),
                                    x=float(tt[2][meth_idx.cpu().numpy() == j].mean())) for j, mm in enumerate(methods)}))
        print(a.act, f'K{K}', json.dumps(log[-1]), flush=True)

# ---------------- evaluation, one model at a time ----------------
torch.save({'M': M.detach().cpu(), 'W': Wt.detach().cpu(), 'b': bt.detach().cpu(), 'models': models, 'args': vars(a)},
           f'{a.out}/{a.act}_K{K}.pt')
out = []
for i, (mth, sd) in enumerate(models):
    Mi = M.detach()[i:i + 1]
    def ro(v): return v @ Wt.detach()[i] + bt.detach()[i]
    def tr1(x): return traj(Mi, x[None])
    g = torch.Generator(device=dev).manual_seed(10_000 + sd)
    noise = torch.randn(Xte.shape, generator=g, device=dev)
    res = dict(act=a.act, method=mth, K=K, seed=sd, alpha=alpha, q=a.q, m=a.m, lam=a.lam, epochs=a.epochs)
    with torch.no_grad():
        pred0 = ro(tr1(Xte)[-1][0]).argmax(1)
        res['clean'] = (pred0 == Yte).float().mean().item()
        res['noise_sweep'] = {}
        for sdv in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5):
            pr = ro(tr1(Xte + sdv * noise)[-1][0]).argmax(1)
            res['noise_sweep'][str(sdv)] = dict(acc=(pr == Yte).float().mean().item(), keep=(pr == pred0).float().mean().item())
        res['noisy'] = res['noise_sweep'][str(a.noise)]['acc']
        nd = 2000; x0 = Xte[:nd]; xn = x0 + a.noise * noise[:nd]
        qf = lambda t, pp: float(torch.quantile(t.flatten().float(), pp))
        diag = {}
        for tag, xx in (('clean', x0), ('noisy', xn)):
            vs = [v[0] for v in tr1(xx)]
            E = torch.stack([energy(Mi, v[None])[0] for v in vs])
            rises = ((E[1:] - E[:-1]) > 1e-6 * E[:-1].abs().clamp(min=1)).sum().item()
            lm = torch.stack([lmax(Mi, v[None], iters=50, grad=False)[0] for v in vs[:-1]])
            resid = (vs[-1] - T(Mi, vs[-1][None])[0]).norm(dim=1) / vs[-1].norm(dim=1).clamp(min=1e-12)
            u = torch.randn(xx.shape, generator=g, device=dev); u = 1e-3 * u / u.norm(dim=1, keepdim=True)
            vp = tr1(xx + u)[-1][0]
            rho = (vp - vs[-1]).norm(dim=1) / 1e-3
            bound = torch.prod(1 - alpha + alpha * lm, 0)
            diag[tag] = dict(energy_rises=int(rises), n_steps=K * nd, E0_med=qf(E[0], .5), EK_med=qf(E[-1], .5),
                             lmax_q50=qf(lm, .5), lmax_q90=qf(lm, .9), lmax_q99=qf(lm, .99), lmax_max=float(lm.max()),
                             frac_lmax_gt1=float((lm > 1).float().mean()), lmax_q90_by_k=[qf(lm[k], .9) for k in range(K)],
                             rhoK_med=qf(rho, .5), rhoK_q90=qf(rho, .9), bound_med=qf(bound, .5), bound_q90=qf(bound, .9),
                             fp_resid_med=qf(resid, .5))
    with torch.enable_grad():
        f = lambda v: traj(Mi, v[None])[-1][0]
        xs = x0[:500]; w = torch.randn(xs.shape, generator=g, device=dev); w = w / w.norm(dim=1, keepdim=True)
        for _ in range(30):
            _, Aw = torch.func.jvp(f, (xs,), (w,)); _, vjp = torch.func.vjp(f, xs); (AtAw,) = vjp(Aw)
            w = AtAw / AtAw.norm(dim=1, keepdim=True).clamp(min=1e-12)
        _, Aw = torch.func.jvp(f, (xs,), (w,))
    diag['clean']['smaxK_med'] = qf(Aw.norm(dim=1), .5); diag['clean']['smaxK_q90'] = qf(Aw.norm(dim=1), .9)
    res['diag'] = diag; res['normM2'] = float(torch.linalg.matrix_norm(Mi[0], 2) ** 2)
    out.append(res)
    print('EVAL', mth, sd, json.dumps({k: res[k] for k in ('clean', 'noisy')}), flush=True)
json.dump(dict(log=log, train_sec=round(time.time() - t0), results=out), open(f'{a.out}/{a.act}_K{K}.json', 'w'), indent=1)
print('DONE', a.act, K, round(time.time() - t0), flush=True)
