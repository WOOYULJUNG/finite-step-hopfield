# 2-D toy: E(v) = 1/2|v|^2 - sum log cosh(m_i . v), v' = (1-a) v + a M^T tanh(M v), a = 0.5, K = 5.
# Same fixed plane (the whole state space) for both panels. Shaded: lmax(J_T) > 1 (energy bends down in some direction).
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
rng = np.random.default_rng(3)
ang = np.array([0.15, 1.2, 2.3]); M0 = np.stack([np.cos(ang), np.sin(ang)], 1)*np.array([[1.9],[1.6],[1.4]])
a, K = 0.5, 5
def E(M, V): return 0.5*(V**2).sum(-1) - np.log(np.cosh(V@M.T)).sum(-1)
def lmax(M, V):
    h = 1-np.tanh(V@M.T)**2; J = np.einsum('ni,...n,nj->...ij', M, h, M); return np.linalg.eigvalsh(J)[..., -1]
def step(M, v): return (1-a)*v + a*np.tanh(v@M.T)@M
g = np.linspace(-4.4, 4.4, 441); GX, GY = np.meshgrid(g, g); P = np.stack([GX, GY], -1)
starts = rng.uniform(-2.6, 2.6, (14, 2)); eps = 0.12; dirs = rng.normal(size=(14, 2)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), constrained_layout=True)
# one colour scale for both panels
lev = np.linspace(min(E(M0, P).min(), E(0.6*M0, P).min()), max(E(M0, P).max(), E(0.6*M0, P).max()), 31)
report = []
for ax, (name, M) in zip(axs, [("large weights", M0), ("weights x 0.6", 0.6*M0)]):
    Z = E(M, P); L = lmax(M, P)
    cf = ax.contourf(GX, GY, Z, lev, cmap='viridis'); ax.contour(GX, GY, Z, lev, colors='k', linewidths=0.3, alpha=0.4)
    ax.contourf(GX, GY, (L > 1).astype(float), levels=[0.5, 1.5], colors='none', hatches=['///'])
    ax.contour(GX, GY, L, levels=[1.0], colors='w', linewidths=1.2)
    # minima: run long from grid seeds
    mins = []
    for s in P[::40, ::40].reshape(-1, 2):
        v = s.copy()
        for _ in range(4000): v = step(M, v)
        if lmax(M, v) < 1 and not any(np.linalg.norm(v-m) < 1e-3 for m in mins): mins.append(v)
    for m in mins: ax.plot(*m, 'ko', ms=6)
    grow = 0; rises = 0
    for s, dvec in zip(starts, dirs):
        for v0, c in [(s, 'r'), (s+eps*dvec, 'orange')]:
            v = v0.copy(); path = [v]
            for k in range(K):
                vn = step(M, v); rises += E(M, vn) > E(M, v) + 1e-12; v = vn; path.append(v)
            path = np.array(path); ax.plot(path[:, 0], path[:, 1], '-', color=c, lw=1.2); ax.plot(*path[0], 'o', color=c, ms=3)
        va, vb = s.copy(), s+eps*dvec
        for k in range(K): va, vb = step(M, va), step(M, vb)
        grow += np.linalg.norm(va-vb)/eps > 1
    ax.set_title(f"{name}: minima {len(mins)}, pairs separating {grow}/14"); ax.set_aspect('equal'); ax.set_xlim(-4.4, 4.4); ax.set_ylim(-4.4, 4.4)
    report.append(f"{name}: ||M||^2 = {np.linalg.norm(M,2)**2:.2f}; minima {len(mins)}; pairs with |dv_5|/|dv_0| > 1: {grow}/14; energy rises over {2*14*K} steps: {rises}; area fraction lmax>1 on the plane: {(L>1).mean():.2f}")
fig.colorbar(cf, ax=axs, shrink=0.8, label='E(v)')
fig.savefig('toy2d.png', dpi=110)
print("\n".join(report))
