# Numerical checks of the finite-step energy and Jacobian claims. CPU only, numpy.
# E(v) = 1/2|v|^2 - Phi(Mv), T(v) = M^T sigma(Mv), v' = (1-a) v + a T(v), J_T = M^T H(Mv) M (PSD for convex Phi)
import numpy as np
rng = np.random.default_rng(0)
acts = {
 "tanh":    (np.tanh, lambda u: np.sum(np.log(np.cosh(u))), lambda u: 1-np.tanh(u)**2),
 "sigmoid": (lambda u: 1/(1+np.exp(-u)), lambda u: np.sum(np.logaddexp(0,u)), lambda u: (1/(1+np.exp(-u)))*(1-1/(1+np.exp(-u)))),
 "relu":    (lambda u: np.maximum(u,0), lambda u: 0.5*np.sum(np.maximum(u,0)**2), lambda u: (u>0).astype(float)),
}
d, N = 20, 40

print("== (A) long runs: energy keeps falling, but is the state bounded? (alpha 0.5, 200 steps, 200 random (M, v0) per row)")
for name,(sig,Phi,h) in acts.items():
    for scale in (0.5, 2.0):
        rises = 0; blow = 0; to0 = 0; finite_nonzero = 0
        for _ in range(200):
            M = rng.normal(0, scale/np.sqrt(N), (N,d))   # ||M||_2 ~ scale*(1+sqrt(d/N))
            v = rng.normal(0, 1, d); a = 0.5
            E = lambda x: 0.5*x@x - Phi(M@x)
            e0 = E(v)
            for k in range(200):
                vn = (1-a)*v + a*M.T@sig(M@v)
                if E(vn) > E(v) + 1e-9*max(1,abs(E(v))): rises += 1
                v = vn
                if np.linalg.norm(v) > 1e8: break
            nv = np.linalg.norm(v)
            if nv > 1e6: blow += 1
            elif nv < 1e-6: to0 += 1
            else: finite_nonzero += 1
        print(f"  {name:8s} scale {scale}: energy rises {rises}; |v|>1e6 (diverged) {blow}/200; |v|<1e-6 (went to 0) {to0}/200; finite nonzero end {finite_nonzero}/200")

print("== (B) one-step factor: ||(1-a)I + aJ|| = max(|1-a+a lmin|, 1-a+a lmax); < 1 iff lmax < 1, for every a in (0,2)")
worst = 0; mismatch = 0; n = 0
for _ in range(3000):
    name = ["tanh","sigmoid","relu"][rng.integers(3)]; sig,Phi,h = acts[name]
    M = rng.normal(0, rng.uniform(0.2,3)/np.sqrt(N), (N,d)); v = rng.normal(0,1,d)
    J = M.T@np.diag(h(M@v))@M; lam = np.linalg.eigvalsh(J)
    a = rng.uniform(0.01,1.99)
    A = (1-a)*np.eye(d) + a*J
    nrm = np.linalg.norm(A,2); pred = max(abs(1-a+a*lam[0]), 1-a+a*lam[-1])
    worst = max(worst, abs(nrm-pred)); mismatch += ((nrm<1) != (lam[-1]<1)); n += 1
print(f"  {n} random cases: max |norm - formula| {worst:.1e}; cases where (norm<1) != (lmax<1): {mismatch}; min eigenvalue of J seen >= 0 by construction (convex Phi)")

print("== (C) finite perturbations: per-step ratio |dv_{k+1}|/|dv_k| <= 1-a+a*max_segment lmax (a<=1); ratio>1 only if max_segment lmax>1")
viol = 0; grow = 0; grow_wo = 0; n = 0; Erise = 0
for _ in range(2000):
    name = ["tanh","sigmoid","relu"][rng.integers(3)]; sig,Phi,h = acts[name]
    M = rng.normal(0, rng.uniform(0.5,3)/np.sqrt(N), (N,d)); a = rng.uniform(0.1,1.0)
    v1 = rng.normal(0,1,d); v2 = v1 + rng.normal(0,1,d)*rng.uniform(1e-3,0.5)
    E = lambda x: 0.5*x@x - Phi(M@x)
    for k in range(5):
        w1 = (1-a)*v1 + a*M.T@sig(M@v1); w2 = (1-a)*v2 + a*M.T@sig(M@v2)
        r = np.linalg.norm(w1-w2)/np.linalg.norm(v1-v2)
        lm = max(np.linalg.eigvalsh(M.T@np.diag(h(M@(v1+s*(v2-v1))))@M)[-1] for s in np.linspace(0,1,21))
        bound = 1-a+a*lm
        viol += r > bound*(1+1e-6) + 1e-12; grow += r > 1; grow_wo += (r > 1) and (lm <= 1)
        Erise += (E(w1) > E(v1)+1e-9) + (E(w2) > E(v2)+1e-9)
        v1, v2 = w1, w2; n += 1
print(f"  {n} steps: bound violated {viol} (relu has a kink, segment max taken on 21 points); steps with growth {grow}; growth with max_segment lmax<=1: {grow_wo}; energy rises on either trajectory: {Erise}")

print("== (D) fixed points: stable under iteration <=> lmax(J)<1 <=> strict local minimum (tanh, scale 2)")
st = 0; tot = 0; lm_list = []
for _ in range(200):
    M = rng.normal(0, 2/np.sqrt(N), (N,d)); v = rng.normal(0,1,d)
    for k in range(3000):
        v = 0.5*v + 0.5*M.T@np.tanh(M@v)
    res = np.linalg.norm(v - M.T@np.tanh(M@v))
    if res < 1e-8:
        lm = np.linalg.eigvalsh(M.T@np.diag(1-np.tanh(M@v)**2)@M)[-1]; lm_list.append(lm); tot += 1; st += lm < 1
J0 = None
print(f"  converged fixed points {tot}/200; with lmax(J)<1: {st}; lmax range [{min(lm_list):.3f}, {max(lm_list):.3f}]")
M = rng.normal(0, 2/np.sqrt(N), (N,d))
print(f"  origin is always a fixed point; lmax(J(0)) = ||M||^2 = {np.linalg.norm(M,2)**2:.2f} for one such M (saddle or maximum when > 1)")

print("== (E) bounds on ||J_T||: ||J_T|| <= L_Phi ||M||^2 (Lip), ||J_T||_2 <= ||J_T||_F (JacF)")
r1 = []; r2 = []
for _ in range(2000):
    M = rng.normal(0, rng.uniform(0.2,3)/np.sqrt(N), (N,d)); v = rng.normal(0,2,d)
    J = M.T@np.diag(1-np.tanh(M@v)**2)@M
    r1.append(np.linalg.norm(J,2)/np.linalg.norm(M,2)**2); r2.append(np.linalg.norm(J,2)/np.linalg.norm(J,'fro'))
print(f"  tanh: ||J||/||M||^2 in [{min(r1):.3f}, {max(r1):.3f}] (<=1); ||J||_2/||J||_F in [{min(r2):.3f}, {max(r2):.3f}] (<=1)")
