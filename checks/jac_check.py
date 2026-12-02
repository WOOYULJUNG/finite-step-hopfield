# Numerical check of the finite-step energy claims for T(v) = M^T tanh(M v), E(v) = 1/2|v|^2 - sum log cosh(Mv)
import numpy as np
rng = np.random.default_rng(0)
d, N = 20, 40
def run(scale, alpha, trials=2000):
    viol_paper = viol_any = covered = 0
    for _ in range(trials):
        M = rng.normal(0, scale/np.sqrt(d), (N, d))
        v = rng.normal(0, 1, d)
        E = lambda x: 0.5*x@x - np.sum(np.log(np.cosh(M@x)))
        T = lambda x: M.T@np.tanh(M@x)
        vn = (1-alpha)*v + alpha*T(v)
        # max ||J|| on the segment v -> vn
        m = max(np.linalg.norm(M.T@np.diag(1-np.tanh(M@x)**2)@M, 2) for x in [v+s*(vn-v) for s in np.linspace(0,1,11)])
        inc = E(vn) > E(v) + 1e-12
        viol_any += inc
        if alpha <= 1/(1+m):
            covered += 1; viol_paper += inc
    return covered/trials, viol_paper, viol_any/trials
for scale in (0.5, 1.0, 2.0):
    for alpha in (0.5, 1.0):
        c, vp, va = run(scale, alpha)
        print(f"scale {scale} alpha {alpha}: paper condition holds in {c:.2f} of steps, energy rises in those: {vp}, energy rises overall: {va:.3f}")
# Is J_T positive semidefinite for tanh?
M = rng.normal(0,1,(N,d)); v = rng.normal(0,1,d)
J = M.T@np.diag(1-np.tanh(M@v)**2)@M
print("min eigenvalue of J_T:", np.linalg.eigvalsh(J).min())
