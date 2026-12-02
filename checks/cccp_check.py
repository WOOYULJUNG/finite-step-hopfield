# Check: for convex potential Phi, E(v)=1/2|v|^2 - Phi(Mv) and v' = (1-a)v + a T(v) with T(v)=M^T sigma(Mv)
# satisfy E(v') <= E(v) - a(2-a)/2 |v - T(v)|^2 for any a in [0,2] (concave-convex argument).
import numpy as np
rng = np.random.default_rng(1)
acts = {
 "tanh":    (lambda u: np.tanh(u),            lambda u: np.sum(np.log(np.cosh(u)))),
 "sigmoid": (lambda u: 1/(1+np.exp(-u)),      lambda u: np.sum(np.logaddexp(0,u))),
 "relu":    (lambda u: np.maximum(u,0),       lambda u: 0.5*np.sum(np.maximum(u,0)**2)),
 "sin (non-convex potential)": (lambda u: np.sin(u), lambda u: np.sum(-np.cos(u))),
}
d, N = 20, 40
for name,(sig,Phi) in acts.items():
    worst = -np.inf; rises = 0; n = 0
    for scale in (0.5, 1, 2, 4):
        for a in (0.25, 0.5, 1.0, 1.5, 1.9):
            for _ in range(400):
                M = rng.normal(0, scale/np.sqrt(d), (N,d)); v = rng.normal(0, 2, d)
                E = lambda x: 0.5*x@x - Phi(M@x)
                Tv = M.T@sig(M@v); vn = (1-a)*v + a*Tv
                gap = E(vn) - (E(v) - 0.5*a*(2-a)*np.sum((v-Tv)**2))
                worst = max(worst, gap); rises += E(vn) > E(v) + 1e-9; n += 1
    print(f"{name:28s} steps {n}: energy rose {rises} times; max violation of the bound {worst:.2e}")
