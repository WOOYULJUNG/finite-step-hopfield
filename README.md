# Finite-Step Hopfield Dynamics

PyTorch code for **Deep Neural Networks as Finite-Step Hopfield Dynamics** by Wooyul Jung, Hochan Bang, Hee Bin Yoo and Byoung-Tak Zhang (ICLR 2026 Workshop on New Frontiers in Associative Memory).

This code is a reimplementation from the paper, since the code used for the paper was not kept.
It follows the equations of the paper and the settings of its Appendix E.
The settings the paper does not state are listed below, so numbers from this code can differ from Table 1.

## Model

The layer map $T(v) = M^\top \sigma(Mv)$, with $M \in \mathbb{R}^{N \times d}$ and $\sigma = \nabla \Phi$, is the negative gradient part of the energy $E(v) = \tfrac{1}{2}\lVert v \rVert^2 - \Phi(Mv)$.
A gradient step with step size $\alpha$ on this energy gives the update

$$v_{k+1} = (1-\alpha)\, v_k + \alpha\, M^\top \sigma(M v_k), \qquad k = 0, \dots, K-1,$$

and a linear classifier reads the last state $v_K$.
The Jacobian of the map is $J_T(v) = M^\top H_\Phi(Mv)\, M$, and the energy decreases at every step when $\lVert J_T(v_k) \rVert_2 \le m$ and $\alpha \le 1/(1+m)$.
The Jacobian quantile regularizer (JacQ) penalises the upper $q$-quantile $J_q$ of $\lVert J_T(v) \rVert_2$ over the states of a mini-batch:

$$R_{\mathrm{JacQ}} = \lambda \,\big[\max(J_q - m,\, 0)\big]^2 .$$

The baselines use the same form with a different estimate of the Jacobian size: the mean Frobenius norm $\lVert J_T \rVert_F$ (JacF) and the global bound $L_\Phi \lVert M \rVert_2^2$ (Lip).
Base has no penalty.

## Settings not stated in the paper

The paper fixes $N = 128$, $K \in \{1, 3, 5\}$, $\alpha = 1$ for $K = 1$ and $\alpha = 0.5$ for $K = 3, 5$, a linear classifier on $v_K$, cross-entropy, Adam for 100 epochs, the final model, 10 seeds, and additive Gaussian noise with standard deviation 0.25 at test time only.
The code makes these further choices.

- The first state is the image, $v_0 = x$, with the 784 pixels scaled to $[0, 1]$.
- $T$ has no bias, and $M$ starts from $\mathcal{N}(0, 1/d)$.
- Adam uses learning rate $10^{-3}$ and batch size 128.
- All three penalties use $m = 1$ and $\lambda = 1$, and JacQ uses $q = 0.9$.
- The penalties are computed on the states $v_0, \dots, v_{K-1}$ of the mini-batch.
- $\lVert J_T(v) \rVert_2$ is the top eigenvalue of the $N \times N$ matrix $S M M^\top S$ with $S = \mathrm{diag}(\sqrt{h})$, found by 20 power iterations; the gradient flows through the Rayleigh quotient at the final vector.
- Lip estimates $\lVert M \rVert_2^2$ by power iteration with a vector kept across batches (5 steps per batch), as in spectral normalisation.
- The test noise is one fixed draw per seed.

## Files

| File | Content |
| --- | --- |
| `train.py` | Trains and evaluates one model (activation, regulariser, $K$, seed) |
| `train_batch.py` | Trains every regulariser and seed for one activation and $K$ in one process; the models do not interact |
| `summarize.py` | Prints Table 1 from the output of `train_batch.py` |
| `checks/` | CPU checks of the energy and Jacobian statements (see below) |

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.10 and PyTorch 2.4.
MNIST is downloaded to `data/` on first use (`--data` sets another location).

## Usage

### Table 1

```bash
for act in relu sigmoid tanh; do
  for K in 1 3 5; do
    python train_batch.py --act $act --K $K --seeds 10 --epochs 100
  done
done
python summarize.py --runs runs
```

Each call writes `runs/<act>_K<K>.json` and a checkpoint `runs/<act>_K<K>.pt`.
For every model the json holds the clean and noisy test accuracy, the accuracy for noise levels 0.1 to 0.5, and diagnostics along the trajectory: energy rises, quantiles of $\lambda_{\max}(J_T)$ per step, the distance ratio $\rho_K$, the product bound $\prod_k (1-\alpha+\alpha\lambda_{\max})$, the fixed-point residual and the top singular value of $\partial v_K / \partial v_0$.
The code does not draw Figures 1 and 2 of the paper.

A single model is trained with `train.py`, which writes `runs/<act>_<method>_K<K>_s<seed>.json`.

```bash
python train.py --act tanh --method jacq --K 5 --seed 0
```

### Main options

| Option | Meaning | Default |
| --- | --- | --- |
| `--act` | activation $\sigma$: `tanh`, `sigmoid`, `relu` | `tanh` |
| `--method` | `base`, `jacf`, `lip`, `jacq` (`train.py`) | `base` |
| `--methods` | comma-separated list (`train_batch.py`) | `base,jacf,lip,jacq` |
| `--K` | number of steps; $\alpha = 1$ for $K = 1$, else 0.5 | 5 |
| `--N` | rows of $M$ | 128 |
| `--q`, `--m`, `--lam` | quantile, threshold and weight of the penalty | 0.9, 1.0, 1.0 |
| `--noise` | test noise standard deviation | 0.25 |

### Checks

These scripts run on CPU in seconds to minutes and print their results.

| Script | What it checks |
| --- | --- |
| `checks/cccp_check.py` | $E(v') \le E(v) - \tfrac{\alpha(2-\alpha)}{2}\lVert v - T(v) \rVert^2$ for convex $\Phi$ and any $\alpha \in [0, 2]$, and its failure for a non-convex potential |
| `checks/jac_check.py` | How often the condition $\alpha \le 1/(1+m)$ holds on random maps, and energy rises inside and outside it |
| `checks/theory_checks.py` | Long runs, the one-step factor $\lVert (1-\alpha)I + \alpha J_T \rVert$, the perturbation bound, stability of fixed points, and the bounds behind JacF and Lip |
| `checks/toy2d.py` | A 2-D energy landscape with trajectories, saved as `toy2d.png` |
| `checks/cost_check.py` | Time and accuracy of three ways to compute $\lambda_{\max}(J_T)$ for a batch |

## Results in the paper

Table 1 of the paper: MNIST test accuracy (%) on clean inputs (Test) and with additive Gaussian noise of standard deviation 0.25 (Noisy), mean ± standard deviation over 10 seeds.

| Activation | Method | K=1 Test | K=1 Noisy | K=3 Test | K=3 Noisy | K=5 Test | K=5 Noisy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ReLU | Base | 97.90 ± 0.07 | 68.75 ± 2.70 | 97.51 ± 0.20 | 80.32 ± 3.63 | 97.17 ± 0.20 | 79.40 ± 3.51 |
| ReLU | JacF | 97.63 ± 0.22 | 90.13 ± 1.69 | 97.39 ± 0.14 | 65.60 ± 2.61 | 97.23 ± 0.17 | 66.93 ± 2.65 |
| ReLU | Lip | 98.06 ± 0.14 | 87.67 ± 2.87 | 97.78 ± 0.33 | 81.95 ± 2.71 | 97.33 ± 0.38 | 81.64 ± 2.23 |
| ReLU | JacQ | 98.04 ± 0.33 | 93.97 ± 1.02 | 97.84 ± 0.24 | 90.56 ± 2.52 | 97.73 ± 0.16 | 92.23 ± 1.28 |
| Sigmoid | Base | 97.74 ± 0.05 | 67.59 ± 3.29 | 97.52 ± 0.13 | 62.26 ± 2.71 | 97.04 ± 0.18 | 62.48 ± 2.71 |
| Sigmoid | JacF | 97.06 ± 0.23 | 72.79 ± 3.00 | 96.33 ± 0.20 | 66.68 ± 4.10 | 95.82 ± 0.42 | 64.79 ± 3.61 |
| Sigmoid | Lip | 98.06 ± 0.08 | 83.88 ± 2.74 | 97.64 ± 0.21 | 72.33 ± 2.72 | 96.98 ± 0.33 | 65.58 ± 1.88 |
| Sigmoid | JacQ | 97.30 ± 0.21 | 78.41 ± 5.45 | 96.75 ± 0.34 | 74.18 ± 4.17 | 96.43 ± 0.31 | 75.46 ± 5.63 |
| Tanh | Base | 97.64 ± 0.54 | 66.03 ± 2.43 | 97.26 ± 0.26 | 71.28 ± 3.38 | 96.30 ± 0.50 | 72.26 ± 2.08 |
| Tanh | JacF | 96.59 ± 0.29 | 79.19 ± 5.19 | 96.58 ± 0.37 | 71.39 ± 3.11 | 96.44 ± 0.28 | 72.99 ± 1.88 |
| Tanh | Lip | 98.05 ± 0.13 | 85.12 ± 3.04 | 97.37 ± 0.27 | 76.48 ± 3.12 | 96.59 ± 0.40 | 72.84 ± 3.72 |
| Tanh | JacQ | 97.25 ± 0.34 | 83.12 ± 3.34 | 96.74 ± 0.20 | 77.99 ± 5.18 | 96.91 ± 0.33 | 80.91 ± 5.37 |

## License

MIT
