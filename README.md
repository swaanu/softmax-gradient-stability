# Softmax & Cross-Entropy Numerical Stability

When an exact mathematical formula fails on real floating-point hardware—and how to fix both the forward log-sum-exp pass and the cross-entropy gradient without introducing silent zero collapses.

*Built for CS771 (Introduction to Machine Learning) at IIT Kanpur.*

---

## What This Explores

Textbook machine learning treats algebraically identical expressions as interchangeable. On IEEE-754 `float32` and `float64`, they aren't. This notebook investigates two distinct floating-point failure modes in softmax and cross-entropy:

### 1. Overflow & Underflow in Log-Sum-Exp
- Naive $\log(e^a + e^b)$ overflows to `inf` at `(1000, 999)` and underflows to `-inf` at `(-1000, -1001)` in both `float32` and `float64`.
- Derives and implements shift-invariant log-sum-exp from scratch ($c = \max_i x_i$, evaluating $c + \log\sum_i e^{x_i - c}$) without library primitives, then compares it against `torch.logaddexp` and `torch.logsumexp`.

### 2. Catastrophic Cancellation in Cross-Entropy Gradients
- **A stable loss does not guarantee a stable gradient.**
- Using logits $z(m) = (m, 0, 0, 0, 0)$ with target class `0`, PyTorch's `F.cross_entropy` evaluates $g_0 = p_0 - 1$. Once confidence is high enough that $p_0$ rounds to `1.0`, **$g_0$ collapses to exact `0.0`** even while non-target gradients stay nonzero—breaking $\sum_j g_j = 0$.
- Observed first collapse margin: **`m = 16.75`** in `float32` and **`m = 36.75`** in `float64`.

### 3. Deriving a Cancellation-Free Gradient (`stable_grad`)
- After max-shifting ($u_j = z_j - \max_i z_i$) to preserve shift invariance under huge common offsets, target and non-target mass are separated in log-space:
  $$\ell_S = \operatorname{logsumexp}(u_{j \ne y}), \qquad \ell_Z = \operatorname{logaddexp}(u_y, \ell_S)$$
  $$g_y = -e^{\ell_S - \ell_Z}, \qquad g_{j \ne y} = e^{u_j - \ell_Z}$$
- Avoids subtracting `1` from a probability near `1`, keeping gradients accurate at high confidence and reducing exact-zero collapses across sampled $m$:

| Dtype | Zero Target Gradients (Library) | Zero Target Gradients (`stable_grad`) | Max Residual $\|\sum_j g_j\|$ (Library → `stable_grad`) |
|-------|---------------------------------|---------------------------------------|-------------------------------------------------------|
| `float32` | 188 / 222 | **11 / 222** | `2.38e-07` → **`2.98e-08`** |
| `float64` | 367 / 386 | **12 / 386** | `4.06e-16` → **`8.33e-17`** |

- Tests non-zero target indices, varied class counts $K$, large common logit shifts, and honestly plots exact zeros on logarithmic axes alongside underflow limits.

---

## Quick Start

```bash
pip install -r requirements.txt
jupyter notebook floating_point_softmax.ipynb
```

The notebook is self-contained and includes all executed outputs, tests, derivations, and diagnostic plots.
