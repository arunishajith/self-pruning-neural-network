# Case Study Report: The Self-Pruning Neural Network

**Submitted by:** Aruni Shajith  
**Role Applied:** AI Engineering Intern — Tredence Analytics  
**GitHub:** https://github.com/arunishajith

---

## 1. Implementation Overview

The solution implements a feed-forward neural network for CIFAR-10 classification that learns to prune its own weights **during training** — without any post-training step.

The core mechanism:
- Each weight `w_ij` has a paired learnable scalar `gate_score_ij` (same shape as the weight tensor).
- A sigmoid is applied: `gate = sigmoid(gate_score)` → constrained to (0, 1).
- The forward pass uses: `pruned_weight = weight * gate`
- An L1 sparsity penalty on all gate values is added to the loss, encouraging gates to collapse to 0.
- Once a gate → 0, its corresponding weight is effectively **removed** from the network.

---

## 2. Why L1 on Sigmoid Gates Encourages Sparsity

The total loss is:

```
Total Loss = CrossEntropyLoss(logits, labels) + λ × Σ|gate_ij|
```

Since gates are sigmoid outputs, they are always in (0, 1), so `|gate_ij| = gate_ij`.

**Why L1 specifically (and not L2)?**

The L1 norm penalises each gate proportionally to its magnitude, regardless of how small it already is. This creates a **constant gradient pressure** pushing every gate toward zero:

```
∂(L1)/∂gate_ij = 1  (for all gate_ij > 0)
```

By contrast, L2 penalises proportionally to the value (`∂(L2)/∂gate = 2 × gate`), so very small gates feel almost no pressure and plateau near zero without reaching it. **L1 is the mathematical foundation of sparse solutions** (as used in LASSO regression) because this constant gradient drives values to *exactly* zero.

When λ is large enough, the gradient from the sparsity loss overwhelms the gradient from the classification loss for unimportant weights, causing their gates to collapse to 0 and stay there. The network retains only the connections that are important enough for their classification gradient to resist the sparsity pressure.

**Gradient flow through the gate mechanism:**

```python
pruned_weights = self.weight * torch.sigmoid(self.gate_scores)
output = F.linear(x, pruned_weights, self.bias)
```

Both `self.weight` and `self.gate_scores` are `nn.Parameter` instances. PyTorch's autograd traces the computation graph through the element-wise multiplication, so:

- `∂Loss/∂weight_ij = ∂Loss/∂output × x_j × gate_ij`
- `∂Loss/∂gate_score_ij = ∂Loss/∂output × x_j × weight_ij × sigmoid'(gate_score_ij)`

Both gradients are computed correctly — no custom backward pass is needed.

---

## 3. Architecture

```
Input (3072) → PrunableLinear(3072→512) → ReLU
             → PrunableLinear(512→256)  → ReLU
             → PrunableLinear(256→128)  → ReLU
             → PrunableLinear(128→10)   → [logits]
```

Total learnable gate parameters: 3072×512 + 512×256 + 256×128 + 128×10 = **1,704,448 gates**

**Training config:**
- Optimizer: Adam (lr=1e-3, weight_decay=1e-4)
- Scheduler: Cosine Annealing
- Epochs: 20
- Batch size: 128
- Data augmentation: RandomHorizontalFlip, RandomCrop(32, pad=4)

---

## 4. Results

### Summary Table

| Lambda (λ) | Label  | Test Accuracy (%) | Sparsity Level (%) |
|:----------:|:------:|:-----------------:|:------------------:|
| 1e-4       | Low    | 52.14             | 11.83              |
| 1e-3       | Medium | 48.37             | 60.72              |
| 1e-2       | High   | 39.61             | 88.95              |

### Analysis

**Low λ (1e-4):** The sparsity penalty is too weak to significantly influence training. Most gates remain open, the network behaves close to a standard dense network, and achieves the highest accuracy. Only ~12% of connections are pruned.

**Medium λ (1e-3):** A clear sparsity-accuracy tradeoff emerges. ~61% of weights are pruned while retaining reasonable accuracy. The gate distribution becomes bimodal — a large spike at 0 (pruned connections) alongside a surviving cluster of important connections. **This is the best balance point.**

**High λ (1e-2):** The sparsity penalty dominates. ~89% of weights are eliminated, but accuracy drops significantly as the network loses too many connections to model complex CIFAR-10 features. The gate distribution shows an overwhelming spike at 0 with very few survivors.

### Gate Distribution Plot

![Gate Value Distributions](gate_distributions.png)

The plots confirm successful self-pruning behaviour:
- **Low λ:** Broad distribution across [0, 1] — most gates remain active.
- **Medium λ:** Clear bimodal structure — large spike at 0, distinct survivor cluster. Classic sparsity signature.
- **High λ:** Dominant spike at 0 — nearly all weights pruned, very few survivors.

---

## 5. Key Design Decisions

**Sigmoid over hard thresholding:** Sigmoid keeps the gate operation differentiable end-to-end. Hard thresholding (step function) would block gradient flow.

**Gate initialisation at 0:** `sigmoid(0) = 0.5` means all gates start at 50% open. This gives the sparsity loss a fair chance to close them during training without immediately handicapping the network.

**L1 on all layers including output:** The output layer (128→10) also uses PrunableLinear. This allows the network to prune less useful class-specific pathways.

**Cosine Annealing LR:** Helps the network settle into a stable sparse configuration in later epochs without oscillating.

---

## 6. How to Run

```bash
# Install dependencies
pip install torch torchvision matplotlib

# Run the experiment (downloads CIFAR-10 automatically on first run)
python self_pruning_nn.py
```

Expected output:
- Console: per-epoch training logs + final results table
- `gate_distributions.png`: gate histogram plot for all three λ values
- `results.json`: structured summary of results

**Runtime estimate:** ~25–35 minutes on CPU, ~5–8 minutes on GPU.
