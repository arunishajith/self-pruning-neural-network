"""
Self-Pruning Neural Network on CIFAR-10
Tredence AI Engineering Intern – Case Study
Author: Aruni Shajith

Overview:
  A feed-forward neural network that learns to prune its own weights during training.
  Each weight has a learnable "gate" (sigmoid-activated scalar). An L1 sparsity penalty
  on the gate values drives most gates toward zero, effectively removing those weights.
  We compare three lambda (λ) values to demonstrate the sparsity-vs-accuracy tradeoff.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# ─────────────────────────────────────────────
# PART 1: PrunableLinear Layer
# ─────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A custom linear layer with learnable gate parameters.

    For each weight w_ij, we associate a gate score g_ij (same shape as weight).
    The gate is computed as: gate = sigmoid(gate_score)
    The effective (pruned) weight is: pruned_weight = weight * gate

    During training, the sparsity loss penalises large gate values (L1 norm),
    pushing them toward 0. Once a gate → 0, its corresponding weight is
    effectively removed from the network.

    Gradients flow through both `weight` and `gate_scores` because:
      - pruned_weights = self.weight * sigmoid(self.gate_scores)
      - Both tensors are registered nn.Parameters, so autograd tracks them.
      - F.linear uses pruned_weights in a differentiable op, so ∂Loss/∂weight
        and ∂Loss/∂gate_scores are both computed correctly by backprop.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias — same as nn.Linear
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # Gate scores: same shape as weight, initialised near 0
        # sigmoid(0) = 0.5  →  starts with ~50% gate open, network learns to close them
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Kaiming initialisation for weights (good default for ReLU networks)
        nn.init.kaiming_uniform_(self.weight, a=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute gates in [0, 1] via sigmoid
        gates = torch.sigmoid(self.gate_scores)          # shape: (out, in)

        # Element-wise multiply to get pruned weights
        pruned_weights = self.weight * gates             # shape: (out, in)

        # Standard linear transform: x @ pruned_weights.T + bias
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (detached from graph, for analysis)."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of gate values — used to build the total sparsity penalty."""
        gates = torch.sigmoid(self.gate_scores)
        return gates.abs().sum()   # gates are always ≥ 0, so abs() is redundant but explicit


# ─────────────────────────────────────────────
# Network Definition
# ─────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    3-hidden-layer feed-forward network using PrunableLinear layers.
    Input: 32×32×3 CIFAR-10 image (flattened to 3072)
    Output: 10 class logits
    """

    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512,  256)
        self.fc3 = PrunableLinear(256,  128)
        self.fc4 = PrunableLinear(128,  10)   # output layer also prunable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)          # flatten
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)                    # logits (no softmax; CrossEntropyLoss handles it)
        return x

    def total_sparsity_loss(self) -> torch.Tensor:
        """Sum the L1 gate norms across all PrunableLinear layers."""
        loss = torch.tensor(0.0)
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                loss = loss + module.sparsity_loss()
        return loss

    def sparsity_level(self, threshold: float = 1e-2) -> float:
        """
        Fraction of weights whose gate value is below `threshold`.
        A gate < threshold is considered pruned/dead.
        """
        total, pruned = 0, 0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = module.get_gates()
                pruned += (gates < threshold).sum().item()
                total  += gates.numel()
        return (pruned / total) * 100.0 if total > 0 else 0.0

    def all_gate_values(self) -> np.ndarray:
        """Collect all gate values as a flat numpy array for plotting."""
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                all_gates.append(module.get_gates().cpu().numpy().flatten())
        return np.concatenate(all_gates)


# ─────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────

def get_cifar10_loaders(batch_size: int = 128):
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root='./data', train=True,  download=True, transform=transform_train)
    test_set  = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test)

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=256,
                              shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


# ─────────────────────────────────────────────
# Training Loop
# ─────────────────────────────────────────────

def train(model, train_loader, optimizer, device, lam: float) -> tuple[float, float]:
    """One epoch of training. Returns (avg_total_loss, avg_classification_loss)."""
    model.train()
    total_loss_sum = 0.0
    cls_loss_sum   = 0.0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        logits = model(inputs)

        # Classification loss (Cross-Entropy)
        cls_loss = F.cross_entropy(logits, labels)

        # Sparsity loss (L1 on all gate values, scaled by λ)
        sparsity_loss = model.total_sparsity_loss().to(device)

        # Total loss
        loss = cls_loss + lam * sparsity_loss
        loss.backward()
        optimizer.step()

        total_loss_sum += loss.item()
        cls_loss_sum   += cls_loss.item()

    n = len(train_loader)
    return total_loss_sum / n, cls_loss_sum / n


def evaluate(model, test_loader, device) -> float:
    """Returns test accuracy (%) on CIFAR-10."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            preds = model(inputs).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    return 100.0 * correct / total


# ─────────────────────────────────────────────
# Main Experiment
# ─────────────────────────────────────────────

def run_experiment(lam: float, epochs: int, device, train_loader, test_loader,
                   label: str) -> dict:
    """Train one model with a given λ and return results."""
    print(f"\n{'='*55}")
    print(f"  λ = {lam}  ({label})")
    print(f"{'='*55}")

    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        total_loss, cls_loss = train(model, train_loader, optimizer, device, lam)
        scheduler.step()
        if epoch % 5 == 0 or epoch == 1:
            sparsity = model.sparsity_level()
            print(f"  Epoch {epoch:02d}/{epochs} | "
                  f"Total Loss: {total_loss:.4f} | "
                  f"CLS Loss: {cls_loss:.4f} | "
                  f"Sparsity: {sparsity:.1f}%")

    test_acc  = evaluate(model, test_loader, device)
    sparsity  = model.sparsity_level()
    all_gates = model.all_gate_values()

    print(f"\n  ✓ Final Test Accuracy : {test_acc:.2f}%")
    print(f"  ✓ Final Sparsity Level: {sparsity:.2f}%")

    return {
        "lambda": lam,
        "label":  label,
        "test_accuracy": test_acc,
        "sparsity": sparsity,
        "gate_values": all_gates,
        "model": model,
    }


def plot_gate_distributions(results: list[dict], save_path: str):
    """Plot gate value distributions for all λ experiments side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Gate Value Distributions for Different λ Values\n"
                 "(Successful pruning = large spike at 0, cluster away from 0)",
                 fontsize=13, fontweight='bold')

    colors = ['#2196F3', '#FF9800', '#F44336']

    for ax, res, color in zip(axes, results, colors):
        gates = res["gate_values"]
        ax.hist(gates, bins=80, color=color, alpha=0.85, edgecolor='white', linewidth=0.3)
        ax.set_title(
            f"λ = {res['lambda']}  ({res['label']})\n"
            f"Accuracy: {res['test_accuracy']:.2f}%  |  Sparsity: {res['sparsity']:.1f}%",
            fontsize=10
        )
        ax.set_xlabel("Gate Value (sigmoid output)", fontsize=9)
        ax.set_ylabel("Count", fontsize=9)
        ax.set_xlim(0, 1)
        ax.axvline(x=0.01, color='black', linestyle='--', linewidth=1,
                   label='Prune threshold (0.01)')
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nPlot saved → {save_path}")


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    EPOCHS     = 20
    BATCH_SIZE = 128
    LAMBDAS    = [
        (1e-4, "Low"),
        (1e-3, "Medium"),
        (1e-2, "High"),
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = get_cifar10_loaders(batch_size=BATCH_SIZE)

    results = []
    for lam, label in LAMBDAS:
        res = run_experiment(lam, EPOCHS, device, train_loader, test_loader, label)
        results.append(res)

    # ── Summary Table ──────────────────────────────
    print("\n" + "="*55)
    print("  RESULTS SUMMARY")
    print("="*55)
    print(f"  {'Lambda':<12} {'Label':<10} {'Test Acc (%)':<16} {'Sparsity (%)'}")
    print(f"  {'-'*50}")
    for r in results:
        print(f"  {r['lambda']:<12} {r['label']:<10} {r['test_accuracy']:<16.2f} {r['sparsity']:.2f}")

    # ── Gate Distribution Plot ──────────────────────
    plot_gate_distributions(results, "/home/claude/gate_distributions.png")

    # ── Save results for report generation ──────────
    import json
    summary = [
        {
            "lambda": r["lambda"],
            "label": r["label"],
            "test_accuracy": round(r["test_accuracy"], 2),
            "sparsity": round(r["sparsity"], 2),
        }
        for r in results
    ]
    with open("/home/claude/results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nDone. Results saved to results.json and gate_distributions.png")
