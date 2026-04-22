"""
Self-Pruning Neural Network on CIFAR-10
========================================
Implements a feed-forward network where each weight has a learnable "gate"
parameter. An L1 regularization term on the sigmoid-gated values drives most
gates toward 0, effectively pruning the network during training.

Usage:
    python self_pruning_nn.py

Requirements:
    pip install torch torchvision matplotlib
"""

import os
import json
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

# ──────────────────────────────────────────────
# 1.  PrunableLinear Layer
# ──────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that multiplies each weight by a
    learnable sigmoid gate before the matrix multiplication.

    Parameters
    ----------
    in_features  : int  – number of input features
    out_features : int  – number of output features
    bias         : bool – whether to add a bias term (default True)

    Internal parameters
    -------------------
    weight      : (out_features, in_features)  – standard weight matrix
    bias        : (out_features,)               – standard bias vector
    gate_scores : (out_features, in_features)  – raw (pre-sigmoid) gate values;
                  registered as a Parameter so the optimiser updates them too.

    Forward pass
    ------------
    gates          = sigmoid(gate_scores)           ∈ (0, 1)
    pruned_weights = weight ⊙ gates                 element-wise product
    output         = x @ pruned_weights.T + bias    standard linear op
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # ── Standard weight + bias ──────────────────────────────────────────
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        # ── Gate scores (same shape as weight) ──────────────────────────────
        # Initialised to a small positive value so sigmoid ≈ 0.5 at the start,
        # meaning all connections are initially ~half active.
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self._reset_parameters()

    def _reset_parameters(self):
        """Kaiming-uniform init for weight (matches nn.Linear); zeros for gates."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        # Initialise gate_scores near 0 → sigmoid ≈ 0.5 (neutral starting point)
        nn.init.zeros_(self.gate_scores)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: squash gate_scores into [0, 1]
        gates = torch.sigmoid(self.gate_scores)               # (out, in)

        # Step 2: element-wise product – prune weights whose gate → 0
        pruned_weights = self.weight * gates                  # (out, in)

        # Step 3: standard linear operation; gradients flow through both
        #         self.weight and self.gate_scores automatically via autograd.
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (post-sigmoid) as a flat tensor."""
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores).cpu().flatten()

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias={self.bias is not None}")


# ──────────────────────────────────────────────
# 2.  The Self-Pruning Network
# ──────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    A three-hidden-layer feed-forward network for CIFAR-10 (32×32×3 → 10 classes).
    Every linear layer is replaced with PrunableLinear so that the gate mechanism
    covers all learnable weight tensors.

    Architecture
    ------------
    Input  (3072)
    → PrunableLinear(3072, 1024) → BatchNorm → ReLU → Dropout(0.3)
    → PrunableLinear(1024,  512) → BatchNorm → ReLU → Dropout(0.3)
    → PrunableLinear( 512,  256) → BatchNorm → ReLU → Dropout(0.2)
    → PrunableLinear( 256,   10)
    """

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            PrunableLinear(3072, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            PrunableLinear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            PrunableLinear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),

            PrunableLinear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)          # flatten spatial dims
        return self.net(x)

    def prunable_layers(self):
        """Yield all PrunableLinear sub-modules."""
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                yield m

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of all gate values across every PrunableLinear layer.
        Minimising this term drives gates toward 0 (sparsity).
        """
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        for layer in self.prunable_layers():
            total = total + torch.sigmoid(layer.gate_scores).sum()
        return total

    def compute_sparsity(self, threshold: float = 1e-2) -> float:
        """
        Return the fraction of weights whose gate < threshold.
        A gate below the threshold is considered 'pruned'.
        """
        pruned = total = 0
        for layer in self.prunable_layers():
            gates = layer.get_gates()
            pruned += int((gates < threshold).sum().item())
            total  += gates.numel()
        return pruned / total if total > 0 else 0.0

    def all_gate_values(self) -> np.ndarray:
        """Concatenate all gate values into a single numpy array."""
        vals = []
        for layer in self.prunable_layers():
            vals.append(layer.get_gates().numpy())
        return np.concatenate(vals)


# ──────────────────────────────────────────────
# 3.  Data Loading
# ──────────────────────────────────────────────

def get_cifar10_loaders(batch_size: int = 256, num_workers: int = 2):
    """Download (if needed) and return CIFAR-10 train/test DataLoaders."""
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True,  download=True, transform=train_tf)
    test_set  = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_tf)

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers,
                              pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)
    return train_loader, test_loader


# ──────────────────────────────────────────────
# 4.  Training & Evaluation
# ──────────────────────────────────────────────

def train_one_epoch(model, loader, optimiser, lambda_sparse, device):
    """Run one full epoch; return (avg_total_loss, avg_clf_loss, avg_sparse_loss)."""
    model.train()
    total_loss_sum = clf_loss_sum = sparse_loss_sum = 0.0
    n_batches = len(loader)

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimiser.zero_grad()
        logits = model(images)

        clf_loss    = F.cross_entropy(logits, labels)
        sparse_loss = model.sparsity_loss()
        loss        = clf_loss + lambda_sparse * sparse_loss

        loss.backward()
        optimiser.step()

        total_loss_sum  += loss.item()
        clf_loss_sum    += clf_loss.item()
        sparse_loss_sum += sparse_loss.item()

    return (total_loss_sum / n_batches,
            clf_loss_sum   / n_batches,
            sparse_loss_sum / n_batches)


@torch.no_grad()
def evaluate(model, loader, device):
    """Return test accuracy (0-1 fraction)."""
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return correct / total


def train_model(lambda_sparse: float,
                epochs: int,
                train_loader,
                test_loader,
                device,
                lr: float = 1e-3,
                verbose: bool = True):
    """
    Train a SelfPruningNet with the given λ value.

    Returns
    -------
    model       : trained model
    test_acc    : final test accuracy (%)
    sparsity    : sparsity level (%)
    history     : list of dicts with per-epoch metrics
    """
    model = SelfPruningNet().to(device)
    optimiser = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    history = []
    print(f"\n{'='*60}")
    print(f"  Training with λ = {lambda_sparse:.0e}  |  epochs = {epochs}")
    print(f"{'='*60}")

    for epoch in range(1, epochs + 1):
        t_loss, c_loss, s_loss = train_one_epoch(
            model, train_loader, optimiser, lambda_sparse, device)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            acc      = evaluate(model, test_loader, device)
            sparsity = model.compute_sparsity()
            if verbose:
                print(f"  Epoch {epoch:3d}/{epochs} | "
                      f"Loss={t_loss:.4f}  CE={c_loss:.4f}  "
                      f"Sparse={s_loss:.1f} | "
                      f"Acc={acc*100:.1f}%  Sparse={sparsity*100:.1f}%")
            history.append({
                "epoch": epoch, "total_loss": t_loss,
                "clf_loss": c_loss, "sparse_loss": s_loss,
                "accuracy": acc, "sparsity": sparsity,
            })

    final_acc      = evaluate(model, test_loader, device) * 100
    final_sparsity = model.compute_sparsity() * 100

    print(f"\n  ── Final results ──")
    print(f"  Test Accuracy : {final_acc:.2f}%")
    print(f"  Sparsity      : {final_sparsity:.2f}%")

    return model, final_acc, final_sparsity, history


# ──────────────────────────────────────────────
# 5.  Plotting
# ──────────────────────────────────────────────

def plot_gate_distribution(model, lambda_val: float, save_path: str = None):
    """
    Plot the distribution of final gate values for a single trained model.
    A well-pruned model shows a spike at 0 and a secondary cluster > 0.
    """
    gates = model.all_gate_values()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5),
                             facecolor="#0f0f14")
    fig.suptitle(
        f"Gate Value Distribution  (λ = {lambda_val:.0e})",
        color="white", fontsize=15, fontweight="bold", y=1.01)

    colors = ["#00e5ff", "#ff4081"]

    # ── Left: full histogram ─────────────────────────────────────────────
    ax = axes[0]
    ax.set_facecolor("#1a1a24")
    ax.hist(gates, bins=100, color=colors[0], alpha=0.85, edgecolor="none")
    ax.set_xlabel("Gate value", color="white", fontsize=11)
    ax.set_ylabel("Count",      color="white", fontsize=11)
    ax.set_title("Full Distribution (0 → 1)",
                 color="white", fontsize=12, pad=10)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333344")

    # annotate spike at 0
    near_zero = float((gates < 0.01).mean() * 100)
    ax.text(0.02, 0.93, f"{near_zero:.1f}% of gates < 0.01",
            transform=ax.transAxes, color="#00e5ff",
            fontsize=10, bbox=dict(facecolor="#0f0f14", alpha=0.7, pad=4))

    # ── Right: zoom-in on non-zero region ────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor("#1a1a24")
    active_gates = gates[gates >= 0.01]
    if len(active_gates):
        ax2.hist(active_gates, bins=80, color=colors[1], alpha=0.85, edgecolor="none")
    ax2.set_xlabel("Gate value", color="white", fontsize=11)
    ax2.set_ylabel("Count",      color="white", fontsize=11)
    ax2.set_title("Active Gates Only (gate ≥ 0.01)",
                  color="white", fontsize=12, pad=10)
    ax2.tick_params(colors="white")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#333344")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"  Plot saved → {save_path}")
    plt.show()
    return fig


def plot_lambda_comparison(results: dict, save_path: str = None):
    """
    Bar chart comparing accuracy and sparsity for each λ value.
    """
    lambdas   = sorted(results.keys())
    accs      = [results[l]["accuracy"]  for l in lambdas]
    sparsities = [results[l]["sparsity"] for l in lambdas]
    labels    = [f"λ={l:.0e}" for l in lambdas]

    x = np.arange(len(lambdas))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(9, 5), facecolor="#0f0f14")
    ax1.set_facecolor("#1a1a24")

    bars1 = ax1.bar(x - width/2, accs,      width, color="#00e5ff",
                    alpha=0.85, label="Test Accuracy (%)")
    bars2 = ax1.bar(x + width/2, sparsities, width, color="#ff4081",
                    alpha=0.85, label="Sparsity Level (%)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, color="white", fontsize=11)
    ax1.set_ylabel("Percentage (%)", color="white", fontsize=11)
    ax1.set_ylim(0, 110)
    ax1.tick_params(colors="white")
    ax1.set_title("Accuracy vs Sparsity for Different λ Values",
                  color="white", fontsize=13, pad=12)
    for spine in ax1.spines.values():
        spine.set_edgecolor("#333344")

    # value labels on bars
    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 1.2, f"{bar.get_height():.1f}%",
                 ha="center", va="bottom", color="#00e5ff", fontsize=9)
    for bar in bars2:
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 1.2, f"{bar.get_height():.1f}%",
                 ha="center", va="bottom", color="#ff4081", fontsize=9)

    p1 = mpatches.Patch(color="#00e5ff", label="Test Accuracy (%)")
    p2 = mpatches.Patch(color="#ff4081", label="Sparsity Level (%)")
    ax1.legend(handles=[p1, p2], facecolor="#1a1a24",
               labelcolor="white", framealpha=0.9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"  Comparison plot saved → {save_path}")
    plt.show()
    return fig


# ──────────────────────────────────────────────
# 6.  Main
# ──────────────────────────────────────────────

def main():
    # ── Config ──────────────────────────────────────────────────────────
    EPOCHS     = 40
    BATCH_SIZE = 256
    LR         = 1e-3
    LAMBDAS    = [1e-5, 1e-4, 5e-4]   # low / medium / high sparsity

    device = (
        "cuda"  if torch.cuda.is_available() else
        "mps"   if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"Using device: {device}")

    train_loader, test_loader = get_cifar10_loaders(
        batch_size=BATCH_SIZE, num_workers=0)

    results      = {}
    trained_models = {}

    for lam in LAMBDAS:
        model, acc, sparsity, history = train_model(
            lambda_sparse=lam,
            epochs=EPOCHS,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            lr=LR,
        )
        results[lam] = {"accuracy": acc, "sparsity": sparsity, "history": history}
        trained_models[lam] = model

    # ── Print summary table ──────────────────────────────────────────────
    print("\n" + "="*55)
    print(f"  {'Lambda':<12}  {'Test Accuracy':>15}  {'Sparsity':>12}")
    print("  " + "-"*51)
    for lam in LAMBDAS:
        r = results[lam]
        print(f"  {lam:<12.0e}  {r['accuracy']:>14.2f}%  {r['sparsity']:>11.2f}%")
    print("="*55)

    # ── Choose the "best" model: highest accuracy ────────────────────────
    best_lam = max(results, key=lambda l: results[l]["accuracy"])
    print(f"\n  Best λ (highest accuracy): {best_lam:.0e}")

    # ── Plots ────────────────────────────────────────────────────────────
    plot_gate_distribution(
        trained_models[best_lam],
        lambda_val=best_lam,
        save_path="gate_distribution.png")

    plot_lambda_comparison(results, save_path="lambda_comparison.png")

    # ── Save results to JSON for the report ─────────────────────────────
    serialisable = {
        str(l): {"accuracy": v["accuracy"], "sparsity": v["sparsity"]}
        for l, v in results.items()
    }
    with open("results.json", "w") as f:
        json.dump(serialisable, f, indent=2)
    print("\n  Results saved to results.json")


if __name__ == "__main__":
    main()
