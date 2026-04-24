"""
Self-Pruning Neural Network on CIFAR-10
========================================
Implements a feed-forward network where each weight has a learnable "gate"
(sigmoid-activated scalar). An L1 sparsity loss drives gates toward zero,
effectively pruning weak connections during training.

Usage:
    python self_pruning_network.py

Requirements:
    pip install torch torchvision matplotlib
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
from typing import List

# ─────────────────────────────────────────────
# 1. PrunableLinear Layer
# ─────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that augments each weight with a
    learnable gate_score.  During the forward pass:
        gates         = sigmoid(gate_scores)       ∈ (0, 1)
        pruned_weights = weight * gates             (element-wise)
        output         = x @ pruned_weights.T + bias

    Gradients flow through both `weight` and `gate_scores` automatically
    because all operations are differentiable PyTorch ops.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight & bias — initialised like nn.Linear
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

        # Gate scores — one per weight, initialised near 0 so sigmoid ≈ 0.5
        # (start in the middle; the sparsity loss will push them toward 0)
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Kaiming uniform init for weights (same as nn.Linear)
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute gates in (0, 1)
        gates = torch.sigmoid(self.gate_scores)          # shape: [out, in]
        # Element-wise mask on weights
        pruned_weights = self.weight * gates              # shape: [out, in]
        # Standard affine transform
        return F.linear(x, pruned_weights, self.bias)

    def gate_values(self) -> torch.Tensor:
        """Return the current gate values (detached, for analysis)."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity_penalty(self) -> torch.Tensor:
        """L1 norm of gate values — summed over all gates in this layer."""
        gates = torch.sigmoid(self.gate_scores)
        return gates.sum()                                # L1 of positives = sum


# ─────────────────────────────────────────────
# 2. Self-Pruning Network Architecture
# ─────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    3-hidden-layer feed-forward network for CIFAR-10 (10 classes).
    CIFAR-10 images are 32x32x3 → 3072 input features.
    All linear layers are PrunableLinear.
    """

    def __init__(self, hidden_sizes: List[int] = [512, 256, 128]):
        super().__init__()
        input_dim = 3 * 32 * 32   # 3072

        dims = [input_dim] + hidden_sizes + [10]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(PrunableLinear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:          # no activation after final layer
                layers.append(nn.BatchNorm1d(dims[i + 1]))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(0.3))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)          # flatten image
        return self.network(x)

    def prunable_layers(self) -> List[PrunableLinear]:
        """Return all PrunableLinear layers for penalty computation."""
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def sparsity_loss(self) -> torch.Tensor:
        """Aggregate L1 penalty across all prunable layers."""
        return sum(layer.sparsity_penalty() for layer in self.prunable_layers())

    def compute_sparsity_level(self, threshold: float = 1e-2) -> float:
        """
        Percentage of weights whose gate value is below `threshold`.
        High % → network is heavily pruned.
        """
        all_gates = torch.cat(
            [layer.gate_values().flatten() for layer in self.prunable_layers()]
        )
        pruned = (all_gates < threshold).float().sum()
        return (pruned / all_gates.numel() * 100).item()

    def all_gate_values(self) -> np.ndarray:
        """Concatenated gate values (numpy) across all layers — for plotting."""
        gates = torch.cat(
            [layer.gate_values().flatten() for layer in self.prunable_layers()]
        )
        return gates.numpy()


# ─────────────────────────────────────────────
# 3. Data Loading
# ─────────────────────────────────────────────

def get_dataloaders(batch_size: int = 128):
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train
    )
    test_set = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test
    )

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=256,
                              shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


# ─────────────────────────────────────────────
# 4. Training Loop
# ─────────────────────────────────────────────

def train(model: SelfPruningNet,
          train_loader: DataLoader,
          optimizer: optim.Optimizer,
          lam: float,
          device: torch.device) -> float:
    """One epoch of training. Returns mean total loss."""
    model.train()
    total_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        # Forward pass
        logits = model(images)

        # Classification loss (cross-entropy)
        cls_loss = F.cross_entropy(logits, labels)

        # Sparsity regularisation — L1 on all gates
        sp_loss = model.sparsity_loss()

        # Combined loss
        loss = cls_loss + lam * sp_loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


# ─────────────────────────────────────────────
# 5. Evaluation
# ─────────────────────────────────────────────

def evaluate(model: SelfPruningNet,
             test_loader: DataLoader,
             device: torch.device) -> float:
    """Returns test accuracy (%)."""
    model.eval()
    correct = total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    return correct / total * 100


# ─────────────────────────────────────────────
# 6. Experiment Runner
# ─────────────────────────────────────────────

def run_experiment(lam: float,
                   train_loader: DataLoader,
                   test_loader: DataLoader,
                   device: torch.device,
                   epochs: int = 30) -> dict:
    """
    Train a SelfPruningNet for `epochs` epochs with sparsity coefficient `lam`.
    Returns a dict with test_accuracy, sparsity_level, and gate_values.
    """
    print(f"\n{'='*55}")
    print(f"  λ = {lam}  |  epochs = {epochs}")
    print(f"{'='*55}")

    model = SelfPruningNet(hidden_sizes=[512, 256, 128]).to(device)

    # Separate LR for gate_scores to allow faster gate convergence
    gate_params   = [p for n, p in model.named_parameters() if 'gate_scores' in n]
    other_params  = [p for n, p in model.named_parameters() if 'gate_scores' not in n]

    optimizer = optim.Adam([
        {'params': other_params, 'lr': 1e-3},
        {'params': gate_params,  'lr': 5e-3},
    ], weight_decay=1e-4)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        avg_loss = train(model, train_loader, optimizer, lam, device)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            acc      = evaluate(model, test_loader, device)
            sparsity = model.compute_sparsity_level()
            print(f"  Epoch {epoch:3d} | Loss: {avg_loss:.4f} | "
                  f"Acc: {acc:.2f}% | Sparsity: {sparsity:.1f}%")

    # Final evaluation
    test_acc = evaluate(model, test_loader, device)
    sparsity  = model.compute_sparsity_level()
    gates     = model.all_gate_values()

    print(f"\n  ✓ Final  →  Acc: {test_acc:.2f}%  |  Sparsity: {sparsity:.1f}%")
    return {
        'lam':          lam,
        'test_accuracy': test_acc,
        'sparsity_level': sparsity,
        'gate_values':   gates,
    }


# ─────────────────────────────────────────────
# 7. Plotting
# ─────────────────────────────────────────────

def plot_gate_distribution(results: List[dict], best_lam: float, save_path: str):
    """
    Plot gate-value histogram for the best model and a small multi-panel
    comparison across all λ values.
    """
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 4))
    if len(results) == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        gates = res['gate_values']
        ax.hist(gates, bins=80, color='steelblue', edgecolor='white',
                linewidth=0.3, alpha=0.85)
        ax.set_title(
            f"λ = {res['lam']}\n"
            f"Acc: {res['test_accuracy']:.1f}%  |  Sparsity: {res['sparsity_level']:.1f}%",
            fontsize=11
        )
        ax.set_xlabel("Gate value", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.set_xlim(0, 1)

        # Mark threshold
        ax.axvline(x=0.01, color='tomato', linestyle='--',
                   linewidth=1.2, label='threshold=0.01')
        ax.legend(fontsize=8)

    fig.suptitle("Distribution of Learned Gate Values", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Plot saved → {save_path}")


# ─────────────────────────────────────────────
# 8. Main
# ─────────────────────────────────────────────

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    torch.manual_seed(42)
    np.random.seed(42)

    train_loader, test_loader = get_dataloaders(batch_size=128)

    # Three lambda values: low / medium / high sparsity pressure
    lambdas = [1e-5, 1e-4, 1e-3]
    epochs  = 30          # increase to 60–100 for better accuracy in practice

    results = []
    for lam in lambdas:
        res = run_experiment(lam, train_loader, test_loader, device, epochs=epochs)
        results.append(res)

    # ── Summary table ──────────────────────────────────────
    print("\n" + "=" * 55)
    print(f"{'Lambda':<12} {'Test Acc (%)':>14} {'Sparsity (%)':>14}")
    print("-" * 55)
    for r in results:
        print(f"{r['lam']:<12} {r['test_accuracy']:>14.2f} {r['sparsity_level']:>14.1f}")
    print("=" * 55)

    # ── Plot gate distributions ────────────────────────────
    plot_path = '/mnt/user-data/outputs/gate_distribution.png'
    plot_gate_distribution(results, best_lam=lambdas[1], save_path=plot_path)

    print("\nDone! Check gate_distribution.png and report.md for full analysis.")


if __name__ == '__main__':
    main()