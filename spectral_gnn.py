"""
Spectral GNN Financial Contagion
ChebNet on dynamic financial institution graphs for systemic risk prediction.
Compared against GCN (Kipf & Welling) and logistic regression baseline.
"""

import math
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ── Try importing PyG ──────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[WARNING] PyTorch not found. Using numpy-only spectral analysis.")

try:
    from torch_geometric.data import Data
    from torch_geometric.nn import ChebConv, GCNConv
    PYG_AVAILABLE = True and TORCH_AVAILABLE
except ImportError:
    PYG_AVAILABLE = False
    print("[WARNING] torch_geometric not found. Using numpy spectral GNN fallback.")

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, classification_report
from sklearn.model_selection import StratifiedKFold

try:
    import networkx as nx
    NX_AVAILABLE = True
except ImportError:
    NX_AVAILABLE = False

random.seed(42)
np.random.seed(42)


# ─────────────────────────────────────────────
# 1. Synthetic Financial Network Generation
# ─────────────────────────────────────────────

def generate_financial_network(n_institutions: int = 60,
                                seed: int = 42) -> dict:
    """
    Generate a synthetic financial network with realistic properties:
    - Power-law degree distribution (Barabási-Albert preferential attachment)
    - Edge weights = bilateral exposure (log-normal)
    - Node features = balance sheet indicators
    """
    rng = np.random.default_rng(seed)

    # ── Adjacency matrix (Barabási-Albert style) ──
    n = n_institutions
    # Start with a small clique of 5 core institutions (too-big-to-fail)
    adj = np.zeros((n, n))
    core_size = 5
    for i in range(core_size):
        for j in range(i + 1, core_size):
            adj[i, j] = adj[j, i] = rng.lognormal(mean=4.0, sigma=1.0)

    # Add remaining institutions via preferential attachment
    degrees = adj.sum(axis=1)
    for new_node in range(core_size, n):
        # Connect to m=3 existing nodes (preferential attachment)
        m = min(3, new_node)
        raw = degrees[:new_node] + 1e-6
        prob = raw / raw.sum()
        connected = rng.choice(new_node, size=m, replace=False, p=prob)
        for c in connected:
            w = rng.lognormal(mean=2.0, sigma=1.5)
            adj[new_node, c] = adj[c, new_node] = w
            degrees[new_node] += w
            degrees[c] += w

    # ── Node features: balance sheet indicators ──
    leverage_ratio = rng.uniform(5, 50, n)           # debt/equity
    total_assets = rng.lognormal(mean=10, sigma=2, size=n)  # log billions €
    interbank_exposure = degrees / (degrees.max() + 1e-6)   # normalized degree
    tier1_capital = rng.uniform(0.05, 0.15, n)       # Basel Tier 1 ratio
    liquidity_ratio = rng.uniform(0.8, 1.5, n)       # LCR approximation
    size_rank = np.argsort(np.argsort(total_assets)) / n  # size percentile

    features = np.column_stack([
        leverage_ratio / 50,
        np.log1p(total_assets) / 15,
        interbank_exposure,
        tier1_capital,
        liquidity_ratio / 1.5,
        size_rank,
    ])

    return {
        'adj': adj,
        'features': features,
        'n': n,
        'degree': degrees,
        'total_assets': total_assets,
    }


def simulate_contagion(network: dict, shock_institution: int = 0) -> np.ndarray:
    """
    Simulate contagion (1-hop model): the shocked institution and its direct
    neighbors are marked stressed. This is repeated for many different shocked
    institutions in build_dataset; nodes that appear in many scenarios' stressed
    sets (hub nodes) get label=1 in the final aggregated labeling.
    Returns binary stress labels: 1 = stressed, 0 = healthy.
    """
    n = network['n']
    adj = (network['adj'] > 0).astype(float)  # binary adjacency

    stressed = np.zeros(n, dtype=int)
    stressed[shock_institution] = 1

    # 1-hop: direct neighbors of the shocked institution
    for j in range(n):
        if adj[shock_institution, j] > 0:
            stressed[j] = 1

    return stressed


def build_dataset(network: dict, n_scenarios: int = 30) -> tuple:
    """
    Build (features, labels) by simulating contagion from different initial shocks.
    Each scenario gives a different stress labeling.
    All scenarios share the same graph structure.
    """
    all_labels = []
    n = network['n']

    for shock_node in random.sample(range(n), min(n_scenarios, n)):
        labels = simulate_contagion(network, shock_institution=shock_node)
        all_labels.append(labels)

    # Aggregate: a node is "at-risk" if stressed in ≥40% of scenarios
    label_matrix = np.stack(all_labels, axis=0)  # (n_scenarios, n_nodes)
    stress_frequency = label_matrix.mean(axis=0)
    binary_labels = (stress_frequency >= 0.4).astype(int)

    return network['features'], binary_labels, stress_frequency


# ─────────────────────────────────────────────
# 2. Spectral Graph Convolution (numpy fallback)
# ─────────────────────────────────────────────

class SpectralGNNNumpy:
    """
    Simplified spectral GNN using Chebyshev polynomials, implemented in numpy.
    Used when PyTorch Geometric is not available.
    """

    def __init__(self, K: int = 2, hidden: int = 32, lr: float = 0.01,
                 n_epochs: int = 200):
        self.K = K
        self.hidden = hidden
        self.lr = lr
        self.n_epochs = n_epochs
        self.W1 = None
        self.W2 = None

    def _normalize_laplacian(self, adj: np.ndarray) -> np.ndarray:
        """Compute normalized Laplacian L = I - D^(-1/2) A D^(-1/2)."""
        n = adj.shape[0]
        d = adj.sum(axis=1)
        d_inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(d), 0)
        D_inv_sqrt = np.diag(d_inv_sqrt)
        L = np.eye(n) - D_inv_sqrt @ adj @ D_inv_sqrt
        # Rescale to [-1, 1]: L_tilde = 2L/lambda_max - I
        eigenvalues = np.linalg.eigvalsh(L)
        lambda_max = eigenvalues.max()
        L_tilde = 2 * L / (lambda_max + 1e-9) - np.eye(n)
        return L_tilde

    def _chebyshev_basis(self, L_tilde: np.ndarray,
                          X: np.ndarray) -> np.ndarray:
        """Compute [T0(L)X, T1(L)X, ..., TK(L)X] and stack them."""
        T_prev = X.copy()
        T_curr = L_tilde @ X
        basis = [T_prev, T_curr]
        for _ in range(2, self.K + 1):
            T_next = 2 * L_tilde @ T_curr - T_prev
            basis.append(T_next)
            T_prev, T_curr = T_curr, T_next
        return np.concatenate(basis, axis=1)  # (n, (K+1)*F)

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def _relu(self, x):
        return np.maximum(0, x)

    def fit(self, adj: np.ndarray, X: np.ndarray, y: np.ndarray,
            train_mask: np.ndarray):
        n, F = X.shape
        L_tilde = self._normalize_laplacian(adj)

        # Weight initialization
        F_cheb = (self.K + 1) * F
        self.W1 = np.random.randn(F_cheb, self.hidden) * 0.1
        self.W2 = np.random.randn(self.hidden, 1) * 0.1

        for epoch in range(self.n_epochs):
            # Forward
            cheb_X = self._chebyshev_basis(L_tilde, X)
            H = self._relu(cheb_X @ self.W1)
            logits = H @ self.W2
            probs = self._sigmoid(logits.squeeze())

            # Loss (binary cross-entropy on train nodes)
            probs_train = probs[train_mask]
            y_train = y[train_mask].astype(float)
            loss = -np.mean(
                y_train * np.log(probs_train + 1e-9) +
                (1 - y_train) * np.log(1 - probs_train + 1e-9)
            )

            # Backward (gradient through W2 and W1)
            err = probs.copy()
            err[train_mask] -= y_train
            err /= max(len(train_mask), 1)

            dW2 = H.T @ err.reshape(-1, 1)
            dH = (err.reshape(-1, 1) * self.W2.T)
            dH_relu = dH * (H > 0)
            dW1 = cheb_X.T @ dH_relu

            self.W1 -= self.lr * dW1
            self.W2 -= self.lr * dW2

            if (epoch + 1) % 50 == 0:
                pred = (probs[train_mask] > 0.5).astype(int)
                acc = (pred == y_train).mean()
                print(f"    Epoch {epoch+1}/{self.n_epochs} "
                      f"| loss={loss:.4f} | train_acc={acc:.4f}")

    def predict_proba(self, adj: np.ndarray, X: np.ndarray) -> np.ndarray:
        L_tilde = self._normalize_laplacian(adj)
        cheb_X = self._chebyshev_basis(L_tilde, X)
        H = self._relu(cheb_X @ self.W1)
        logits = H @ self.W2
        return self._sigmoid(logits.squeeze())


# ─────────────────────────────────────────────
# 3. PyTorch Geometric models (ChebNet + GCN)
# ─────────────────────────────────────────────

if PYG_AVAILABLE:
    class ChebNetClassifier(nn.Module):
        def __init__(self, in_channels: int, hidden: int = 64,
                     K: int = 2, n_classes: int = 2):
            super().__init__()
            self.conv1 = ChebConv(in_channels, hidden, K=K)
            self.conv2 = ChebConv(hidden, hidden // 2, K=K)
            self.fc = nn.Linear(hidden // 2, n_classes)
            self.dropout = nn.Dropout(0.3)

        def forward(self, x, edge_index, edge_weight=None):
            x = F.relu(self.conv1(x, edge_index, edge_weight))
            x = self.dropout(x)
            x = F.relu(self.conv2(x, edge_index, edge_weight))
            return self.fc(x)

    class GCNClassifier(nn.Module):
        def __init__(self, in_channels: int, hidden: int = 64,
                     n_classes: int = 2):
            super().__init__()
            self.conv1 = GCNConv(in_channels, hidden)
            self.conv2 = GCNConv(hidden, hidden // 2)
            self.fc = nn.Linear(hidden // 2, n_classes)
            self.dropout = nn.Dropout(0.3)

        def forward(self, x, edge_index, edge_weight=None):
            x = F.relu(self.conv1(x, edge_index, edge_weight))
            x = self.dropout(x)
            x = F.relu(self.conv2(x, edge_index, edge_weight))
            return self.fc(x)

    def adj_to_edge_index(adj: np.ndarray):
        """Convert dense adjacency matrix to COO edge_index + edge_weight."""
        rows, cols = np.nonzero(adj)
        edge_index = torch.tensor(np.stack([rows, cols]), dtype=torch.long)
        edge_weight = torch.tensor(adj[rows, cols], dtype=torch.float)
        return edge_index, edge_weight

    def train_pyg_model(model, data, n_epochs: int = 300,
                         lr: float = 1e-3) -> list:
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()
        losses = []
        for epoch in range(n_epochs):
            model.train()
            optimizer.zero_grad()
            out = model(data.x, data.edge_index, data.edge_attr)
            loss = criterion(out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if (epoch + 1) % 100 == 0:
                model.eval()
                with torch.no_grad():
                    out = model(data.x, data.edge_index, data.edge_attr)
                    pred = out.argmax(dim=1)
                    acc = (pred[data.train_mask] == data.y[data.train_mask]).float().mean()
                print(f"    Epoch {epoch+1}/{n_epochs} "
                      f"| loss={loss.item():.4f} | train_acc={acc:.4f}")
        return losses


# ─────────────────────────────────────────────
# 4. Logistic Regression Baseline
# ─────────────────────────────────────────────

def run_logistic_baseline(X: np.ndarray, y: np.ndarray,
                           train_mask: np.ndarray,
                           test_mask: np.ndarray) -> dict:
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_mask])
    X_test = scaler.transform(X[test_mask])
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, y[train_mask])
    pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)[:, 1]
    return {
        'method': 'Logistic Regression (no graph)',
        'f1': f1_score(y[test_mask], pred, average='macro', zero_division=0),
        'auc': roc_auc_score(y[test_mask], proba) if len(np.unique(y[test_mask])) > 1 else 0.5,
    }


# ─────────────────────────────────────────────
# 5. Visualization
# ─────────────────────────────────────────────

def plot_results(network: dict, labels: np.ndarray,
                 stress_freq: np.ndarray, results: list,
                 save_path: str = "gnn_contagion.png"):
    n = network['n']
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Left: network visualization (if networkx available)
    ax1 = axes[0]
    if NX_AVAILABLE:
        G = nx.from_numpy_array(network['adj'])
        pos = nx.spring_layout(G, seed=42, k=0.5)
        node_colors = ['red' if labels[i] == 1 else 'steelblue' for i in range(n)]
        node_sizes = [max(50, network['total_assets'][i] / 1e8) for i in range(n)]
        nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                               node_size=node_sizes, alpha=0.8, ax=ax1)
        nx.draw_networkx_edges(G, pos, alpha=0.1, ax=ax1, edge_color='gray')
        ax1.set_title("Financial Network\n(red = stressed institutions)")
        ax1.axis('off')
        from matplotlib.patches import Patch
        legend = [Patch(color='red', label='Stressed'), Patch(color='steelblue', label='Healthy')]
        ax1.legend(handles=legend, loc='upper right')
    else:
        ax1.text(0.5, 0.5, "networkx not installed\n(pip install networkx)",
                 ha='center', va='center', transform=ax1.transAxes)
        ax1.set_title("Financial Network (requires networkx)")

    # Middle: stress frequency distribution
    ax2 = axes[1]
    ax2.hist(stress_freq, bins=20, color='salmon', edgecolor='darkred', alpha=0.8)
    ax2.axvline(x=0.4, color='darkred', linestyle='--', label='Threshold 40%')
    ax2.set_title("Stress Frequency Across Contagion Scenarios")
    ax2.set_xlabel("Fraction of scenarios in which node is stressed")
    ax2.set_ylabel("Number of institutions")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Right: model comparison
    ax3 = axes[2]
    methods_short = []
    f1_vals = []
    auc_vals = []
    for r in results:
        methods_short.append(r['method'].split(' ')[0] + '\n' + r['method'].split(' ')[1] if len(r['method'].split()) > 1 else r['method'])
        f1_vals.append(r.get('f1', 0))
        auc_vals.append(r.get('auc', 0))
    x = np.arange(len(methods_short))
    w = 0.35
    ax3.bar(x - w/2, f1_vals, width=w, label='F1-macro', color='steelblue', alpha=0.8)
    ax3.bar(x + w/2, auc_vals, width=w, label='AUC-ROC', color='salmon', alpha=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels([r['method'].replace(' ', '\n', 1) for r in results], fontsize=7)
    ax3.set_title("Model Comparison")
    ax3.set_ylabel("Score")
    ax3.set_ylim(0, 1)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nGraph saved: {save_path}")


# ─────────────────────────────────────────────
# 6. Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  SPECTRAL GNN - FINANCIAL CONTAGION")
    print("=" * 60)

    N = 60  # number of institutions

    # ── Generate network ─────────────────────
    print(f"\n[1/4] Generating financial network ({N} institutions)...")
    network = generate_financial_network(n_institutions=N, seed=42)
    adj = network['adj']
    X = network['features']
    print(f"  Nodes: {N} | Features per node: {X.shape[1]}")
    print(f"  Edges: {(adj > 0).sum() // 2}")
    print(f"  Max bilateral exposure: {adj.max():.1f}")

    # ── Simulate contagion scenarios ─────────
    print(f"\n[2/4] Simulating 30 contagion scenarios...")
    X_feat, labels, stress_freq = build_dataset(network, n_scenarios=30)
    print(f"  Stressed institutions: {labels.sum()}/{N} "
          f"({labels.mean():.1%})")

    # ── Train/test split ─────────────────────
    n = len(labels)
    indices = np.arange(n)
    np.random.shuffle(indices)
    train_size = int(0.7 * n)
    train_idx = indices[:train_size]
    test_idx = indices[train_size:]
    train_mask = np.zeros(n, dtype=bool)
    train_mask[train_idx] = True
    test_mask = ~train_mask

    results = []

    # ── Logistic Regression baseline ─────────
    print(f"\n[3/4] Training classifiers...")
    print("  [a] Logistic Regression (no graph information)...")
    lr_result = run_logistic_baseline(X_feat, labels, train_idx, test_idx)
    results.append(lr_result)
    print(f"       F1={lr_result['f1']:.4f} | AUC={lr_result['auc']:.4f}")

    # ── Numpy Spectral GNN (fallback) ─────────
    if not PYG_AVAILABLE:
        print("  [b] Spectral GNN (numpy ChebNet K=2)...")
        cheb_np = SpectralGNNNumpy(K=2, hidden=32, lr=0.01, n_epochs=200)
        cheb_np.fit(adj, X_feat, labels, train_idx)
        proba_np = cheb_np.predict_proba(adj, X_feat)
        pred_np = (proba_np > 0.5).astype(int)
        f1_cheb = f1_score(labels[test_idx], pred_np[test_idx],
                           average='macro', zero_division=0)
        auc_cheb = roc_auc_score(labels[test_idx], proba_np[test_idx]) \
            if len(np.unique(labels[test_idx])) > 1 else 0.5
        r_cheb = {'method': 'ChebNet K=2 (numpy)', 'f1': f1_cheb, 'auc': auc_cheb}
        results.append(r_cheb)
        print(f"       F1={f1_cheb:.4f} | AUC={auc_cheb:.4f}")

    # ── PyTorch Geometric models ──────────────
    if PYG_AVAILABLE:
        edge_index, edge_weight = adj_to_edge_index(adj)
        data = Data(
            x=torch.FloatTensor(X_feat),
            edge_index=edge_index,
            edge_attr=edge_weight,
            y=torch.LongTensor(labels),
            train_mask=torch.BoolTensor(train_mask),
            test_mask=torch.BoolTensor(test_mask),
        )

        print("  [b] ChebNet K=2 (PyTorch Geometric)...")
        cheb_model = ChebNetClassifier(in_channels=X_feat.shape[1],
                                        hidden=64, K=2)
        train_pyg_model(cheb_model, data, n_epochs=300)
        cheb_model.eval()
        with torch.no_grad():
            out = cheb_model(data.x, data.edge_index, data.edge_attr)
            pred = out.argmax(dim=1).numpy()
            proba = F.softmax(out, dim=1).numpy()[:, 1]
        test_np = test_mask
        f1c = f1_score(labels[test_np], pred[test_np], average='macro', zero_division=0)
        auc_c = roc_auc_score(labels[test_np], proba[test_np]) \
            if len(np.unique(labels[test_np])) > 1 else 0.5
        results.append({'method': 'ChebNet K=2 (PyG)', 'f1': f1c, 'auc': auc_c})
        print(f"       F1={f1c:.4f} | AUC={auc_c:.4f}")

        print("  [c] GCN (Kipf & Welling, PyTorch Geometric)...")
        gcn_model = GCNClassifier(in_channels=X_feat.shape[1], hidden=64)
        train_pyg_model(gcn_model, data, n_epochs=300)
        gcn_model.eval()
        with torch.no_grad():
            out = gcn_model(data.x, data.edge_index, data.edge_attr)
            pred_gcn = out.argmax(dim=1).numpy()
            proba_gcn = F.softmax(out, dim=1).numpy()[:, 1]
        f1g = f1_score(labels[test_np], pred_gcn[test_np], average='macro', zero_division=0)
        auc_g = roc_auc_score(labels[test_np], proba_gcn[test_np]) \
            if len(np.unique(labels[test_np])) > 1 else 0.5
        results.append({'method': 'GCN Kipf&Welling', 'f1': f1g, 'auc': auc_g})
        print(f"       F1={f1g:.4f} | AUC={auc_g:.4f}")

    # ── Summary ───────────────────────────────
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    print(f"  {'Method':<35s} {'F1-macro':>10s} {'AUC-ROC':>10s}")
    print("  " + "-" * 55)
    for r in sorted(results, key=lambda x: x['f1'], reverse=True):
        print(f"  {r['method']:<35s} {r['f1']:>10.4f} {r.get('auc', 0):>10.4f}")

    # ── Network statistics ────────────────────
    print(f"\n[4/4] Network statistics (Laplacian spectral gap)...")
    degree = adj.sum(axis=1)
    D = np.diag(degree)
    L = D - adj
    d_sqrt_inv = np.where(degree > 0, 1 / np.sqrt(degree), 0)
    D_inv = np.diag(d_sqrt_inv)
    L_norm = D_inv @ L @ D_inv
    eigenvalues = np.linalg.eigvalsh(L_norm)
    eigenvalues_sorted = np.sort(eigenvalues)
    spectral_gap = eigenvalues_sorted[1] - eigenvalues_sorted[0]
    print(f"  Spectral gap (L1 - L0): {spectral_gap:.6f}")
    print(f"  (Small gap = bottleneck = easy contagion spread)")
    print(f"  L_max = {eigenvalues_sorted[-1]:.4f}")

    # ── Visualization ─────────────────────────
    print("\n[Saving visualization...]")
    try:
        plot_results(network, labels, stress_freq, results,
                     save_path="gnn_contagion.png")
    except Exception as e:
        print(f"  (Could not save graph: {e})")

    print("\n" + "=" * 60)
    print("  DONE")
    print("=" * 60)
