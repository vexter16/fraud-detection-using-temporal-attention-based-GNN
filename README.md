# Temporal Attention-Based Graph Neural Network for Fraud Detection

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)](https://pytorch.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyG-2.0%2B-orange)](https://pytorch-geometric.readthedocs.io/)

A modular **PyTorch Geometric** fraud detection framework that models financial transactions as a directed account-transaction graph, detects suspicious accounts/transactions using **Temporal Graph Attention Networks (GAT)** and **GraphSAGE**, and provides perturbation-based subgraph explainability and interactive network visualization.

---

## Overview

Traditional tabular fraud detectors analyze each transaction in isolation and miss relational schemes such as money laundering, structuring (smurfing), and mule-account networks. This repository implements an end-to-end graph pipeline (`~3,300` LOC):

- **Graph Construction (`utils/data_processing.py`, `utils/graph_builder.py`):** Converts **PaySim-formatted** CSV datasets (`step`, `type`, `amount`, `nameOrig`, `nameDest`, `isFraud`) or generated synthetic transaction logs into PyTorch Geometric `Data` objects with account-level node features and `(amount, time)` edge attributes.
- **Three GNN Architectures (`models/gnn_models.py`):**
  1. **`TemporalGNN`**: Two-layer `GATConv` with a learned sigmoid temporal-attention layer over `(amount, timestamp)` edge attributes.
  2. **`EnhancedTemporalGNN`**: Extends `TemporalGNN` with residual skip connections and `TemporalBatchNorm` for deeper, stabilized training.
  3. **`GraphSAGEFraudDetector`**: Inductive two-layer `SAGEConv` baseline for neighborhood sampling on large transaction graphs.
- **Subgraph Explainability (`models/explainer.py`):** `SimpleGNNExplainer` extracts $k$-hop neighborhoods around flagged nodes, estimates edge importance via perturbation, and generates human-readable risk explanations.
- **Dynamic Transaction Engine (`fraud_detection_system.py`):** Supports online graph updates, single/batch transaction scoring, model persistence, and live latency/alert tracking.
- **Visualization (`visualization/graph_viz.py`):** NetworkX / Matplotlib / Plotly visualizations of suspicious transaction subgraphs and evaluation curves.

---

## Repository Structure

```text
├── main.py                        # CLI for data generation, training, evaluation, and batch processing
├── demo.py                        # Interactive fraud-detection walkthrough
├── fraud_detection_system.py      # Dynamic transaction scoring & online graph update engine
├── models/
│   ├── gnn_models.py              # TemporalGNN, EnhancedTemporalGNN, GraphSAGEFraudDetector
│   └── explainer.py               # k-hop subgraph extraction & edge-importance explanations
├── utils/
│   ├── data_processing.py         # PaySim / synthetic data loading, node/edge features, splits
│   ├── graph_builder.py           # Dynamic NetworkX / PyG graph construction utilities
│   └── evaluation.py              # Classification metrics, ROC/PR curves, model comparison
├── visualization/
│   └── graph_viz.py               # Subgraph & fraud pattern plotting
├── tests/
│   └── test_models.py             # Forward-pass unit tests for all 3 GNN architectures
└── requirements.txt
```

---

## Getting Started

### 1. Installation

```bash
git clone https://github.com/vexter16/fraud-detection-using-temporal-attention-based-GNN.git
cd fraud-detection-using-temporal-attention-based-GNN

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Unit Tests

```bash
python3 -m unittest tests/test_models.py -v
```

### 3. Generate Synthetic Data or Supply PaySim CSV

```bash
# Option A: Generate synthetic PaySim-compatible transactions (default 5% fraud)
python main.py generate_data --records 5000 --output_dir data/

# Option B: Place a PaySim CSV (columns: step, type, amount, nameOrig, oldbalanceOrg,
# newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest, isFraud) under data/
```

### 4. Train, Evaluate & Run Demo

```bash
# Train EnhancedTemporalGNN on synthetic data (or pass --data_path data/paysim.csv)
python main.py train --synthetic --records 5000 --model_type enhanced_temporal_gnn --epochs 50 --visualize

# Evaluate a saved checkpoint
python main.py evaluate --model_path models/saved/enhanced_temporal_gnn_<timestamp>.pt --visualize

# Run the interactive demo
python demo.py --model_path models/saved/enhanced_temporal_gnn_<timestamp>.pt
```

> **Reproducibility Note:** Because performance depends heavily on dataset choice (synthetic generator vs. PaySim) and fraud-ratio imbalance, run `main.py evaluate` on your target dataset to generate exact precision, recall, F1, and ROC-AUC plots under `results/`.

---

## License

Apache 2.0 — see [`LICENSE`](LICENSE).
