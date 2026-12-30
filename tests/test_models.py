"""Unit tests for GNN fraud detection architectures."""

import unittest

import torch

from models.gnn_models import (
    EnhancedTemporalGNN,
    GraphSAGEFraudDetector,
    TemporalGNN,
)


class GNNModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.num_nodes = 20
        self.node_features = 8
        self.num_edges = 40
        self.x = torch.randn(self.num_nodes, self.node_features)
        self.edge_index = torch.randint(0, self.num_nodes, (2, self.num_edges))
        self.edge_attr = torch.randn(self.num_edges, 2)

    def test_temporal_gnn_forward_shape(self):
        model = TemporalGNN(self.node_features, hidden_channels=16, num_classes=2)
        out = model(self.x, self.edge_index, self.edge_attr)
        self.assertEqual(out.shape, (self.num_nodes, 2))
        self.assertFalse(torch.isnan(out).any())

    def test_enhanced_temporal_gnn_forward_shape(self):
        model = EnhancedTemporalGNN(self.node_features, hidden_channels=16, num_classes=2)
        out = model(self.x, self.edge_index, self.edge_attr)
        self.assertEqual(out.shape, (self.num_nodes, 2))
        self.assertFalse(torch.isnan(out).any())

    def test_graphsage_forward_shape(self):
        model = GraphSAGEFraudDetector(self.node_features, hidden_channels=16, num_classes=2)
        out = model(self.x, self.edge_index)
        self.assertEqual(out.shape, (self.num_nodes, 2))
        self.assertFalse(torch.isnan(out).any())


if __name__ == "__main__":
    unittest.main()
