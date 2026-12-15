import os
import unittest
import torch
import numpy as np
import pandas as pd

from src.data.preprocess import map_kabco_severity
from src.models.factory import build_model
from src.training.trainer import EarlyStopping
from src.carbon.optimizer import CarbonAwareOptimizer
from src.models.hybrid import ProbabilityEnsemble

class TestMultimodalFramework(unittest.TestCase):

    def test_kabco_mapping(self):
        mapping = {
            "low": [0, 1],
            "medium": [2],
            "high": [3, 4]
        }
        series = pd.Series([0, 1, 2, 3, 4, 9])
        mapped = map_kabco_severity(series, mapping)
        self.assertEqual(mapped[0], 0)
        self.assertEqual(mapped[1], 0)
        self.assertEqual(mapped[2], 1)
        self.assertEqual(mapped[3], 2)
        self.assertEqual(mapped[4], 2)
        self.assertTrue(pd.isna(mapped[5]))

    def test_vision_models_forward(self):
        dummy_input = torch.randn(2, 3, 224, 224)
        models = ["cnn", "vit", "swin", "maxvit"]

        for m_name in models:
            model = build_model(m_name, num_classes=3, pretrained=False)
            model.eval()
            with torch.no_grad():
                out = model(dummy_input)
            self.assertEqual(out.shape, (2, 3), f"{m_name} output shape mismatch: {out.shape}")

    def test_early_stopping(self):
        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(1, 1)

        model = DummyModel()
        es = EarlyStopping(patience=3, min_delta=0.01, verbose=False)

        # Improving losses
        self.assertFalse(es.step(1.0, model, epoch=0))
        self.assertFalse(es.step(0.8, model, epoch=1))
        # Plateau
        self.assertFalse(es.step(0.81, model, epoch=2))
        self.assertFalse(es.step(0.82, model, epoch=3))
        # Trigger
        triggered = es.step(0.83, model, epoch=4)
        self.assertTrue(triggered)
        self.assertTrue(es.early_stop)

    def test_probability_ensemble_uses_soft_voting(self):
        class FixedModel(torch.nn.Module):
            def __init__(self, logits):
                super().__init__()
                self.register_buffer("logits", torch.tensor(logits, dtype=torch.float32))

            def forward(self, inputs):
                return self.logits.expand(inputs.shape[0], -1)

        model = ProbabilityEnsemble(
            [FixedModel([4.0, 0.0]), FixedModel([0.0, 4.0])],
            [3.0, 1.0],
            ["first", "second"]
        )
        probabilities = torch.softmax(model(torch.zeros(2, 1)), dim=1)
        self.assertEqual(tuple(probabilities.shape), (2, 2))
        self.assertTrue(torch.allclose(probabilities.sum(dim=1), torch.ones(2)))
        self.assertGreater(probabilities[0, 0].item(), probabilities[0, 1].item())

    def test_carbon_optimizer_logic(self):
        optimizer = CarbonAwareOptimizer()
        dummy_summary = pd.DataFrame([{
            "model_name": "cnn",
            "duration_seconds": 100.0,
            "total_energy_kwh": 0.05,
            "emissions_kg_co2": 0.02
        }])
        temp_csv = "tests_emissions_temp.csv"
        dummy_summary.to_csv(temp_csv, index=False)

        try:
            analyzed = optimizer.analyze_scheduling_strategies(emissions_csv=temp_csv)
            self.assertIn("carbon_savings_percent", analyzed.columns)
            self.assertGreater(analyzed["carbon_savings_percent"].iloc[0], 50.0)
        finally:
            if os.path.exists(temp_csv):
                os.remove(temp_csv)

if __name__ == "__main__":
    unittest.main()
