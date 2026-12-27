"""Check cached test readings without running a neural network."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from forwood.pipeline import Setup


class PredictionCacheTest(unittest.TestCase):
    def test_preview_and_full_inference_share_only_matching_views(self):
        calls = []

        def predict_windows(store, net, index, kind, *, tta, as_src):
            calls.append(tta)
            return np.array([tta], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train").mkdir()
            (root / "train/branch_references.csv").write_text("TreeID,Z\n")
            (root / "train/stem_references.csv").write_text("TreeID,Z,D\n")
            setup = Setup(tmp, tmp, device=None)
            setup.store = SimpleNamespace(index={"101": 0})
            stub = SimpleNamespace(predict_windows=predict_windows)
            with patch.dict(sys.modules, {"forwood.train": stub}):
                for views in (1, 4, 1, 4):
                    result = setup.read("b_bark_s0_f0.pt", None, "bark", ["101"],
                                        part="test", views=views)
                    self.assertEqual(result["101"].item(), views)
            self.assertEqual(calls, [1, 4])


if __name__ == "__main__":
    unittest.main()
