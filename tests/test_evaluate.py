import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from citation_intent.data import LABELS
from citation_intent.evaluate import (confusion_matrix, classification_metrics,
    expected_calibration_error, sample_errors)
from citation_intent.data import CitationExample

class TestEvaluate(unittest.TestCase):
    def test_confusion_matrix_counts(self):
        C = confusion_matrix([0,0,1,5],[0,1,1,5])
        self.assertEqual(C[0,0],1); self.assertEqual(C[0,1],1); self.assertEqual(C.sum(),4)
    def test_perfect_metrics(self):
        y=list(range(6))*4; m=classification_metrics(y,y)
        self.assertEqual(m["accuracy"],1.0); self.assertEqual(m["macro_f1"],1.0)
    def test_all_wrong(self):
        m=classification_metrics([0]*6,[1]*6)
        self.assertEqual(m["accuracy"],0.0)
    def test_per_class_keys(self):
        m=classification_metrics([0,1,2],[0,1,3])
        self.assertEqual(set(m["per_class"]), set(LABELS))
        self.assertEqual(m["per_class"]["background"]["support"],1)
    def test_macro_f1_between_0_and_1(self):
        rng=np.random.default_rng(0)
        m=classification_metrics(rng.integers(0,6,200), rng.integers(0,6,200))
        self.assertTrue(0 <= m["macro_f1"] <= 1)
    def test_ece_perfect_confident(self):
        probs=np.eye(6); self.assertAlmostEqual(
            expected_calibration_error(probs, list(range(6))), 0.0, places=6)
    def test_ece_in_range(self):
        rng=np.random.default_rng(1); p=rng.random((50,6)); p/=p.sum(axis=1,keepdims=True)
        e=expected_calibration_error(p, rng.integers(0,6,50))
        self.assertTrue(0 <= e <= 1)
    def test_sample_errors_only_errors(self):
        ex=[CitationExample(f"t{i}","background","d","Results",0.6,"x","s") for i in range(4)]
        errs=sample_errors(ex,[0,1,2,3],[0,2,2,4],k=8)
        self.assertEqual(len(errs),2)
        self.assertEqual(errs[0]["true"], LABELS[1])
    def test_sample_errors_limit(self):
        ex=[CitationExample(f"t{i}","background","d","Results",0.6,"x","s") for i in range(20)]
        self.assertEqual(len(sample_errors(ex,[0]*20,[1]*20,k=3)),3)
if __name__ == "__main__": unittest.main()
