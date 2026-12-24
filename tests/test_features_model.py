import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from citation_intent.data import LABELS, generate_dataset, CitationExample
from citation_intent.features import FeatureExtractor, word_ngrams, char_ngrams, cue_scores, cue_features
from citation_intent.model import SoftmaxRegression, softmax, gradient_check
from citation_intent.baselines import MajorityBaseline, KeywordBaseline

def small():
    return generate_dataset(seed=11, n_train_per_class=40, n_val_per_class=10,
        n_test_per_class=10, n_held_template_per_class=10, n_held_domain_per_class=10)

class TestFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = small()
        cls.ext = FeatureExtractor(max_features=800)
        cls.X = cls.ext.fit_transform(cls.data["train"])
    def test_word_ngrams(self):
        self.assertIn("w:future work", word_ngrams(["future","work","here"]))
        self.assertIn("w:future", word_ngrams(["future","work"]))
    def test_char_ngrams(self):
        grams = char_ngrams("future")
        self.assertTrue(any(g.startswith("c:") for g in grams))
        self.assertTrue(all(5 <= len(g) <= 7 for g in grams))
    def test_matrix_shape(self):
        self.assertEqual(self.X.shape[0], len(self.data["train"]))
        self.assertEqual(self.X.shape[1], self.ext.n_features)
    def test_tfidf_block_normalised(self):
        block = self.X[:, :len(self.ext.vocab)]
        norms = np.linalg.norm(block, axis=1)
        self.assertTrue(np.allclose(norms[norms > 0], 1.0, atol=1e-6))
    def test_feature_names_length(self):
        self.assertEqual(len(self.ext.feature_names()), self.ext.n_features)
    def test_transform_unseen_text(self):
        ex = CitationExample("Zqx wobble [9] frobnicate.", "background", "x", "Methods", 0.4, "t", "s")
        X = self.ext.transform([ex]); self.assertEqual(X.shape, (1, self.ext.n_features))
    def test_unfitted_raises(self):
        with self.assertRaises(RuntimeError):
            FeatureExtractor().transform(self.data["train"][:2])
    def test_cue_scores_detect_critique(self):
        s = cue_scores("However, a key limitation is that it fails and overlooks confounding.")
        self.assertEqual(max(s, key=s.get), "critique")
    def test_cue_feature_length(self):
        self.assertGreater(len(cue_features("future work")), 40)

class TestModel(unittest.TestCase):
    def test_softmax_rows_sum_to_one(self):
        P = softmax(np.random.default_rng(0).normal(size=(5, 6)))
        self.assertTrue(np.allclose(P.sum(axis=1), 1.0))
    def test_softmax_stable_large_logits(self):
        P = softmax(np.array([[1000.0, 1001.0, 999.0]]))
        self.assertTrue(np.all(np.isfinite(P)))
    def test_gradient_check(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(20, 15)); y = rng.integers(0, 6, size=20)
        model = SoftmaxRegression(15, 6, l2=1e-3)
        self.assertLess(gradient_check(model, X, y), 1e-4)
    def test_training_reduces_loss_and_learns(self):
        data = small(); ext = FeatureExtractor(max_features=1200)
        X = ext.fit_transform(data["train"]); Xt = ext.transform(data["test"])
        y = np.array([LABELS.index(e.label) for e in data["train"]])
        yt = np.array([LABELS.index(e.label) for e in data["test"]])
        model = SoftmaxRegression(ext.n_features, 6, seed=0)
        before = model.loss(X, y)
        model.fit(X, y, epochs=25, lr=0.05)
        self.assertLess(model.loss(X, y), before)
        self.assertGreater(np.mean(model.predict(Xt) == yt), 0.6)
    def test_predict_proba_shape(self):
        model = SoftmaxRegression(10, 6)
        self.assertEqual(model.predict_proba(np.zeros((3, 10))).shape, (3, 6))
    def test_top_features(self):
        model = SoftmaxRegression(10, 6)
        tops = model.top_features([f"f{i}" for i in range(10)], 0, k=3)
        self.assertEqual(len(tops), 3)

class TestBaselines(unittest.TestCase):
    def test_majority(self):
        data = small(); base = MajorityBaseline().fit(data["train"])
        pred = base.predict(data["test"])
        self.assertEqual(len(pred), len(data["test"])); self.assertEqual(len(set(pred.tolist())), 1)
    def test_keyword_future(self):
        self.assertEqual(KeywordBaseline().predict_one(
            "Future work should extend this; future research is needed."), "future_work")
    def test_keyword_method(self):
        self.assertEqual(KeywordBaseline().predict_one(
            "We adopt and we use the protocol following the earlier study."), "method_use")
    def test_keyword_returns_valid_label(self):
        self.assertIn(KeywordBaseline().predict_one("Something entirely neutral."), LABELS)
if __name__ == "__main__": unittest.main()
