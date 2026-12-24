import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from citation_intent.data import (LABELS, DOMAINS, HELDOUT_DOMAINS, TRAIN_TEMPLATES,
    HELDOUT_TEMPLATES, generate_dataset, normalise_text, label_counts)

class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = generate_dataset(seed=7, n_train_per_class=30, n_val_per_class=10,
            n_test_per_class=10, n_held_template_per_class=10, n_held_domain_per_class=10)
    def test_six_labels(self): self.assertEqual(len(LABELS), 6)
    def test_split_sizes(self):
        self.assertEqual(len(self.data["train"]), 180)
        self.assertEqual(len(self.data["test"]), 60)
    def test_balanced_train(self):
        counts = label_counts(self.data["train"])
        self.assertEqual(set(counts.values()), {30})
    def test_held_template_templates_disjoint(self):
        train_ids = {e.template_id.split(":")[-1] for e in self.data["train"]}
        held = {e.template_id for e in self.data["held_template"]}
        self.assertTrue(all(h.startswith("held:") for h in held))
        self.assertTrue(all(e.template_id.startswith("train:") for e in self.data["train"]))
    def test_held_domain_domains_disjoint(self):
        train_domains = {e.domain for e in self.data["train"]}
        held_domains = {e.domain for e in self.data["held_domain"]}
        self.assertTrue(train_domains <= set(DOMAINS))
        self.assertEqual(held_domains, set(HELDOUT_DOMAINS))
        self.assertFalse(train_domains & held_domains)
    def test_templates_disjoint_text(self):
        for label in LABELS:
            self.assertFalse(set(TRAIN_TEMPLATES[label]) & set(HELDOUT_TEMPLATES[label]))
    def test_template_counts(self):
        for label in LABELS:
            self.assertGreaterEqual(len(TRAIN_TEMPLATES[label]), 10)
            self.assertGreaterEqual(len(HELDOUT_TEMPLATES[label]), 5)
    def test_deterministic(self):
        a = generate_dataset(seed=3, n_train_per_class=5, n_val_per_class=2,
            n_test_per_class=2, n_held_template_per_class=2, n_held_domain_per_class=2)
        b = generate_dataset(seed=3, n_train_per_class=5, n_val_per_class=2,
            n_test_per_class=2, n_held_template_per_class=2, n_held_domain_per_class=2)
        self.assertEqual([e.text for e in a["train"]], [e.text for e in b["train"]])
    def test_positions_in_range(self):
        for split in self.data.values():
            for e in split: self.assertTrue(0 < e.position < 1)
    def test_every_example_has_citation_marker(self):
        for split in self.data.values():
            for e in split:
                self.assertTrue("[" in e.text or "et al" in e.text or "&" in e.text, e.text)
    def test_normalise_removes_citation_id(self):
        self.assertIn("cite", normalise_text("As shown in [123], x improves.").lower())
        self.assertNotIn("123", normalise_text("As shown in [123], x improves."))
    def test_normalise_author_year(self):
        out = normalise_text("Results (Chen et al., 2021) agree.")
        self.assertNotIn("2021", out); self.assertNotIn("chen", out)
    def test_normalise_numbers(self):
        self.assertNotIn("42", normalise_text("improves by 42% overall"))
if __name__ == "__main__": unittest.main()
