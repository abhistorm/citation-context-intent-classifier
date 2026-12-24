#!/usr/bin/env python3
"""Classify a few hand-written (synthetic) citation contexts."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from citation_intent.data import LABELS, CitationExample
from citation_intent.pipeline import run_experiment
SAMPLES = [
    ("We adopt the approach of [12] and apply it to our cohort.", "Methods", 0.4),
    ("However, [7] did not account for confounding, which limits their conclusions.", "Discussion", 0.8),
    ("Our results are consistent with [21], who reported similar effects.", "Results", 0.65),
    ("Future work should extend the framework of [3] to larger samples.", "Conclusion", 0.95),
]
if __name__ == "__main__":
    _, model, extractor, _ = run_experiment(verbose=False)
    for text, section, pos in SAMPLES:
        ex = CitationExample(text, "background", "unknown", section, pos, "demo", "demo")
        probs = model.predict_proba(extractor.transform([ex]))[0]
        best = LABELS[int(probs.argmax())]
        print(f"{best:16s} {probs.max():.3f}  {text}")
