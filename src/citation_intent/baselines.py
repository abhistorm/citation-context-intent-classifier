"""Baselines: majority class and a hand-written keyword/cue rule classifier."""
from __future__ import annotations
from collections import Counter
import numpy as np
from .data import LABELS
from .features import cue_scores

class MajorityBaseline:
    def fit(self, examples):
        self.label=Counter(e.label for e in examples).most_common(1)[0][0]
        return self
    def predict(self, examples):
        return np.array([LABELS.index(self.label)]*len(examples))

class KeywordBaseline:
    """Pick the label whose cue lexicon matches most; ties broken by a fixed
    priority order (specific intents before generic background)."""
    PRIORITY=["critique","future_work","method_use","comparison","result_support","background"]
    def predict_one(self, text):
        scores=cue_scores(text)
        best=max(self.PRIORITY, key=lambda l:(scores[l], -self.PRIORITY.index(l)))
        return best
    def predict(self, examples):
        return np.array([LABELS.index(self.predict_one(e.text)) for e in examples])
