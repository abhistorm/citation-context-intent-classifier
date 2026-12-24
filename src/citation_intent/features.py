"""Feature extraction from scratch: word + character n-gram TF-IDF,
cue-phrase indicators, and section/position features."""
from __future__ import annotations
import math, re
from collections import Counter
import numpy as np
from .data import LABELS, SECTIONS, normalise_text

# Cue lexicons per intent. These are hand-written linguistic cues; the learned
# model also sees raw n-grams, and the keyword baseline uses only these.
CUES = {
 "background": ["well known","literature","previous studies","prior research","early work",
   "overview","foundational","body of work","has grown","dates back","established that"],
 "method_use": ["we adopt","we use","we employ","following","as described","protocol",
   "we replicate","toolkit","pipeline implements","build directly on","according to the method"],
 "comparison": ["compared with","in contrast","unlike","outperform","whereas","relative to",
   "higher","lower than","improves","differ from","in comparison","gain over"],
 "critique": ["limitation","fails","overlooks","weakness","drawback","suffers from",
   "did not account","unfortunately","remains unclear","confounding","prohibitive"],
 "result_support": ["consistent with","corroborates","in agreement","supports the",
   "align closely","confirms","reinforce","reproduce the","similar effects","echo"],
 "future_work": ["future work","future research","future","subsequent studies","open challenge",
   "promising avenue","further investigation","next steps","follow-up","leave"],
}

def word_ngrams(tokens, n_min=1, n_max=2):
    out=[]
    for n in range(n_min, n_max+1):
        for i in range(len(tokens)-n+1):
            out.append("w:"+" ".join(tokens[i:i+n]))
    return out

def char_ngrams(text, n_min=3, n_max=4):
    padded = f" {text} "
    out=[]
    for n in range(n_min, n_max+1):
        for i in range(len(padded)-n+1):
            out.append("c:"+padded[i:i+n])
    return out

def cue_features(text):
    """One count (log1p) per cue phrase, ordered by LABELS then lexicon order."""
    t = " " + normalise_text(text) + " "
    vals=[]
    for label in LABELS:
        for cue in CUES[label]:
            vals.append(math.log1p(t.count(cue)))
    return vals

def cue_scores(text):
    """Summed cue hits per label (used by the keyword baseline)."""
    t = " " + normalise_text(text) + " "
    return {label: sum(t.count(c) for c in CUES[label]) for label in LABELS}

class FeatureExtractor:
    """TF-IDF over word (1-2) + char (3-4) n-grams, plus dense cue/position
    features appended with a fixed weight. Fit on training data only."""
    def __init__(self, max_features=6000, min_df=2, dense_weight=1.5):
        self.max_features=max_features; self.min_df=min_df; self.dense_weight=dense_weight
        self.vocab={}; self.idf=None; self.n_dense=0
    def _terms(self, text):
        norm = normalise_text(text)
        return word_ngrams(norm.split()) + char_ngrams(norm)
    def _dense(self, example):
        vals = cue_features(example.text)
        vals += [1.0 if example.section==s else 0.0 for s in SECTIONS]
        vals += [example.position, example.position**2,
                 len(example.text.split())/40.0,
                 1.0 if "?" in example.text else 0.0]
        return vals
    def fit(self, examples):
        df=Counter()
        for e in examples:
            df.update(set(self._terms(e.text)))
        kept=[t for t,c in df.items() if c>=self.min_df]
        # Prefer frequent terms; deterministic tie-break by term string.
        kept.sort(key=lambda t:(-df[t], t))
        kept=kept[:self.max_features]
        self.vocab={t:i for i,t in enumerate(sorted(kept))}
        n=len(examples)
        self.idf=np.array([math.log((1+n)/(1+df[t]))+1.0 for t in sorted(kept)], dtype=np.float64)
        self.n_dense=len(self._dense(examples[0])) if examples else 0
        return self
    def transform(self, examples):
        if not self.vocab:
            raise RuntimeError("FeatureExtractor must be fitted before transform")
        X=np.zeros((len(examples), len(self.vocab)+self.n_dense), dtype=np.float64)
        for r,e in enumerate(examples):
            counts=Counter(t for t in self._terms(e.text) if t in self.vocab)
            for term,c in counts.items():
                j=self.vocab[term]
                X[r,j]=(1.0+math.log(c))*self.idf[j]   # sublinear TF x IDF
            norm=np.linalg.norm(X[r,:len(self.vocab)])
            if norm>0: X[r,:len(self.vocab)]/=norm
            X[r,len(self.vocab):]=np.array(self._dense(e))*self.dense_weight
        return X
    def fit_transform(self, examples):
        return self.fit(examples).transform(examples)
    @property
    def n_features(self): return len(self.vocab)+self.n_dense
    def feature_names(self):
        names=[t for t,_ in sorted(self.vocab.items(), key=lambda kv:kv[1])]
        names+=[f"cue:{l}:{c}" for l in LABELS for c in CUES[l]]
        names+=[f"section:{s}" for s in SECTIONS]+["position","position_sq","length","has_question"]
        return names
