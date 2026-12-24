"""Evaluation metrics from scratch: accuracy, per-class precision/recall/F1,
macro-F1, confusion matrix, calibration (ECE) and error sampling."""
from __future__ import annotations
import numpy as np
from .data import LABELS

def confusion_matrix(y_true,y_pred,n_classes=len(LABELS)):
    C=np.zeros((n_classes,n_classes),dtype=int)
    for t,p in zip(y_true,y_pred): C[int(t),int(p)]+=1
    return C

def classification_metrics(y_true,y_pred):
    y_true=np.asarray(y_true); y_pred=np.asarray(y_pred)
    C=confusion_matrix(y_true,y_pred)
    per={}
    for i,label in enumerate(LABELS):
        tp=int(C[i,i]); fp=int(C[:,i].sum()-tp); fn=int(C[i,:].sum()-tp)
        prec=tp/(tp+fp) if tp+fp else 0.0
        rec=tp/(tp+fn) if tp+fn else 0.0
        f1=2*prec*rec/(prec+rec) if prec+rec else 0.0
        per[label]={"precision":round(prec,4),"recall":round(rec,4),
                    "f1":round(f1,4),"support":int(C[i,:].sum())}
    return {"accuracy":round(float(np.mean(y_true==y_pred)),4),
            "macro_f1":round(float(np.mean([v["f1"] for v in per.values()])),4),
            "per_class":per,"confusion_matrix":C.tolist()}

def expected_calibration_error(probs,y_true,n_bins=10):
    conf=probs.max(axis=1); pred=probs.argmax(axis=1)
    correct=(pred==np.asarray(y_true)).astype(float); ece=0.0
    for b in range(n_bins):
        lo,hi=b/n_bins,(b+1)/n_bins
        m=(conf>lo)&(conf<=hi)
        if m.sum(): ece+=m.mean()*abs(correct[m].mean()-conf[m].mean())
    return round(float(ece),4)

def sample_errors(examples,y_true,y_pred,k=8):
    out=[]
    for e,t,p in zip(examples,y_true,y_pred):
        if t!=p:
            out.append({"text":e.text,"true":LABELS[int(t)],"pred":LABELS[int(p)],
                        "domain":e.domain,"section":e.section})
        if len(out)>=k: break
    return out
