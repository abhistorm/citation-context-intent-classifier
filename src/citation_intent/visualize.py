"""Plots generated from actual run data (matplotlib, Agg backend)."""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .data import LABELS

def plot_confusion(cm, path, title="Confusion matrix (test split)"):
    cm=np.asarray(cm,dtype=float)
    norm=cm/np.maximum(cm.sum(axis=1,keepdims=True),1)
    fig,ax=plt.subplots(figsize=(7.5,6))
    im=ax.imshow(norm,cmap="Blues",vmin=0,vmax=1)
    ax.set_xticks(range(len(LABELS))); ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS,rotation=35,ha="left"); ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j,i,f"{int(cm[i,j])}\n{norm[i,j]:.2f}",ha="center",va="center",
                    color="white" if norm[i,j]>0.55 else "black",fontsize=8)
    fig.colorbar(im,ax=ax,label="Row-normalised share"); fig.tight_layout()
    fig.savefig(path,dpi=160); plt.close(fig)

def plot_split_comparison(results, path):
    splits=["test","held_template","held_domain"]
    labels=["Test\n(same templates/domains)","Held-out\ntemplates","Held-out\ndomains"]
    systems=[("model","Softmax TF-IDF model","#2563eb"),
             ("keyword","Keyword baseline","#f59e0b"),
             ("majority","Majority baseline","#9ca3af")]
    x=np.arange(len(splits)); width=0.25
    fig,ax=plt.subplots(figsize=(8.5,5))
    for k,(key,name,colour) in enumerate(systems):
        vals=[results[s][key]["macro_f1"] for s in splits]
        bars=ax.bar(x+(k-1)*width,vals,width,label=name,color=colour)
        for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+0.015,f"{v:.3f}",ha="center",fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("Macro-F1")
    ax.set_ylim(0,1.08); ax.set_title("Generalisation: macro-F1 by split and system (synthetic data)")
    ax.legend(frameon=False); ax.grid(axis="y",alpha=0.3); fig.tight_layout()
    fig.savefig(path,dpi=160); plt.close(fig)

def plot_per_class_and_training(results, history, path):
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(11,4.6))
    x=np.arange(len(LABELS)); width=0.38
    for k,split in enumerate(["test","held_template"]):
        vals=[results[split]["model"]["per_class"][l]["f1"] for l in LABELS]
        bars=ax1.bar(x+(k-0.5)*width,vals,width,
                     label="Test" if k==0 else "Held-out templates",
                     color="#2563eb" if k==0 else "#f59e0b")
        for b,v in zip(bars,vals): ax1.text(b.get_x()+b.get_width()/2,v+0.015,f"{v:.2f}",ha="center",fontsize=8)
    ax1.set_xticks(x); ax1.set_xticklabels(LABELS,rotation=30,ha="left")
    ax1.set_ylabel("F1"); ax1.set_ylim(0,1.1); ax1.set_title("Per-class F1")
    ax1.legend(frameon=False); ax1.grid(axis="y",alpha=0.3)
    ep=[h["epoch"] for h in history]
    ax2.plot(ep,[h["train_loss"] for h in history],label="Train loss",color="#2563eb")
    if history and "val_loss" in history[0]:
        ax2.plot(ep,[h["val_loss"] for h in history],label="Val loss",color="#f59e0b")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Cross-entropy + L2")
    ax2.set_title("Training curve (Adam, from scratch)"); ax2.legend(frameon=False)
    ax2.grid(alpha=0.3); fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)
