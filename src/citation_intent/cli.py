"""CLI: reproduce the experiment, or classify a single citation context."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from .data import LABELS, CitationExample
from .pipeline import run_experiment, save_results
from .visualize import plot_confusion, plot_split_comparison, plot_per_class_and_training

def main(argv=None):
    p=argparse.ArgumentParser(prog="citation-intent",
        description="Citation context intent classifier (synthetic data, NumPy from scratch)")
    sub=p.add_subparsers(dest="cmd",required=True)
    r=sub.add_parser("run",help="Train and evaluate; writes results.json and docs/images/*.png")
    r.add_argument("--seed",type=int,default=42); r.add_argument("--epochs",type=int,default=45)
    r.add_argument("--out",default="results.json"); r.add_argument("--images",default="docs/images")
    c=sub.add_parser("classify",help="Train quickly, then classify one citation sentence")
    c.add_argument("text"); c.add_argument("--section",default="Discussion")
    c.add_argument("--position",type=float,default=0.8); c.add_argument("--epochs",type=int,default=45)
    args=p.parse_args(argv)
    if args.cmd=="run":
        payload,model,extractor,data=run_experiment(seed=args.seed,epochs=args.epochs)
        save_results(payload,args.out)
        img=Path(args.images); img.mkdir(parents=True,exist_ok=True)
        plot_confusion(payload["results"]["test"]["model"]["confusion_matrix"],img/"confusion_matrix.png")
        plot_split_comparison(payload["results"],img/"split_comparison.png")
        plot_per_class_and_training(payload["results"],payload["history"],img/"per_class_and_training.png")
        print(f"Wrote {args.out} and 3 images to {img}/")
        return 0
    payload,model,extractor,data=run_experiment(epochs=args.epochs,verbose=False)
    ex=CitationExample(text=args.text,label="background",domain="unknown",
                       section=args.section,position=args.position,
                       template_id="cli",split="cli")
    probs=model.predict_proba(extractor.transform([ex]))[0]
    for label,prob in sorted(zip(LABELS,probs),key=lambda x:-x[1]):
        print(f"{label:16s} {prob:.3f}")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
