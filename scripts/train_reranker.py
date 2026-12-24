"""Task 3: train the passage reranker twice (hard and easy negatives) and freeze both.

  python scripts/train_reranker.py

1. Validation runs: both configurations are trained on the training families only, for
   each learning rate, and scored after every epoch on the held-out families.
2. One learning rate and epoch count is chosen for BOTH configurations (best mean
   validation MRR@5, then lowest validation loss, then fewer epochs), so the source of
   the negatives stays the only difference between them.
3. The preferred configuration is the one with the better validation score at that setting.
4. Both are retrained on all pairs with that setting and frozen by file hash in
   models/reranker.json. Public questions are never read here.

Validation ranking: each held-out question ranks every validation passage (its own
relevant and irrelevant ones plus those of the other held-out questions).
"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vaidhai import runtime  # noqa: E402
runtime.configure()

import torch  # noqa: E402

from vaidhai import config, rerank  # noqa: E402
from check_pairs import rule_problems  # noqa: E402

SEED = 13
LRS = [1e-5, 3e-5]
MAX_EPOCHS = 4


def groups(rows, kind):
    """One training group per question: its relevant passages and its `kind` negatives."""
    out = {}
    for r in rows:
        if r["label"] == 1 or r["pair_type"] == kind:
            out.setdefault(r["question_id"], []).append(r)
    return list(out.values())


def group_loss(model, tok, group):
    """Softmax cross-entropy of each relevant passage against the group's irrelevant ones."""
    logits = model(**rerank.encode(tok, group[0]["question"], [r["passage"] for r in group])).logits[:, 0]
    pos = [i for i, r in enumerate(group) if r["label"] == 1]
    neg = [i for i, r in enumerate(group) if r["label"] == 0]
    losses = [torch.nn.functional.cross_entropy(logits[[p] + neg].unsqueeze(0), torch.zeros(1, dtype=torch.long))
              for p in pos]
    return torch.stack(losses).mean()


def validate(model, tok, val_rows):
    """Mean MRR@5 and loss over held-out questions, and the per-question scores."""
    model.eval()
    passages = {r["passage_id"]: r["passage"] for r in val_rows}
    ids = list(passages)
    preds, rr, losses = [], [], []
    with torch.inference_mode():
        for qid in sorted({r["question_id"] for r in val_rows}):
            own = [r for r in val_rows if r["question_id"] == qid]
            relevant = {r["passage_id"] for r in own if r["label"] == 1}
            scores = []
            for s in range(0, len(ids), 8):
                enc = rerank.encode(tok, own[0]["question"], [passages[i] for i in ids[s:s + 8]])
                scores += model(**enc).logits[:, 0].tolist()
            ranked = sorted(zip(ids, scores), key=lambda x: -x[1])
            first = next(k for k, (i, _) in enumerate(ranked, 1) if i in relevant)
            rr.append(1 / first if first <= 5 else 0.0)
            losses.append(group_loss(model, tok, own).item())
            preds += [{"question_id": qid, "rank": k, "passage_id": i, "score": round(sc, 4),
                       "label": int(i in relevant)} for k, (i, sc) in enumerate(ranked, 1)]
    return sum(rr) / len(rr), sum(losses) / len(losses), preds


def train(rows, kind, lr, epochs, log, tag, val_rows=None):
    random.seed(SEED); torch.manual_seed(SEED)
    tok, model = rerank.load_model(rerank.BASE_MODEL)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    gs, history = groups(rows, kind), []
    for epoch in range(1, epochs + 1):
        model.train(); random.shuffle(gs)
        t, total = time.perf_counter(), 0.0
        for g in gs:
            loss = group_loss(model, tok, g)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad()
            total += loss.item()
        rec = {"run": tag, "negatives": kind, "lr": lr, "epoch": epoch, "questions": len(gs),
               "pairs": sum(map(len, gs)), "train_loss": round(total / len(gs), 4),
               "seconds": round(time.perf_counter() - t, 1)}
        if val_rows:
            mrr, vloss, preds = validate(model, tok, val_rows)
            rec.update({"val_mrr@5": round(mrr, 4), "val_loss": round(vloss, 4)})
            history.append((epoch, mrr, vloss, preds))
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(rec, flush=True)
    return tok, model, history


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-unchecked", action="store_true",
                    help="train before every pair is hand-checked (the result is marked provisional)")
    args = ap.parse_args()
    rows = rerank.load_pairs()
    bad = rule_problems(rows)
    if bad:
        sys.exit("\n".join(["Fix these pairs first:"] + bad))
    unchecked = sum(r["checked"].strip().lower() != "yes" for r in rows)
    if unchecked and not args.allow_unchecked:
        sys.exit(f"{unchecked} pairs are not checked yet. Run: python scripts/check_pairs.py --review")
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    config.REPORTS.mkdir(exist_ok=True); rerank.MODELS.mkdir(exist_ok=True)

    with open(config.REPORTS / "reranker_training_log.jsonl", "w") as log:
        tok, model = rerank.load_model(rerank.BASE_MODEL)
        base_mrr, base_loss, _ = validate(model, tok, va)
        rec = {"run": "untrained base model", "val_mrr@5": round(base_mrr, 4), "val_loss": round(base_loss, 4)}
        log.write(json.dumps(rec) + "\n"); print(rec)

        hist = {}
        for kind in rerank.CONFIGS:
            for lr in LRS:
                _, _, hist[kind, lr] = train(tr, kind, lr, MAX_EPOCHS, log, f"val-{kind}-{lr:g}", va)

        def at(kind, lr, ep):
            return next(h for h in hist[kind, lr] if h[0] == ep)

        def setting_key(s):
            runs = [at(k, *s) for k in rerank.CONFIGS]
            return (-sum(r[1] for r in runs), sum(r[2] for r in runs), s[1])

        lr, epochs = min(((l, e) for l in LRS for e in range(1, MAX_EPOCHS + 1)), key=setting_key)
        chosen = {k: at(k, lr, epochs) for k in rerank.CONFIGS}
        preferred = min(rerank.CONFIGS, key=lambda k: (-chosen[k][1], chosen[k][2]))
        print(f"\nchosen setting: lr={lr:g}, epochs={epochs}; preferred configuration: {preferred}")

        with open(config.REPORTS / "reranker_validation_predictions.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["config", "question_id", "rank", "passage_id", "score", "label"])
            w.writeheader()
            for k, h in chosen.items():
                w.writerows({"config": k, **p} for p in h[3])

        info = {"base_model": rerank.BASE_MODEL, "seed": SEED, "lr": lr, "epochs": epochs, "preferred": preferred,
                "one_change": "source of the irrelevant passages: hard or easy", "pairs_total": len(rows),
                "pairs_sha256": rerank.sha256_file(rerank.PAIRS), "provisional_labels": unchecked,
                "validation": {"questions": len({r["question_id"] for r in va}),
                               "families": len({r["question_family_id"] for r in va}),
                               "untrained": {"mrr@5": round(base_mrr, 4), "loss": round(base_loss, 4)},
                               **{k: {"mrr@5": round(h[1], 4), "loss": round(h[2], 4)} for k, h in chosen.items()}},
                "checkpoints": {}}
        for kind in rerank.CONFIGS:
            tok, model, _ = train(rows, kind, lr, epochs, log, f"final-{kind}")
            folder = rerank.MODELS / f"reranker_{kind}"
            model.save_pretrained(folder); tok.save_pretrained(folder)
            info["checkpoints"][kind] = {"folder": folder.name,
                                         "weights_sha256": rerank.sha256_file(rerank.weights_file(folder))}
    for p in (rerank.FROZEN, config.REPORTS / "reranker_selection.json"):
        json.dump(info, open(p, "w"), indent=2)
    print("both models frozen in models/. Next: python scripts/eval_task3.py")


if __name__ == "__main__":
    main()
