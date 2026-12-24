"""Task 4: fine-tune the meeting role model and compare it with the initial model.

  python scripts/train_meeting.py                 # CPU
  python scripts/train_meeting.py --device mps    # Apple GPU, if you want it faster

Trains on the 80 training meetings, keeps the epoch with the best macro-F1 on the 10 dev
meetings, then scores the initial and fine-tuned models once on the 10 public_eval
meetings. Both use the same architecture, labels, spans and context.
Writes models/meeting_role/ and reports/meeting_*.
"""
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidhai import runtime  # noqa: E402
runtime.configure()

import torch  # noqa: E402

from vaidhai import config, meetings  # noqa: E402
from vaidhai.rerank import sha256_file, weights_file  # noqa: E402

SEED, LR, EPOCHS, BATCH, WARMUP = 13, 3e-5, 4, 16, 0.1


def score(gold: list[str], pred: list[str]) -> dict:
    per = {}
    for name in meetings.label_names():
        tp = sum(g == p == name for g, p in zip(gold, pred))
        fp = sum(p == name != g for g, p in zip(gold, pred))
        fn = sum(g == name != p for g, p in zip(gold, pred))
        per[name] = {"precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
                     "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
                     "f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp else 0.0,
                     "reference_spans": tp + fn, "predicted_spans": tp + fp}
    return {"macro_f1": round(sum(p["f1"] for p in per.values()) / len(per), 4),
            "accuracy": round(sum(g == p for g, p in zip(gold, pred)) / len(gold), 4),
            "spans": len(gold), "per_class": per}


def evaluate(tok, model, data):
    gold, pred, rows = [], [], []
    for m in data:
        for s, (role, p) in zip(m["spans"], meetings.predict(tok, model, m["spans"])):
            gold.append(s["label"]); pred.append(role)
            rows.append({"meeting_id": m["meeting_id"], "span_id": s["span_id"], "turn_id": s["turn_id"],
                         "reference": s["label"], "predicted": role, "probability": p, "text": s["text"]})
    return score(gold, pred), rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    args = ap.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        sys.exit("The Apple GPU is not available here. Run without --device mps.")
    torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", "4")))
    train, dev = meetings.load_split("train"), meetings.load_split("dev")
    names = meetings.label_names()
    tok, model = meetings.new_model(SEED)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    model.to(args.device)

    items = [(meetings.segments(m["spans"], i), names.index(s["label"]))
             for m in train for i, s in enumerate(m["spans"])]
    counts = Counter(y for _, y in items)
    # rarer roles count more: weight 1/sqrt(count), scaled to average 1
    w = torch.tensor([counts[i] ** -0.5 for i in range(len(names))])
    loss_fn = torch.nn.CrossEntropyLoss(weight=(w / w.mean()).to(args.device))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(items) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda n: min((n + 1) / (WARMUP * steps), max(0.0, (steps - n) / ((1 - WARMUP) * steps))))
    print(f"{len(items)} training spans, {steps} steps, device {args.device}", flush=True)

    rng, best, step = random.Random(SEED), None, 0
    config.REPORTS.mkdir(exist_ok=True)
    with open(config.REPORTS / "meeting_training_log.jsonl", "w") as log:
        def write(rec):
            log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
        res, _ = evaluate(tok, model, dev)
        write({"epoch": 0, "model": "initial", "dev_macro_f1": res["macro_f1"]})
        for epoch in range(1, EPOCHS + 1):
            rng.shuffle(items)
            t, total, n = time.perf_counter(), 0.0, 0
            model.train()
            for s in range(0, len(items), BATCH):
                batch = items[s:s + BATCH]
                enc = meetings.encode(tok, [p for p, _ in batch]).to(args.device)
                loss = loss_fn(model(**enc).logits, torch.tensor([y for _, y in batch]).to(args.device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                total += loss.item(); n += 1; step += 1
                if step % 25 == 0:
                    left = (time.perf_counter() - t) / n * (steps - step) / 60
                    print(f"  step {step}/{steps}  loss {total / n:.3f}  about {left:.0f} min left", flush=True)
            res, _ = evaluate(tok, model, dev)
            write({"epoch": epoch, "train_loss": round(total / n, 4), "dev_macro_f1": res["macro_f1"],
                   "seconds": round(time.perf_counter() - t, 1)})
            if best is None or res["macro_f1"] > best[0]:
                best = (res["macro_f1"], epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    # public_eval is read only now, once, after the epoch was chosen on dev
    test, results = meetings.load_split("public_eval"), {}
    model.to("cpu")
    for name, weights in (("initial", initial), ("fine_tuned", best[2])):
        model.load_state_dict(weights)
        results[name], rows = evaluate(tok, model, test)
        with open(config.REPORTS / f"meeting_predictions_{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    model.save_pretrained(meetings.MODEL_DIR); tok.save_pretrained(meetings.MODEL_DIR)
    settings = {"base_model": meetings.BASE_MODEL, "seed": SEED, "lr": LR, "epochs_run": EPOCHS, "best_epoch": best[1],
                "dev_macro_f1": best[0], "batch": BATCH, "max_length": meetings.MAX_LENGTH, "device": args.device,
                "context": f"{meetings.BEFORE} spans before, {meetings.AFTER} after, with speakers",
                "loss": "cross-entropy weighted by 1/sqrt(class count)",
                "weights_sha256": sha256_file(weights_file(meetings.MODEL_DIR))}
    json.dump(settings, open(meetings.MODEL_DIR / "training.json", "w"), indent=2)
    json.dump({"settings": settings, "public_eval": results}, open(config.REPORTS / "meeting_eval.json", "w"), indent=2)
    print(f"\n{'role':22}{'initial F1':>11}{'tuned P':>9}{'tuned R':>9}{'tuned F1':>10}{'spans':>7}")
    for n in names:
        a, b = results["initial"]["per_class"][n], results["fine_tuned"]["per_class"][n]
        print(f"{n:22}{a['f1']:11.2f}{b['precision']:9.2f}{b['recall']:9.2f}{b['f1']:10.2f}{b['reference_spans']:7}")
    print(f"macro-F1: initial {results['initial']['macro_f1']:.3f}, fine-tuned {results['fine_tuned']['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
