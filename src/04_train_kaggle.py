"""Kaggle GPU training script for dedicated EPS & Revenue RoBERTa-Large Listwise Rankers (v2)."""
import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

os.environ["TOKENIZERS_PARALLELISM"] = "false"

CSV_PATH = next(Path("/kaggle/input").rglob("colab_training_candidates.csv"))
OUT_DIR = Path("/kaggle/working/finetuned_listwise_model_v2")
MODEL_DIR = str(next(Path("/kaggle/input").rglob("pytorch_model.bin")).parent)
MODEL_NAME = "FacebookAI/roberta-large"
MAX_LEN = 512
EPOCHS = 5
LR = 1.5e-5
GRAD_ACCUM = 4
SEED = 42


class ListwiseRanker(nn.Module):
    def __init__(self, model_name: str, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.encoder.gradient_checkpointing_enable()
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)
        self.null_logit = nn.Parameter(torch.zeros(1))

    def score_candidates(self, input_ids, attention_mask, chunk_size=16):
        scores = []
        for i in range(0, input_ids.size(0), chunk_size):
            out = self.encoder(
                input_ids=input_ids[i : i + chunk_size],
                attention_mask=attention_mask[i : i + chunk_size],
            )
            cls = self.dropout(out.last_hidden_state[:, 0, :])
            scores.append(self.head(cls).squeeze(-1))
        return torch.cat(scores, dim=0)


def group_docs(df: pd.DataFrame, metric: str):
    sub = df[(df["metric"] == metric) & (df["cand_id"] != "NO_CANDS")].copy()
    docs = []
    for (split, doc_id), g in sub.groupby(["split", "doc_id"], sort=False):
        g = g.sort_values("cand_rank")
        texts = g["model_input"].astype(str).tolist()
        pos_idxs = [i for i, v in enumerate(g["is_positive"].tolist()) if int(v) == 1]
        target = (1 + pos_idxs[0]) if pos_idxs else 0
        docs.append({
            "doc_id": doc_id,
            "split": split,
            "texts": texts,
            "paras": g["paragraph_location"].tolist(),
            "target": target,
        })
    return [d for d in docs if d["split"] == "train"], [d for d in docs if d["split"] == "val"]


@torch.no_grad()
def evaluate(model, tokenizer, val_docs, device, null_cut=0.5, thresh=0.15):
    model.eval()
    val_losses = []
    correct_para = correct_pres = tp = fp = fn = 0
    for d in val_docs:
        texts = d["texts"][:40]
        target = d["target"] if d["target"] <= len(texts) else 0
        enc = tokenizer(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            scores = model.score_candidates(enc["input_ids"], enc["attention_mask"])
            logits = torch.cat([model.null_logit.to(device), scores], dim=0)
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([target], device=device))
        val_losses.append(float(loss.item()))
        probs = F.softmax(logits.float(), dim=0).cpu().numpy()

        p_null = float(probs[0])
        pred = 0
        if p_null < null_cut:
            chosen = None
            for i in range(len(texts)):
                if probs[1 + i] >= thresh and probs[1 + i] > p_null:
                    chosen = 1 + i
                    break
            pred = chosen if chosen is not None else int(np.argmax(probs[1:])) + 1

        true = d["target"]
        if (pred == 0) == (true == 0):
            correct_pres += 1
        if true > 0 and pred > 0:
            tp += 1
        elif true == 0 and pred > 0:
            fp += 1
        elif true > 0 and pred == 0:
            fn += 1

        if pred == 0 and true == 0:
            correct_para += 1
        elif pred > 0 and true > 0 and pred <= len(d["paras"]) and true <= len(d["paras"]) and d["paras"][pred - 1] == d["paras"][true - 1]:
            correct_para += 1

    n = max(1, len(val_docs))
    return {
        "n": len(val_docs),
        "val_loss": float(np.mean(val_losses)),
        "para_acc": correct_para / n,
        "pres_acc": correct_pres / n,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
    }


def train_metric(metric: str, df: pd.DataFrame):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_docs, val_docs = group_docs(df, metric)
    print(f"\n=== Training {metric.upper()} | train={len(train_docs)}, val={len(val_docs)} | device={device} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = ListwiseRanker(MODEL_DIR).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = max(1, (len(train_docs) // GRAD_ACCUM + 1) * EPOCHS)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    save_dir = OUT_DIR / metric
    save_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    history = []

    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        random.shuffle(train_docs)
        losses = []
        optimizer.zero_grad()

        for step, d in enumerate(train_docs, 1):
            # Cap at 28 candidates per doc during training to stay well within 16GB VRAM
            texts = d["texts"][:28]
            target = d["target"] if d["target"] <= len(texts) else 0
            enc = tokenizer(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                scores = model.score_candidates(enc["input_ids"], enc["attention_mask"], chunk_size=14)
                logits = torch.cat([model.null_logit.to(device), scores], dim=0).unsqueeze(0)
                loss = F.cross_entropy(logits, torch.tensor([target], device=device)) / GRAD_ACCUM
            scaler.scale(loss).backward()
            losses.append(float(loss.item() * GRAD_ACCUM))

            if step % GRAD_ACCUM == 0 or step == len(train_docs):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        metrics = evaluate(model, tokenizer, val_docs, device)
        dt = time.time() - t0
        row = {"epoch": ep, "train_loss": float(np.mean(losses)), "secs": round(dt, 1), **metrics}
        history.append(row)
        print(
            f"Epoch {ep}/{EPOCHS} ({dt:.0f}s) | train_loss={row['train_loss']:.4f} | "
            f"val_loss={metrics['val_loss']:.4f} | para_acc={metrics['para_acc']*100:.1f}% | "
            f"prec={metrics['precision']*100:.1f}% | rec={metrics['recall']*100:.1f}%",
            flush=True,
        )
        # Select best by para_acc (tie-break by lower val_loss)
        score = metrics["para_acc"] - 0.001 * metrics["val_loss"]
        if score > best_score:
            best_score = score
            torch.save({
                "model_name": MODEL_NAME,
                "metric": metric,
                "state_dict": {k: v.half().cpu() for k, v in model.state_dict().items()},
                "val_metrics": row,
            }, save_dir / "listwise_ranker_fp16.pt")
            tokenizer.save_pretrained(save_dir)
            print(f"  -> Saved best {metric} checkpoint (para_acc={metrics['para_acc']*100:.1f}%)", flush=True)

    (save_dir / "training_history.json").write_text(json.dumps(history, indent=2))


def main():
    assert torch.cuda.is_available(), "CUDA GPU not attached on Kaggle!"
    print(f"GPU verified: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)", flush=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df):,} rows from {CSV_PATH}", flush=True)
    for metric in ("eps", "revenue"):
        train_metric(metric, df)
    # Zip checkpoints for fast download
    shutil.make_archive("/kaggle/working/finetuned_listwise_model_v2", "zip", OUT_DIR)
    print("DONE! Packaged /kaggle/working/finetuned_listwise_model_v2.zip", flush=True)


if __name__ == "__main__":
    main()
