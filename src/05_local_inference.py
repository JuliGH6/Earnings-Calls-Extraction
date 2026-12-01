"""Run the trained v2 fine-tuned RoBERTa-Large Listwise models locally (MPS/CUDA/CPU)
with cross-document length-sorted batching and incremental JSONL checkpointing every 50 docs.

Supports:
  --target human500   (500 Human Review holdout)
  --target full22k    (all 22,435 uniquely matched calls + final merged audit & Excel workbook)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from candidate_extractor import build_model_input, extract_candidates

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
OUT_DIR = DATA_DIR
FINAL_DIR = DATA_DIR


class ListwiseRanker(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, attn_implementation="eager")
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(hidden, 1)
        self.null_logit = nn.Parameter(torch.zeros(1))

    @torch.no_grad()
    def score_texts(self, tokenizer, texts, device, batch_size=16, max_len=384):
        if not texts:
            return np.array([], dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out_scores = np.empty(len(texts), dtype=np.float32)
        for i in range(0, len(order), batch_size):
            idxs = order[i : i + batch_size]
            batch_t = [texts[j] for j in idxs]
            enc = tokenizer(batch_t, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            if device.type == "mps":
                with torch.autocast(device_type="mps", dtype=torch.float16):
                    out = self.encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                    s = self.head(out.last_hidden_state[:, 0, :]).squeeze(-1)
            elif device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    out = self.encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                    s = self.head(out.last_hidden_state[:, 0, :]).squeeze(-1)
            else:
                out = self.encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                s = self.head(out.last_hidden_state[:, 0, :]).squeeze(-1)
            vals = s.float().cpu().numpy()
            for j, val in zip(idxs, vals):
                out_scores[j] = float(val)
        return out_scores


def load_specialist(model_dir: Path, metric: str, device):
    sub = model_dir / metric
    ckpt = torch.load(sub / "listwise_ranker_fp16.pt", map_location="cpu", weights_only=False)
    model = ListwiseRanker(ckpt["model_name"])
    state = {k: v.float() for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state)
    model.eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(sub)
    return model, tokenizer


def pick_candidate(cands, scores, null_logit, null_cut=0.5, thresh=0.15):
    if not cands:
        return None, {"rule": "no_cands", "p_null": 1.0, "p_chosen": 0.0, "n_cands": 0}
    logits = np.concatenate([[float(null_logit)], scores])
    logits = logits - logits.max()
    probs = np.exp(logits)
    probs = probs / probs.sum()
    p_null = float(probs[0])
    if p_null >= null_cut:
        return None, {"rule": "null_above_cut", "p_null": round(p_null, 4), "p_chosen": 0.0, "n_cands": len(cands)}
    for i, c in enumerate(cands):
        p_c = float(probs[1 + i])
        if p_c >= thresh and p_c > p_null:
            return c, {
                "rule": "earliest_thresh",
                "p_null": round(p_null, 4),
                "p_chosen": round(p_c, 4),
                "n_cands": len(cands),
                "numeric_evidence": c["numeric_evidence"],
                "clause": c["clause"],
            }
    best_i = int(np.argmax(probs[1:]))
    c = cands[best_i]
    return c, {
        "rule": "argmax_fallback",
        "p_null": round(p_null, 4),
        "p_chosen": round(float(probs[1 + best_i]), 4),
        "n_cands": len(cands),
        "numeric_evidence": c["numeric_evidence"],
        "clause": c["clause"],
    }


def score_metric_resumable(items, model_dir: Path, metric: str, cache_jsonl: Path, device, chunk_docs=50):
    done = {}
    if cache_jsonl.exists():
        with cache_jsonl.open() as f:
            for ln in f:
                if ln.endswith("\n"):
                    rec = json.loads(ln)
                    done[rec["filename"]] = rec
    todo = [it for it in items if it["filename"] not in done]
    print(f"[{metric.upper()}] Total={len(items):,} | Cached={len(done):,} | Todo={len(todo):,}", flush=True)
    if not todo:
        return done

    print(f"Loading {metric.upper()} v2 checkpoint on {device} ...", flush=True)
    model, tok = load_specialist(model_dir, metric, device)
    null_logit = float(model.null_logit.item())
    t0 = time.time()
    processed = 0

    with cache_jsonl.open("a") as out_f:
        for b_start in range(0, len(todo), chunk_docs):
            chunk = todo[b_start : b_start + chunk_docs]
            # Extract all candidates across this 50-doc chunk, then score in one length-sorted batch!
            doc_cands = []
            flat_texts = []
            slices = []
            for it in chunk:
                paras = Path(it["txt_filepath"]).read_text(errors="ignore").splitlines()
                s_p, e_p = it["start_para"], it["end_para"]
                cands = extract_candidates(paras, s_p, e_p, metric)
                texts = [
                    build_model_input(paras, s_p, e_p, it["company"], it["yq"], metric, c, ci, len(cands))
                    for ci, c in enumerate(cands, 1)
                ]
                start_i = len(flat_texts)
                flat_texts.extend(texts)
                slices.append((start_i, len(flat_texts)))
                doc_cands.append((it, cands))

            flat_scores = model.score_texts(tok, flat_texts, device, batch_size=16, max_len=384)

            for (it, cands), (s_i, e_i) in zip(doc_cands, slices):
                sc = flat_scores[s_i:e_i]
                chosen, audit_info = pick_candidate(cands, sc, null_logit)
                hit = {}
                if chosen:
                    hit = {
                        "paragraph_location": int(chosen["paragraph_location"]),
                        "numeric_transcript_word_location": int(chosen["numeric_transcript_word_location"]),
                        "word_pct": float(chosen["word_pct"]),
                        "numeric_evidence": chosen["numeric_evidence"],
                    }
                rec = {
                    "filename": it["filename"],
                    "company": it["company"],
                    "period": it["yq"],
                    "hit": hit,
                    "audit": audit_info,
                }
                out_f.write(json.dumps(rec) + "\n")
                done[it["filename"]] = rec

            out_f.flush()
            processed += len(chunk)
            if device.type == "mps":
                torch.mps.empty_cache()
            if processed % 250 == 0 or processed == len(todo):
                rate = processed / max(0.1, time.time() - t0)
                eta_m = (len(todo) - processed) / max(0.01, rate) / 60
                print(f"  {metric.upper()} {len(done):,}/{len(items):,} ({rate:.2f} docs/s, ETA {eta_m:.1f}m)", flush=True)

    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return done


def merge_and_export(items, eps_done, rev_done, merged_jsonl: Path):
    with merged_jsonl.open("w") as f:
        for it in items:
            fn = it["filename"]
            er = eps_done.get(fn, {})
            rr = rev_done.get(fn, {})
            rec = {
                "audit": {
                    "filename": fn,
                    "company": it["company"],
                    "period": it["yq"],
                    "eps": er.get("audit", {}),
                    "revenue": rr.get("audit", {}),
                },
                "hits": {
                    "eps": er.get("hit", {}),
                    "revenue": rr.get("hit", {}),
                },
            }
            f.write(json.dumps(rec) + "\n")
    eps_n = sum(1 for it in items if eps_done.get(it["filename"], {}).get("hit"))
    rev_n = sum(1 for it in items if rev_done.get(it["filename"], {}).get("hit"))
    print(f"Merged {len(items):,} records -> {merged_jsonl} | EPS located={eps_n:,} ({eps_n/len(items)*100:.1f}%) | Rev located={rev_n:,} ({rev_n/len(items)*100:.1f}%)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=Path, default=OUT_DIR / "finetuned_listwise_model_v2")
    ap.add_argument("--target", choices=["human500", "full22k"], default="full22k")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}", flush=True)

    if args.target == "human500":
        hr = pd.read_csv(OUT_DIR / "human_review_500_manifest.csv")
        items = [
            {
                "filename": r["filename"],
                "company": str(r["company"]),
                "yq": f"{r['year']} {r['quarter']}",
                "txt_filepath": str(r["txt_filepath"]),
                "start_para": int(r["pres_start_para"]),
                "end_para": int(r["pres_end_para"]),
            }
            for _, r in hr.iterrows()
        ]
        eps_d = score_metric_resumable(items, args.model_dir, "eps", OUT_DIR / "human_review_500_eps_v2_cache.jsonl", device)
        rev_d = score_metric_resumable(items, args.model_dir, "revenue", OUT_DIR / "human_review_500_revenue_v2_cache.jsonl", device)
        merge_and_export(items, eps_d, rev_d, OUT_DIR / "human_review_500_model_v2_audit.jsonl")
    else:
        wb_path = DATA_DIR / "Transcript_Locations_Matched_and_Model_v2.xlsx"
        wb = pd.read_excel(wb_path, sheet_name="transcripts")
        m = wb[(wb["Row Source"] == "Transcript") & (wb["Match Status"] == "Matched by ticker and reporting quarter")].copy()
        items = []
        for _, r in m.iterrows():
            ps = pd.to_numeric(r["Presentation Start (paragraph count)"], errors="coerce")
            pe = pd.to_numeric(r["Presentation End (paragraph count)"], errors="coerce")
            tp = str(r["TXT Filepath"])
            if pd.isna(ps) or pd.isna(pe) or not Path(tp).exists():
                continue
            items.append({
                "filename": str(r["Original Filename"]),
                "company": str(r["Company"]),
                "yq": f"{r['Year']} {r['Quarter']}",
                "txt_filepath": tp,
                "start_para": int(ps),
                "end_para": int(pe),
            })
        print(f"Prepared {len(items):,} eligible matched transcripts for v2 inference.", flush=True)
        eps_d = score_metric_resumable(items, args.model_dir, "eps", OUT_DIR / "full_22435_eps_v2_cache.jsonl", device)
        rev_d = score_metric_resumable(items, args.model_dir, "revenue", OUT_DIR / "full_22435_revenue_v2_cache.jsonl", device)
        merge_and_export(items, eps_d, rev_d, OUT_DIR / "full_22435_model_v2_audit.jsonl")

        # Also save a lightweight CSV with all matched calls + v2 EPS & Revenue locations for instant downstream analysis
        rows_out = []
        for _, r in m.iterrows():
            fn = str(r["Original Filename"])
            eh = eps_d.get(fn, {}).get("hit", {})
            rh = rev_d.get(fn, {}).get("hit", {})
            rows_out.append({
                "Original Filename": fn,
                "Company": r["Company"],
                "Company Ticker": r["Company Ticker"],
                "Sector": r["Sector"],
                "Year": r["Year"],
                "Quarter": r["Quarter"],
                "Actual EPS": r["Actual EPS"],
                "Expected EPS": r["Expected EPS"],
                "EPS Surprise": r["EPS Surprise"],
                "Actual Revenue": r["Actual Revenue"],
                "Expected Revenue": r["Expected Revenue"],
                "Revenue Surprise": r["Revenue Surprise"],
                "v2_eps_para": eh.get("paragraph_location"),
                "v2_eps_word": eh.get("numeric_transcript_word_location"),
                "v2_eps_word_pct": eh.get("word_pct"),
                "v2_eps_evidence": eh.get("numeric_evidence"),
                "v2_rev_para": rh.get("paragraph_location"),
                "v2_rev_word": rh.get("numeric_transcript_word_location"),
                "v2_rev_word_pct": rh.get("word_pct"),
                "v2_rev_evidence": rh.get("numeric_evidence"),
            })
        out_csv = OUT_DIR / "full_22435_model_v2_locations.csv"
        pd.DataFrame(rows_out).to_csv(out_csv, index=False)
        print(f"Saved downstream analysis CSV -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
