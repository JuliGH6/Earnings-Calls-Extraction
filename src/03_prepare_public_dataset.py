"""Stream public Hugging Face transcripts, exclude all 22,435 matched & 500 human-review keys,
stratify 600 Train + 200 Validation calls across (sector, year, quarter), extract candidates
with upgraded word-location finder, and write clean labeling batches for parallel child agents.
"""
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from datasets import load_dataset

from candidate_extractor import (
    build_model_input,
    clean_para,
    extract_candidates,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
OUT_DIR = DATA_DIR / "public_prep"
PUBLIC_DIR = DATA_DIR

PRESENTATION_RE = re.compile(r"^(?:Presentation|Prepared\s+Remarks)(?:\s*\{BIO\b[^}]*\})*\s*[:.]?$", re.I)
QA_RE = re.compile(r"^(?:Questions?\s*(?:and|&)\s*Answers?|Q\s*&\s*A)(?:\s+Session)?(?:\s*\{BIO\b[^}]*\})*\s*[:.]?$", re.I)
INLINE_QA_RE = re.compile(r"\(\s*Questions?\s*(?:and|&)\s*Answers?\s*\)", re.I)
Q_TURN_RE = re.compile(r"^Q\s*[-–—]\s*[A-Z]")
QA_BOUNDARY_TURN_RE = re.compile(
    r"\b(?:first\s+question|open\s+(?:the\s+)?(?:call|line|lines)\s+(?:up\s+)?(?:for|to)\s+questions|take\s+your\s+questions|question[- ]and[- ]answer|Q&A\s+session)\b",
    re.I,
)

SECTOR_NORM = {
    "Communication Services": "Communications",
    "Information Technology": "IT",
    "Real Estate": "RealEstate",
    "Technology": "IT",
    "Financial Services": "Financials",
    "Consumer Cyclical": "Consumer Discretionary",
    "Consumer Defensive": "Consumer Staples",
    "Basic Materials": "Materials",
}


def norm_sector(sec):
    if not sec or str(sec).strip() in ("", "None", "nan", "Multiple / conflicting"):
        return None
    s = str(sec).strip()
    return SECTOR_NORM.get(s, s)


def get_bounds(paragraphs):
    start = None
    for i, p in enumerate(paragraphs, 1):
        if PRESENTATION_RE.fullmatch(p.strip()):
            start = i + 1
            break
    if start is None:
        return None, None
    end = len(paragraphs)
    for i in range(start, len(paragraphs) + 1):
        if QA_RE.fullmatch(paragraphs[i - 1].strip()):
            end = i - 1
            break
    if end <= start + 3:
        return None, None
    return start, end


def public_record_to_paragraphs(rec):
    company = str(rec.get("company_name") or rec.get("company") or rec.get("symbol") or rec.get("ticker") or "Unknown").strip()
    ticker = re.sub(r"\s+", "", str(rec.get("symbol") or rec.get("ticker") or "")).upper()
    yr_raw = str(rec.get("year") or rec.get("earnings_year") or str(rec.get("earnings_date") or rec.get("call_date") or rec.get("date") or "")[:4])
    m_yr = re.search(r"(2019|2020|2021|2022|2023|2024)", yr_raw)
    year = m_yr.group(1) if m_yr else ""
    m_q = re.search(r"([1-4])", str(rec.get("quarter") or rec.get("datacqtr") or ""))
    quarter = f"Q{m_q.group(1)}" if m_q else ""
    if not ticker or not year or not quarter:
        return None

    sc = rec.get("structured_content")
    paragraphs = [f"{quarter} {year} Earnings Call", "Presentation"]
    if isinstance(sc, list) and len(sc) >= 4:
        in_qa = False
        for turn in sc:
            if not isinstance(turn, dict):
                continue
            spk = str(turn.get("speaker") or turn.get("name") or "Speaker").strip()
            role = str(turn.get("role") or turn.get("section") or "").strip().lower()
            txt = str(turn.get("text") or turn.get("content") or "").strip()
            if not txt:
                continue
            is_q = ("question" in role or "q&a" in role or "analyst" in role)
            if not in_qa and (is_q or (spk.lower() == "operator" and len(paragraphs) > 8 and QA_BOUNDARY_TURN_RE.search(txt))):
                paragraphs.append("Questions and Answers")
                in_qa = True
                break
            paragraphs.append(spk)
            for chunk in re.split(r"\n\s*\n+|\n", txt):
                c = re.sub(r"\s+", " ", chunk).strip()
                if c:
                    paragraphs.append(c)
    else:
        raw_txt = str(rec.get("content") or rec.get("transcript") or rec.get("text") or "")
        if not raw_txt or len(raw_txt) < 1500:
            return None
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in raw_txt.splitlines() if ln.strip()]
        paragraphs = [f"{quarter} {year} Earnings Call"]
        if not any(PRESENTATION_RE.fullmatch(ln) for ln in lines[:25]):
            paragraphs.append("Presentation")
        for ln in lines:
            if QA_RE.fullmatch(ln) or INLINE_QA_RE.search(ln) or Q_TURN_RE.search(ln) or (len(paragraphs) > 12 and QA_BOUNDARY_TURN_RE.search(ln)):
                paragraphs.append("Questions and Answers")
                break
            paragraphs.append(ln)

    s_idx, e_idx = get_bounds(paragraphs)
    if s_idx is None:
        return None
    prep_words = sum(len(clean_para(paragraphs[i - 1]).split()) for i in range(s_idx, e_idx + 1))
    if prep_words < 400 or prep_words > 12000:
        return None
    return {
        "company": company,
        "ticker": ticker,
        "year": year,
        "quarter": quarter,
        "paragraphs": paragraphs,
        "start_para": s_idx,
        "end_para": e_idx,
        "prep_words": prep_words,
    }


def main():
    rng = random.Random(42)
    keys_info = json.loads((PUBLIC_DIR / "bloomberg_and_unmatched_keys_2019_2024.json").read_text())
    matched_1to1 = set(keys_info["matched_1to1_keys"])
    unmatched_local = set(keys_info["unmatched_local_keys"])
    ticker_to_sector = {k.upper(): norm_sector(v) for k, v in keys_info["ticker_to_sector"].items()}

    hr_df = pd.read_csv(OUT_DIR / "human_review_500_manifest.csv")
    hr_keys_pipe = set(hr_df["key_pipe"].astype(str))
    excluded = matched_1to1 | hr_keys_pipe
    print(f"Excluding {len(matched_1to1):,} matched + {len(hr_keys_pipe):,} human-review = {len(excluded):,} keys")

    # Collect up to 8 per (sector, year, quarter) bucket, prioritizing local unmatched overlap
    priority_buckets = defaultdict(list)
    other_buckets = defaultdict(list)
    seen = set()
    n_scanned = 0

    for ds_id in ("kurry/sp500_earnings_transcripts", "glopardo/sp500-earnings-transcripts", "Rogersurf/earnings-call-transcripts"):
        try:
            ds = load_dataset(ds_id, split="train", streaming=True)
        except Exception as e:
            print(f"Skipping {ds_id}: {e}", flush=True)
            continue
        print(f"Streaming {ds_id} ...", flush=True)
        ds_scanned = 0
        for rec in ds:
            n_scanned += 1
            ds_scanned += 1
            parsed = public_record_to_paragraphs(rec)
            if parsed is None:
                continue
            tk, yr, qtr = parsed["ticker"], parsed["year"], parsed["quarter"]
            key_pipe = f"{tk}|{yr}{qtr}"
            if key_pipe in excluded or key_pipe in seen:
                continue
            sec = norm_sector(rec.get("sector")) or ticker_to_sector.get(tk)
            if not sec:
                continue
            bk = (sec, yr, qtr)
            in_unmatched = key_pipe in unmatched_local
            if not in_unmatched and len(other_buckets[bk]) >= 6:
                continue
            if in_unmatched and len(priority_buckets[bk]) >= 8:
                continue

            seen.add(key_pipe)
            parsed["key_pipe"] = key_pipe
            parsed["key"] = f"{tk}_{yr}_{qtr}"
            parsed["sector"] = sec
            parsed["source_dataset"] = ds_id
            parsed["in_local_unmatched"] = in_unmatched
            if in_unmatched:
                priority_buckets[bk].append(parsed)
            else:
                other_buckets[bk].append(parsed)

            if ds_scanned % 1000 == 0:
                tot_p = sum(len(v) for v in priority_buckets.values())
                tot_o = sum(len(v) for v in other_buckets.values())
                n_bks = len(set(priority_buckets.keys()) | set(other_buckets.keys()))
                print(f"  [{ds_id}] scanned {ds_scanned:,} | priority(5k)={tot_p:,} | other={tot_o:,} | buckets={n_bks}", flush=True)
            if ds_scanned >= 25000 or (len(set(priority_buckets.keys()) | set(other_buckets.keys())) >= 220 and (sum(len(v) for v in priority_buckets.values()) + sum(len(v) for v in other_buckets.values())) >= 1800):
                print(f"  Early stop on {ds_id} at {ds_scanned:,} records (plenty of stratified coverage).", flush=True)
                break

    tot_p = sum(len(v) for v in priority_buckets.values())
    tot_o = sum(len(v) for v in other_buckets.values())
    print(f"Finished scan ({n_scanned:,} records) | priority(5k overlap)={tot_p:,} | other_public={tot_o:,}")

    # Round-robin stratified sample of 800 docs (600 train + 200 val), prioritizing 5k overlap in every bucket
    all_bks = sorted(set(priority_buckets.keys()) | set(other_buckets.keys()))
    for bk in all_bks:
        rng.shuffle(priority_buckets[bk])
        rng.shuffle(other_buckets[bk])

    selected = []
    TARGET_TOTAL = 800
    while len(selected) < TARGET_TOTAL:
        progressed = False
        for bk in all_bks:
            if len(selected) >= TARGET_TOTAL:
                break
            if priority_buckets[bk]:
                selected.append(priority_buckets[bk].pop())
                progressed = True
            elif other_buckets[bk]:
                selected.append(other_buckets[bk].pop())
                progressed = True
        if not progressed:
            break

    # Assign 75% train (600) / 25% val (200) stratified by (sector, year)
    by_sy = defaultdict(list)
    for d in selected:
        by_sy[(d["sector"], d["year"])].append(d)
    train_docs, val_docs = [], []
    for sy, items in sorted(by_sy.items()):
        rng.shuffle(items)
        n_val = max(1, round(len(items) * 0.25)) if len(items) >= 4 else (1 if len(val_docs) < 200 and len(items) > 1 else 0)
        val_docs.extend(items[:n_val])
        train_docs.extend(items[n_val:])
    # Rebalance exact 600/200 if slightly off
    while len(val_docs) > 200:
        train_docs.append(val_docs.pop())
    while len(val_docs) < 200 and train_docs:
        val_docs.append(train_docs.pop())

    for d in train_docs:
        d["split"] = "train"
    for d in val_docs:
        d["split"] = "val"

    all_docs = train_docs + val_docs
    rng.shuffle(all_docs)

    manifest_rows = []
    cand_jsonl = OUT_DIR / "public_800_candidates.jsonl"
    batch_dir = OUT_DIR / "labeling_batches"
    batch_dir.mkdir(exist_ok=True)

    prepared_records = []
    for i, d in enumerate(all_docs, 1):
        doc_id = f"PUB_{i:03d}"
        d["doc_id"] = doc_id
        yq = f"{d['year']} {d['quarter']}"
        eps_cands = extract_candidates(d["paragraphs"], d["start_para"], d["end_para"], "eps")
        rev_cands = extract_candidates(d["paragraphs"], d["start_para"], d["end_para"], "revenue")

        for ci, c in enumerate(eps_cands, 1):
            c["cand_id"] = f"E{ci}"
            c["model_input"] = build_model_input(d["paragraphs"], d["start_para"], d["end_para"], d["company"], yq, "eps", c, ci, len(eps_cands))
        for ci, c in enumerate(rev_cands, 1):
            c["cand_id"] = f"R{ci}"
            c["model_input"] = build_model_input(d["paragraphs"], d["start_para"], d["end_para"], d["company"], yq, "revenue", c, ci, len(rev_cands))

        rec_out = {
            "doc_id": doc_id,
            "split": d["split"],
            "key": d["key"],
            "key_pipe": d["key_pipe"],
            "ticker": d["ticker"],
            "company": d["company"],
            "year": d["year"],
            "quarter": d["quarter"],
            "sector": d["sector"],
            "source_dataset": d["source_dataset"],
            "in_local_unmatched": d["in_local_unmatched"],
            "start_para": d["start_para"],
            "end_para": d["end_para"],
            "paragraphs": d["paragraphs"][d["start_para"] - 1 : d["end_para"]],
            "eps_cands": eps_cands,
            "rev_cands": rev_cands,
        }
        prepared_records.append(rec_out)
        manifest_rows.append({
            "doc_id": doc_id, "split": d["split"], "key": d["key"], "ticker": d["ticker"],
            "company": d["company"], "year": d["year"], "quarter": d["quarter"], "sector": d["sector"],
            "source_dataset": d["source_dataset"], "in_local_unmatched": d["in_local_unmatched"],
            "prep_words": d["prep_words"], "n_eps_cands": len(eps_cands), "n_rev_cands": len(rev_cands),
        })

    with cand_jsonl.open("w") as f:
        for r in prepared_records:
            f.write(json.dumps(r) + "\n")

    mdf = pd.DataFrame(manifest_rows)
    mdf.to_csv(OUT_DIR / "public_800_manifest.csv", index=False)
    print(f"\nSaved {len(mdf)} docs -> public_800_manifest.csv & public_800_candidates.jsonl")
    print("Split counts:", mdf["split"].value_counts().to_dict())
    print("In 5k local unmatched:", mdf["in_local_unmatched"].value_counts().to_dict())
    print("Years:", mdf["year"].value_counts().sort_index().to_dict())
    print("Quarters:", mdf["quarter"].value_counts().sort_index().to_dict())
    print("Sectors:", mdf["sector"].value_counts().to_dict())

    # Write 16 compact labeling batch files (50 docs each) with full prepared remarks + numbered candidate lists
    BATCH_SIZE = 50
    for b_idx in range(0, len(prepared_records), BATCH_SIZE):
        batch_num = b_idx // BATCH_SIZE + 1
        chunk = prepared_records[b_idx : b_idx + BATCH_SIZE]
        lines = []
        for r in chunk:
            lines.append(f"=== {r['doc_id']} | {r['company']} ({r['ticker']}) | {r['year']} {r['quarter']} | {r['sector']} ===")
            lines.append("PREPARED REMARKS:")
            for offset, ptxt in enumerate(r["paragraphs"]):
                pno = r["start_para"] + offset
                t = clean_para(ptxt)
                if t:
                    lines.append(f"[P{pno}] {t}")
            lines.append("EPS CANDIDATES:")
            if not r["eps_cands"]:
                lines.append("  (none)")
            for c in r["eps_cands"]:
                lines.append(f"  {c['cand_id']} [P{c['paragraph_location']} | ev={c['numeric_evidence']!r}]: {c['clause']}")
            lines.append("REVENUE CANDIDATES:")
            if not r["rev_cands"]:
                lines.append("  (none)")
            for c in r["rev_cands"]:
                lines.append(f"  {c['cand_id']} [P{c['paragraph_location']} | ev={c['numeric_evidence']!r}]: {c['clause']}")
            lines.append("")
        (batch_dir / f"batch_{batch_num:02d}.txt").write_text("\n".join(lines))
    print(f"Wrote {(len(prepared_records) + BATCH_SIZE - 1) // BATCH_SIZE} batch files to {batch_dir}")


if __name__ == "__main__":
    main()
