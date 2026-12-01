"""Step 6: Stratified 500-call human validation bundle builder and accuracy scorer.

Part A builds the stratified 500-document holdout ZIP + Excel template from unmatched local
Bloomberg transcripts (zero overlap with the 22,435 matched calls). Part B scores returned
human Excel annotations against the local RoBERTa-Large predictions.
"""

"""Build stratified 500-document Human Review holdout and self-contained ZIP bundle."""
import json
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
OUT_DIR = DATA_DIR / "human_validation"
PUBLIC_DIR = DATA_DIR

BIO_TAG_RE = re.compile(r"\s*\{BIO\s+\d+\s+<GO>\}")
PRESENTATION_RE = re.compile(r"^(?:Presentation|Prepared\s+Remarks)(?:\s*\{BIO\b[^}]*\})*\s*[:.]?$", re.I)
QA_RE = re.compile(r"^(?:Questions?\s*(?:and|&)\s*Answers?|Q\s*&\s*A)(?:\s+Session)?(?:\s*\{BIO\b[^}]*\})*\s*[:.]?$", re.I)


def get_presentation_bounds(paragraphs):
    """Return 1-based (start, end) inclusive paragraph bounds of prepared remarks, or (None, None)."""
    start = None
    for i, p in enumerate(paragraphs, 1):
        if PRESENTATION_RE.match(p.strip()):
            start = i + 1
            break
    if start is None:
        return None, None
    end = len(paragraphs)
    for i in range(start, len(paragraphs) + 1):
        if QA_RE.match(paragraphs[i - 1].strip()):
            end = i - 1
            break
    if end < start or (end - start) < 3:
        return None, None
    return start, end


def clean_para(text):
    return BIO_TAG_RE.sub("", text).strip()


def main():
    rng = random.Random(42)
    keys_info = json.loads((PUBLIC_DIR / "bloomberg_and_unmatched_keys_2019_2024.json").read_text())
    matched_1to1 = set(keys_info["matched_1to1_keys"])

    df = pd.read_csv(PUBLIC_DIR / "unmatched_local_transcripts_2019_2024.csv")
    df["year_str"] = df["year"].astype(str).str.strip()
    df["qtr_str"] = df["quarter"].astype(str).str.strip().str.upper()

    # Filter to valid 2019-2023 unmatched calls with existing txt and valid boundaries
    valid_rows = []
    seen_keys = set()
    for _, r in df.iterrows():
        yr = r["year_str"]
        qtr = r["qtr_str"]
        sec = str(r["sector"]).strip()
        tk = str(r["ticker"]).strip().upper()
        if yr not in {"2019", "2020", "2021", "2022", "2023"} or qtr not in {"Q1", "Q2", "Q3", "Q4"}:
            continue
        if not tk or tk == "NAN" or not sec or sec == "nan":
            continue
        key_pipe = f"{tk}|{yr}{qtr}"
        key_under = f"{tk}_{yr}_{qtr}"
        if key_pipe in matched_1to1 or key_under in seen_keys:
            continue
        txt_p = Path(str(r["txt_filepath"]))
        if not txt_p.exists():
            continue
        paras = txt_p.read_text(errors="ignore").splitlines()
        s_idx, e_idx = get_presentation_bounds(paras)
        if s_idx is None:
            continue
        # Ensure prepared remarks have at least 400 words
        prep_words = sum(len(clean_para(paras[i - 1]).split()) for i in range(s_idx, e_idx + 1))
        if prep_words < 400:
            continue
        seen_keys.add(key_under)
        valid_rows.append({
            "key": key_under,
            "key_pipe": key_pipe,
            "ticker": tk,
            "year": yr,
            "quarter": qtr,
            "sector": sec,
            "company": str(r["company"]),
            "filename": str(r["filename"]),
            "txt_filepath": str(txt_p),
            "pres_start_para": s_idx,
            "pres_end_para": e_idx,
            "prep_words": prep_words,
        })

    print(f"Eligible unmatched 2019-2023 transcripts with valid boundaries: {len(valid_rows)}")

    # Stratified round-robin sampling across (sector, year, quarter) -> 500 docs
    buckets = defaultdict(list)
    for row in valid_rows:
        buckets[(row["sector"], row["year"], row["quarter"])].append(row)
    for b in buckets.values():
        rng.shuffle(b)

    # Order buckets evenly by shuffling sector/year/quarter combinations
    bucket_keys = sorted(buckets.keys())
    selected = []
    while len(selected) < 500:
        progressed = False
        for bk in bucket_keys:
            if buckets[bk] and len(selected) < 500:
                selected.append(buckets[bk].pop())
                progressed = True
        if not progressed:
            break

    # Shuffle final order so reviewers don't see all of one sector in a row
    rng.shuffle(selected)
    for i, row in enumerate(selected, 1):
        row["doc_id"] = f"HR_{i:03d}"
        row["txt_file"] = f"transcripts/HR_{i:03d}.txt"

    manifest_df = pd.DataFrame(selected)
    manifest_path = OUT_DIR / "human_review_500_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    print(f"Saved {len(manifest_df)} rows to {manifest_path}")
    print("Year balance:", manifest_df["year"].value_counts().sort_index().to_dict())
    print("Quarter balance:", manifest_df["quarter"].value_counts().sort_index().to_dict())
    print("Sector balance:", manifest_df["sector"].value_counts().to_dict())

    # Build Excel template
    wb = Workbook()

    # Tab 1: Instructions
    ws_inst = wb.active
    ws_inst.title = "Instructions"
    instructions_rows = [
        ("Earnings Call Announcement Labeling — Human Reviewer Guide", ""),
        ("", ""),
        ("Goal", "For each earnings call in Review_Sheet, open the matching .txt file in transcripts/ and find the EARLIEST qualifying announcement of (1) company-wide current-quarter EPS and (2) company-wide current-quarter Revenue."),
        ("How to fill in", "Copy and paste the EXACT sentence or phrase from the .txt file containing the announcement into EPS_phrase and/or Revenue_phrase. If no qualifying announcement appears anywhere in the prepared remarks, type NONE (or leave blank)."),
        ("What to send back", "You ONLY need to send back this Excel file (Human_Review_Template.xlsx). Do not rename columns or doc_id values."),
        ("", ""),
        ("RULES — WHAT COUNTS (QUALIFYING)", ""),
        ("1. Current Quarter Only", "Must refer to the target quarter shown in the file header (e.g., 2021 Q4). If a paragraph mentions BOTH full-year and Q4, it COUNTS for the Q4 part."),
        ("2. Levels, Growth %, Flat, Beats & Impacts", "Explicit dollar amounts ($1.2B, $0.49), % or bps changes (revenue grew 8%, EPS up 14%), 'flat' / 'unchanged' sales, guidance/consensus beats ('$40M above guidance'), and per-share/revenue impact deltas ('charges reduced EPS by $0.11') ALL COUNT."),
        ("3. Spelled-Out Numbers", "'zero cents per diluted share', 'breakeven', 'a dollar per share' ALL COUNT."),
        ("4. Accounting Basis", "Both GAAP and non-GAAP / adjusted EPS, and both reported and organic / constant-currency consolidated revenue COUNT. Always pick the EARLIEST qualifying mention."),
        ("", ""),
        ("RULES — WHAT IS EXCLUDED (DO NOT PICK)", ""),
        ("5. Full-Year / YTD Only", "Exclude full-year-only, YTD, 9-month, or half-year results (very common on Q4 calls!)."),
        ("6. Segment / Division / Subsidiary Only", "Exclude single-division, regional, brand-portfolio, or subsidiary-only sales (must be company-wide / consolidated)."),
        ("7. Non-EPS / Non-Revenue Metrics", "Exclude net income without per-share, FFO/AFFO/EAD per share, book value per share, cash flow/EBITDA/dividend per share, bookings, billings, backlog, ARR, same-store/comp sales, GMV, and NII alone."),
        ("8. Guidance & Prior-Period Only", "Exclude forward-looking forecasts/guidance and prior-quarter/prior-year-only mentions."),
    ]
    header_font = Font(bold=True, size=13, color="FFFFFF")
    header_fill = PatternFill("solid", fgColor="1E3A8A")
    sec_font = Font(bold=True, size=11, color="1E3A8A")
    bold_font = Font(bold=True, size=10.5)

    for r_idx, (k, v) in enumerate(instructions_rows, 1):
        c1 = ws_inst.cell(row=r_idx, column=1, value=k)
        c2 = ws_inst.cell(row=r_idx, column=2, value=v)
        c1.alignment = Alignment(vertical="top", wrap_text=True)
        c2.alignment = Alignment(vertical="top", wrap_text=True)
        if r_idx == 1:
            c1.font = header_font
            c1.fill = header_fill
            c2.fill = header_fill
        elif k.startswith("RULES"):
            c1.font = sec_font
        elif k:
            c1.font = bold_font
    ws_inst.column_dimensions["A"].width = 34
    ws_inst.column_dimensions["B"].width = 105

    # Tab 2: Review_Sheet
    ws = wb.create_sheet("Review_Sheet")
    cols = [
        "doc_id", "txt_file", "company", "ticker", "year", "quarter", "sector",
        "EPS_phrase (paste exact quote or NONE)",
        "Revenue_phrase (paste exact quote or NONE)",
        "Notes (optional)"
    ]
    ws.append(cols)
    for col_i in range(1, len(cols) + 1):
        cell = ws.cell(row=1, column=col_i)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="0F172A")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"

    for row in selected:
        ws.append([
            row["doc_id"], row["txt_file"], row["company"], row["ticker"],
            int(row["year"]), row["quarter"], row["sector"], "", "", ""
        ])

    widths = [10, 24, 30, 10, 8, 9, 22, 52, 52, 26]
    for i, w in enumerate(widths, 1):
        col_letter = ws.cell(row=1, column=i).column_letter
        ws.column_dimensions[col_letter].width = w

    xlsx_path = OUT_DIR / "Human_Review_Template.xlsx"
    wb.save(xlsx_path)

    # Package ZIP
    zip_path = OUT_DIR / "Human_Review_500.zip"
    inst_txt = "\n".join(f"{k}: {v}" if v else k for k, v in instructions_rows)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("INSTRUCTIONS.txt", inst_txt)
        zf.write(xlsx_path, arcname="Human_Review_Template.xlsx")
        for row in selected:
            paras = Path(row["txt_filepath"]).read_text(errors="ignore").splitlines()
            s_idx, e_idx = row["pres_start_para"], row["pres_end_para"]
            header = (
                f"DOC_ID: {row['doc_id']}\n"
                f"COMPANY: {row['company']} ({row['ticker']})\n"
                f"TARGET PERIOD: {row['year']} {row['quarter']}\n"
                f"SECTOR: {row['sector']}\n"
                f"{'=' * 70}\n"
                f"PREPARED REMARKS (copy-paste the exact qualifying phrase into Excel)\n"
                f"{'=' * 70}\n\n"
            )
            body_lines = []
            for pno in range(s_idx, e_idx + 1):
                txt = clean_para(paras[pno - 1])
                if txt:
                    body_lines.append(f"[P{pno}] {txt}")
            zf.writestr(row["txt_file"], header + "\n\n".join(body_lines) + "\n")

    print(f"Built {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()


# ============================================================================
# PART B: Human Review Scorer (run separately on completed reviewer Excel)
# ============================================================================

"""Score a returned Human_Review_Template.xlsx against local model predictions.

Usage:
    python score_human_review.py path/to/returned_Human_Review_Template.xlsx [--audit path/to/audit.jsonl]
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

BIO_TAG_RE = re.compile(r"\s*\{BIO\s+\d+\s+<GO>\}")
WORD_RE = re.compile(r"\S*[\w]\S*")


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().strip('"').strip("'").strip("“”")).lower()


def locate_phrase(paragraphs, start_para, end_para, phrase: str):
    """Find verbatim (or whitespace-normalized) phrase inside prepared remarks; return (para_1based, word_1based)."""
    if not phrase or norm_ws(phrase) in {"", "none", "n/a", "na", "null", "absent"}:
        return None, None
    target = norm_ws(phrase)
    # Strip optional leading [P123] tag if reviewer copied it
    target = re.sub(r"^\[p\d+\]\s*", "", target)
    counts = [len(WORD_RE.findall(BIO_TAG_RE.sub("", p))) for p in paragraphs]
    for pno in range(start_para, end_para + 1):
        raw = BIO_TAG_RE.sub("", paragraphs[pno - 1])
        norm_p = norm_ws(raw)
        pos = norm_p.find(target)
        if pos != -1:
            # Map back to 1-based word offset inside paragraph
            words_before = len(WORD_RE.findall(norm_p[:pos]))
            word_1based = 1 + sum(counts[: pno - 1]) + words_before
            return pno, word_1based
    return -1, -1  # Not found verbatim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("returned_xlsx", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parent / "human_review_500_manifest.csv")
    parser.add_argument("--audit", type=Path, default=None, help="Optional model audit.jsonl to score against")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "human_review_scored.csv")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest).set_index("doc_id")
    sheet = pd.read_excel(args.returned_xlsx, sheet_name="Review_Sheet")

    audit_map = {}
    if args.audit and args.audit.exists():
        with args.audit.open() as f:
            for line in f:
                rec = json.loads(line)
                audit_map[rec["audit"]["filename"]] = rec

    eps_col = next(c for c in sheet.columns if c.lower().startswith("eps_phrase"))
    rev_col = next(c for c in sheet.columns if c.lower().startswith("revenue_phrase"))

    results = []
    unmatched_phrases = 0
    for _, r in sheet.iterrows():
        doc_id = str(r["doc_id"]).strip()
        if doc_id not in manifest.index:
            continue
        m = manifest.loc[doc_id]
        paras = Path(m["txt_filepath"]).read_text(errors="ignore").splitlines()
        s_p, e_p = int(m["pres_start_para"]), int(m["pres_end_para"])

        row_out = {"doc_id": doc_id, "key": m["key"], "filename": m["filename"]}
        for metric, col in [("eps", eps_col), ("revenue", rev_col)]:
            phrase = "" if pd.isna(r[col]) else str(r[col]).strip()
            hp, hw = locate_phrase(paras, s_p, e_p, phrase)
            if hp == -1:
                unmatched_phrases += 1
            row_out[f"{metric}_human_phrase"] = phrase
            row_out[f"{metric}_human_para"] = hp
            row_out[f"{metric}_human_word"] = hw
            if m["filename"] in audit_map:
                hit = audit_map[m["filename"]]["hits"][metric]
                mp, mw = hit.get("paragraph_location"), hit.get("numeric_transcript_word_location")
                row_out[f"{metric}_model_para"] = mp
                row_out[f"{metric}_model_word"] = mw
                row_out[f"{metric}_para_match"] = (hp == mp) if hp != -1 else None
        results.append(row_out)

    out_df = pd.DataFrame(results)
    out_df.to_csv(args.out, index=False)
    print(f"Processed {len(out_df)} reviewed docs -> {args.out}")
    print(f"Unmatched phrases (check typos): {unmatched_phrases}")
    if audit_map:
        for metric in ("eps", "revenue"):
            valid = out_df[f"{metric}_para_match"].dropna()
            if len(valid):
                print(f"  {metric.upper()} paragraph-or-absent agreement: {int(valid.sum())}/{len(valid)} ({valid.mean()*100:.1f}%)")


# Call score_review_excel(...) to evaluate returned reviewer sheets.
