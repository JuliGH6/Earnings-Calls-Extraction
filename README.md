# Earnings Calls Announcement-Location Extraction

Code and manuscript draft for analyzing the placement of quarterly **EPS** and **revenue** announcements within the prepared remarks of S&P Composite 1500 earnings calls (2019–2023).

> **Note on proprietary data:** All proprietary Bloomberg transcripts, financial metrics, model weights, intermediate tables, and rendered paper graphics live locally inside `data/` (which is strictly `.gitignore`d and not uploaded to GitHub). Earlier exploratory scripts and previous repository history are preserved on the [`old-attempts`](https://github.com/JuliGH6/Earnings-Calls-Extraction/tree/old-attempts) branch.

## Pipeline Overview

1. **`src/01_clean_and_match.py`** — Cleans downloaded Bloomberg PDF transcripts (removing headers, footers, speaker biomarkers, images, page numbers, and exact duplicates), isolates prepared remarks (*Presentation* to *Questions And Answers*), exports cleaned `.txt` files, and matches transcripts 1-to-1 to Bloomberg financial records by ticker, fiscal year, and quarter.
2. **`src/candidate_extractor.py`** — Permissive regular-expression candidate extractor for EPS and revenue clauses plus fixed context-window builder (`160 words before + <<candidate clause>> + 80 words after`).
3. **`src/03_prepare_public_dataset.py`** — Streams publicly available S&P 500 transcripts from Hugging Face (`kurry/sp500_earnings_transcripts`, `glopardo/sp500-earnings-transcripts`, `Rogersurf/earnings-call-transcripts`), excludes all 22,435 matched calls and the 500-call human validation holdout, formats them to match cleaned Bloomberg transcripts, and prepares batches for cloud LLM labeling (so no Bloomberg text ever leaves the local machine).
4. **`src/04_train_kaggle.py`** — End-to-end fine-tuning script for dedicated EPS and revenue `RoBERTa-Large` listwise softmax encoders (`ListwiseRanker` with learned `null_logit`) trained on Kaggle GPU (NVIDIA Tesla T4) using only labeled public transcripts.
5. **`src/05_local_inference.py`** — Runs the downloaded fine-tuned `RoBERTa-Large` models locally (Apple Silicon MPS / CUDA / CPU) across both the 500-call human validation holdout and the full 22,435 matched corpus.
6. **`src/06_human_validation.py`** — Builds the stratified 500-call unmatched holdout package for independent human reviewers and scores returned reviewer spreadsheets against local model predictions.
7. **`src/07_analysis_and_figures.py`** — Reproduces all figures (`Figs. 1–8`, `Figs. A1–A2`) and measurement-error-adjusted Welch/paired *t*-tests (`Table 1`) reported in the paper.

## Manuscript

- **`paper/paper_draft.md`** — Current manuscript draft (including Methodology, Findings, Discussion, Limitations, and Appendices A–C).

## Expected Local `data/` Layout (Gitignored)

```text
data/
├── PDF_transcripts/                              # Downloaded Bloomberg PDF transcripts
├── TXT_transcripts/                              # Cleaned transcript text files
├── Bloomberg_financial_data/                     # Bloomberg consensus & actuals Excel workbooks
├── Transcript_Locations_Matched_and_Model_v2.xlsx# Final matched + local model v2 inference output
├── 03_Transcript_Issue_Counts.xlsx               # Matching & cleaning issue counts
├── Public_Train_Val_Dataset.xlsx                 # 1,270 labeled public train/val transcripts
├── finetuned_listwise_model_v2/                  # Downloaded fine-tuned RoBERTa-Large weights (eps/, revenue/)
└── paper_figures/                                # Rendered paper graphics (Figs. 1–8, A1–A2)
```

## Setup

```bash
pip install -r requirements.txt
python src/07_analysis_and_figures.py
```
