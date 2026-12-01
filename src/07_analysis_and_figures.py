"""Step 7: Reproduce all figures and statistical tests reported in the paper.

Reads local outputs from ``data/`` (gitignored):
  - ``data/Transcript_Locations_Matched_and_Model_v2.xlsx``
  - ``data/03_Transcript_Issue_Counts.xlsx``
  - ``data/Public_Train_Val_Dataset.xlsx``

Generates ONLY the graphics used in the paper into ``data/paper_figures/``:
  - Fig. 1: methodology_flowchart_v3.png  (8-step pipeline overview)
  - Fig. 2: corpus_split_pie_v2.png       (27,573-PDF disposition & attrition pie chart)
  - Fig. 3: listwise_model_diagram.png    (hybrid listwise RoBERTa-Large architecture)
  - Fig. 4: figA_v2.png                   (overall mean locations by surprise sign)
  - Fig. 5: figB_v2.png                   (mean locations by fiscal quarter)
  - Fig. 6: figC_v2.png                   (mean locations by Noble et al. 2021 sector group)
  - Fig. 7: figD_v2.png                   (EPS location by surprise vigintile)
  - Fig. 8: figE_v2.png                   (Revenue location by surprise vigintile)
  - Fig. A1: figA1_v2.png                 (EPS location by individual sector)
  - Fig. A2: figA2_v2.png                 (Revenue location by individual sector)

Prints Table 1 (measurement-error-adjusted one-sided Welch / paired t-tests for all 5 primary claims)
and Table 2 (downloaded transcripts missing from final descriptive samples).
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.ticker import PercentFormatter
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
FIG_DIR = DATA_DIR / "paper_figures"

# Provisional validation accuracies (update with finalized 500-call human-validated accuracies)
ACC_EPS = 0.960
ACC_REV = 0.890
SIGMA_WRONG_SQ = (100.0 ** 2) / 12.0  # variance of uniform random mislocation over [0, 100]%
SIGMA_WORD_SQ = 2.0 ** 2              # within-paragraph word-picker noise (2 percentage points)

GROWTH_SECTORS = {"Consumer Discretionary", "Communications", "IT"}
VALUE_SECTORS = {"Consumer Staples", "Energy", "Financials", "Utilities"}

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cbd5e1"
plt.rcParams["axes.linewidth"] = 0.9


def sector_group(sector: str) -> str:
    if sector in GROWTH_SECTORS:
        return "Growth"
    if sector in VALUE_SECTORS:
        return "Value"
    return "Other"


def load_eligible_samples():
    """Load matched v2 workbook and apply strict boundary, financial, and model-location eligibility."""
    df = pd.read_excel(DATA_DIR / "Transcript_Locations_Matched_and_Model_v2.xlsx")
    matched = df[
        (df["Row Source"] == "Transcript")
        & (df["Match Status"] == "Matched by ticker and reporting quarter")
    ].copy()
    locations = matched.iloc[:, -1].map(json.loads)
    boundaries = [c for c in matched if c.startswith(("Presentation Start", "Presentation End"))]
    warnings = matched["Issue Details"].fillna("").str.split(r" \| |; ", regex=True)

    samples = {}
    for metric, other in [("EPS", "Revenue"), ("Revenue", "EPS")]:
        positions = pd.DataFrame([r[metric] or {} for r in locations], index=matched.index)
        fields = [f"Actual {metric}", f"Expected {metric}", f"{metric} Surprise", *boundaries]
        fb = matched[fields].apply(pd.to_numeric, errors="coerce")
        eligible = (
            warnings.map(lambda parts: all(not part or other in part for part in parts))
            & np.isfinite(fb).all(axis=1)
            & np.isfinite(positions[["word", "paragraph", "word_pct", "paragraph_pct"]]).all(axis=1)
            & positions["word_pct"].between(0, 100)
            & positions["paragraph_pct"].between(0, 100)
        )
        s = matched.loc[eligible].copy()
        s["loc_pct"] = positions.loc[eligible, "word_pct"]
        s["loc"] = s["loc_pct"] / 100.0
        s["surp"] = fb.loc[eligible, f"{metric} Surprise"]
        samples[metric] = s
    return samples


def meas_var(acc: float) -> float:
    return (1.0 - acc) * SIGMA_WRONG_SQ + SIGMA_WORD_SQ


def adj_welch(y1, y2, acc1: float, acc2: float | None = None):
    """One-sided measurement-error-adjusted Welch t-test for H1: mean(y1) > mean(y2)."""
    if acc2 is None:
        acc2 = acc1
    n1, n2 = len(y1), len(y2)
    m1, m2 = float(np.mean(y1)), float(np.mean(y2))
    v1 = float(np.var(y1, ddof=1)) + meas_var(acc1)
    v2 = float(np.var(y2, ddof=1)) + meas_var(acc2)
    se = np.sqrt(v1 / n1 + v2 / n2)
    t_stat = (m1 - m2) / se
    df_w = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    p_val = float(stats.t.sf(t_stat, df_w))
    return dict(m1=m1, m2=m2, diff=m1 - m2, t=float(t_stat), p=p_val, n1=n1, n2=n2)


def _clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_fig1_flowchart():
    """Fig. 1: 8-step overview of data processing and announcement-extraction pipeline."""
    fig, ax = plt.subplots(figsize=(12.2, 4.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    steps = [
        ("1", "Download S&P 1500 Bloomberg\ntranscripts & analyst estimates\n(2019–2023)", False),
        ("2", "Clean PDFs & isolate\nprepared remarks\n(exclude Q&A)", False),
        ("3", "Match transcripts to\nEPS & revenue data\nby firm–quarter", False),
        ("4", "Source public transcripts\n(excl. matched & human-review\ncalls) & match format", True),
        ("5", "Label earliest EPS & revenue\nannouncements in public calls\n(Gemini LLM)", True),
        ("6", "Fine-tune RoBERTa-Large\nmodels on labeled public calls\n(Kaggle GPU)", True),
        ("7", "Validate local models against\nhuman annotations\n(500 unmatched calls)", False),
        ("8", "Extract EPS & revenue\nlocations locally\n(22,435 matched calls)", False),
    ]
    box_w, box_h = 2.52, 1.18
    xs = [0.30, 3.32, 6.34, 9.36]
    y_top, y_bot = 2.62, 0.72
    local_style = ("#eff6ff", "#2b5c8f", "#2b5c8f")
    cloud_style = ("#fff7ed", "#d97742", "#c2410c")

    for idx, (num, text, is_public) in enumerate(steps):
        row, col = (0, idx) if idx < 4 else (1, idx - 4)
        x, y = xs[col], (y_top if row == 0 else y_bot)
        fc, ec, nc = cloud_style if is_public else local_style
        ax.add_patch(FancyBboxPatch((x, y), box_w, box_h, boxstyle="round,pad=0.06,rounding_size=0.14",
                                    facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=2))
        ax.add_patch(FancyBboxPatch((x + 0.08, y + box_h - 0.27), 0.30, 0.24,
                                    boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=nc, edgecolor="none", zorder=3))
        ax.text(x + 0.23, y + box_h - 0.15, num, ha="center", va="center", color="white",
                fontsize=8.5, fontweight="bold", zorder=4)
        ax.text(x + box_w / 2, y + box_h / 2 - 0.09, text, ha="center", va="center", color="#111827",
                fontsize=8.6, fontweight="medium", linespacing=1.28, zorder=4)

    arrow_kw = dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color="#4b5563", lw=1.6, zorder=1)
    for i in range(3):
        x1, x2 = xs[i] + box_w + 0.08, xs[i + 1] - 0.08
        ax.annotate("", xy=(x2, y_top + box_h / 2), xytext=(x1, y_top + box_h / 2), arrowprops=arrow_kw)
        ax.annotate("", xy=(x2, y_bot + box_h / 2), xytext=(x1, y_bot + box_h / 2), arrowprops=arrow_kw)

    x_from, y_from = xs[3] + box_w / 2, y_top - 0.06
    x_to, y_to = xs[0] + box_w / 2, y_bot + box_h + 0.08
    y_mid = (y_top + y_bot + box_h) / 2
    ax.plot([x_from, x_from, x_to], [y_from, y_mid, y_mid], color="#4b5563", lw=1.6, zorder=1)
    ax.annotate("", xy=(x_to, y_to), xytext=(x_to, y_mid), arrowprops=arrow_kw)

    ax.text(6.1, 4.30, "Overview of Data Processing and Announcement-Extraction Pipeline",
            ha="center", va="center", fontsize=12.8, fontweight="bold", color="#111827")
    leg_y = 0.22
    ax.add_patch(FancyBboxPatch((3.35, leg_y - 0.09), 0.24, 0.18, boxstyle="round,pad=0.01,rounding_size=0.04",
                                facecolor=local_style[0], edgecolor=local_style[1], lw=1.3))
    ax.text(3.68, leg_y, "Local processing (Bloomberg corpus)", ha="left", va="center", fontsize=8.6, color="#374151")
    ax.add_patch(FancyBboxPatch((6.45, leg_y - 0.09), 0.24, 0.18, boxstyle="round,pad=0.01,rounding_size=0.04",
                                facecolor=cloud_style[0], edgecolor=cloud_style[1], lw=1.3))
    ax.text(6.78, leg_y, "Public transcripts only (cloud-safe)", ha="left", va="center", fontsize=8.6, color="#374151")

    fig.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "methodology_flowchart_v3.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig2_corpus_pie():
    """Fig. 2: Initial Bloomberg transcript corpus disposition and attrition pie chart."""
    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    sizes = [4542, 500, 96, 22435]
    total = sum(sizes)
    pcts = [100 * s / total for s in sizes]
    colors = ["#d97742", "#5a9a7f", "#9aa5b1", "#2b5c8f"]
    explode = [0.06, 0.07, 0.09, 0.0]

    ax.set_xlim(-1.40, 2.58)
    ax.set_ylim(-1.26, 1.26)
    ax.set_aspect("equal")
    ax.axis("off")

    wedges, _ = ax.pie(
        sizes, colors=colors, explode=explode, startangle=-38, counterclock=True,
        radius=0.96, center=(-0.38, -0.02), wedgeprops=dict(edgecolor="white", linewidth=1.8),
    )
    ax.text(-0.66, -0.04, f"Uniquely Matched\nto Bloomberg\n\n{sizes[3]:,}\n({pcts[3]:.1f}%)",
            ha="center", va="center", color="white", fontsize=11.0, fontweight="bold", linespacing=1.25)

    ang_o = np.deg2rad(0.5 * (wedges[0].theta1 + wedges[0].theta2))
    cx, cy = wedges[0].center
    ax.text(cx + 0.56 * wedges[0].r * np.cos(ang_o), cy + 0.56 * wedges[0].r * np.sin(ang_o),
            "16.5%", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")

    def wedge_point(wedge, frac=0.5, r_scale=1.02):
        ang = np.deg2rad(wedge.theta1 + frac * (wedge.theta2 - wedge.theta1))
        return wedge.center[0] + wedge.r * r_scale * np.cos(ang), wedge.center[1] + wedge.r * r_scale * np.sin(ang)

    ax.annotate(f"Exact Duplicate PDFs Removed in Cleaning: {sizes[2]:,} ({pcts[2]:.1f}%)",
                xy=wedge_point(wedges[2]), xytext=(0.82, 1.04), ha="left", va="center",
                fontsize=8.9, fontweight="bold", color="#374151",
                bbox=dict(boxstyle="round,pad=0.38", fc="#f8fafc", ec="#9aa5b1", lw=1.2),
                arrowprops=dict(arrowstyle="-|>", color="#6b7280", lw=1.3, connectionstyle="arc3,rad=0.14"))
    ax.annotate(f"Human Validation Holdout: {sizes[1]:,} ({pcts[1]:.1f}%)\nStratified unmatched calls across year, quarter & 11 sectors",
                xy=wedge_point(wedges[1]), xytext=(0.82, 0.64), ha="left", va="center",
                fontsize=8.7, color="#1e4d3b", linespacing=1.3,
                bbox=dict(boxstyle="round,pad=0.42", fc="#eef7f3", ec="#5a9a7f", lw=1.2),
                arrowprops=dict(arrowstyle="-|>", color="#5a9a7f", lw=1.4, connectionstyle="arc3,rad=0.06"))
    ax.annotate(
        f"Unmatched Pool (excl. human holdout): {sizes[0]:,} ({pcts[0]:.1f}%)\n"
        "Attrition across all 5,042 unmatched transcripts:\n"
        "• 4,878 no Bloomberg financial record\n"
        "• 134 multiple competing transcripts per firm–quarter\n"
        "• 30 missing or ambiguous ticker/quarter metadata",
        xy=wedge_point(wedges[0], 0.62), xytext=(0.82, -0.02), ha="left", va="center",
        fontsize=8.5, color="#7c2d12", linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.46", fc="#fff7ed", ec="#d97742", lw=1.3),
        arrowprops=dict(arrowstyle="-|>", color="#d97742", lw=1.5, connectionstyle="arc3,rad=-0.04"))
    ax.annotate(
        "Public-Web Data → Cloud Train / Val (1,070 / 200)\n"
        "We located public-web duplicates for 476 calls in this\n"
        "unmatched set and added 794 extra public S&P 500\n"
        "transcripts (not in our downloaded corpus) to enlarge\n"
        "the training/validation sets for cloud LLM labeling &\n"
        "fine-tuning — keeping all Bloomberg text strictly local.",
        xy=wedge_point(wedges[0], 0.22), xytext=(0.82, -0.86), ha="left", va="center",
        fontsize=8.4, color="#1e3a5f", linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.46", fc="#eff6ff", ec="#2b5c8f", lw=1.4),
        arrowprops=dict(arrowstyle="-|>", color="#2b5c8f", lw=1.8, connectionstyle="arc3,rad=-0.16"))

    fig.suptitle("Initial Bloomberg Transcript Corpus Disposition and Attrition (N = 27,573 Downloaded PDFs)",
                 x=0.5, y=0.96, fontsize=12.5, fontweight="bold", color="#111827")
    ax.text(0.55, -1.24,
            "Note: 27,573 downloaded PDFs − 96 exact duplicates = 27,477 unique transcripts (22,435 uniquely matched + 5,042 unmatched).",
            ha="center", va="center", fontsize=8.3, style="italic", color="#4b5563")
    fig.tight_layout(rect=[0, 0.01, 1, 0.93])
    fig.savefig(FIG_DIR / "corpus_split_pie_v2.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig3_model_diagram():
    """Fig. 3: Hybrid listwise RoBERTa-Large model architecture diagram."""
    fig, ax = plt.subplots(figsize=(12.4, 5.4), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.text(6.2, 5.12, "Hybrid Listwise Announcement-Location Model (Per Transcript, Variable K Candidates)",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#111827")

    doc_x, doc_y, doc_w, doc_h = 0.25, 0.72, 2.05, 3.85
    ax.add_patch(FancyBboxPatch((doc_x, doc_y), doc_w, doc_h, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor="#fafafa", edgecolor="#4b5563", linewidth=1.5, zorder=2))
    ax.text(doc_x + doc_w / 2, doc_y + doc_h + 0.18, "Prepared Remarks",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1f2937")
    ax.text(doc_x + doc_w / 2, doc_y - 0.25, "Regex extracts K\ncandidate windows",
            ha="center", va="center", fontsize=7.8, color="#4b5563", linespacing=1.2)

    line_ys = np.linspace(doc_y + doc_h - 0.28, doc_y + 0.24, 17)
    cand_indices = {2: ("Cand 1", "#2563eb", "#dbeafe"), 6: ("Cand 2", "#0d9488", "#ccfbf1"), 14: ("Cand K", "#d97706", "#fef3c7")}
    cand_anchors = {}
    for idx, ly in enumerate(line_ys):
        if idx in cand_indices:
            lbl, ec, fc = cand_indices[idx]
            ax.add_patch(FancyBboxPatch((doc_x + 0.12, ly - 0.11), doc_w - 0.24, 0.22,
                                        boxstyle="round,pad=0.02,rounding_size=0.05", facecolor=fc, edgecolor=ec, lw=1.4, zorder=4))
            ax.text(doc_x + doc_w / 2, ly, lbl, ha="center", va="center", fontsize=7.6, fontweight="bold", color=ec, zorder=5)
            cand_anchors[lbl] = (doc_x + doc_w - 0.08, ly, ec)
        elif idx == 10:
            ax.text(doc_x + doc_w / 2, (line_ys[10] + line_ys[11]) / 2, "⋮", ha="center", va="center",
                    fontsize=14, color="#6b7280", fontweight="bold", zorder=4)
        elif idx != 11:
            lw_frac = 0.78 if idx % 3 != 0 else 0.58
            ax.plot([doc_x + 0.16, doc_x + 0.16 + (doc_w - 0.32) * lw_frac], [ly, ly],
                    color="#cbd5e1", lw=2.4, solid_capstyle="round", zorder=3)

    enc_x, enc_w, enc_h = 3.05, 2.00, 0.68
    enc_ys = {"Cand 1": 3.72, "Cand 2": 2.66, "Cand K": 1.18}
    for lbl, ey in enc_ys.items():
        ax.add_patch(FancyBboxPatch((enc_x, ey), enc_w, enc_h, boxstyle="round,pad=0.04,rounding_size=0.10",
                                    facecolor="#eff6ff", edgecolor="#2b5c8f", lw=1.5, zorder=3))
        ax.text(enc_x + enc_w / 2, ey + enc_h * 0.60, "RoBERTa-Large", ha="center", va="center",
                fontsize=8.8, fontweight="bold", color="#1e3a5f", zorder=4)
        ax.text(enc_x + enc_w / 2, ey + enc_h * 0.25, f"({lbl} + context)", ha="center", va="center",
                fontsize=7.3, color="#475569", zorder=4)
        sx, sy, sc = cand_anchors[lbl]
        ax.annotate("", xy=(enc_x - 0.06, ey + enc_h / 2), xytext=(sx + 0.04, sy),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.28", color=sc, lw=1.6), zorder=5)

    ax.text(enc_x + enc_w / 2, 2.25, "⋮", ha="center", va="center", fontsize=18, fontweight="bold", color="#64748b")
    ax.text(enc_x + enc_w / 2, 0.72, "Shared encoder weights\n(variable K per call)", ha="center", va="center",
            fontsize=7.8, color="#4b5563", linespacing=1.2)

    nx, nr = 6.25, 0.24
    neuron_ys = {k: v + enc_h / 2 for k, v in enc_ys.items()}
    s_labels = {"Cand 1": r"$s_1$", "Cand 2": r"$s_2$", "Cand K": r"$s_K$"}
    for lbl, ny in neuron_ys.items():
        ey = enc_ys[lbl]
        for frac in [0.22, 0.40, 0.60, 0.78]:
            ax.annotate("", xy=(nx - nr - 0.03, ny), xytext=(enc_x + enc_w + 0.06, ey + enc_h * frac),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.20", color="#64748b", lw=1.0, alpha=0.85), zorder=2)
        ax.add_patch(Circle((nx, ny), nr, facecolor="#ffffff", edgecolor="#2b5c8f", lw=1.7, zorder=4))
        ax.text(nx, ny, s_labels[lbl], ha="center", va="center", fontsize=10.0, fontweight="bold", color="#1e3a5f", zorder=5)

    ax.text((enc_x + enc_w + nx) / 2, 4.55, "Linear head\n(tokens → score)", ha="center", va="center", fontsize=7.6, color="#475569")
    ax.text(nx, 2.25, "⋮", ha="center", va="center", fontsize=18, fontweight="bold", color="#64748b")
    ax.text(nx, 4.72, "Logits", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1f2937")

    s0_y = 0.56
    ax.add_patch(Circle((nx, s0_y), nr, facecolor="#fff7ed", edgecolor="#c2410c", lw=1.8, linestyle="--", zorder=4))
    ax.text(nx, s0_y, r"$s_0$", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#c2410c", zorder=5)
    ax.text(nx - 0.34, s0_y, "Learned NULL\nscalar (no text)", ha="right", va="center", fontsize=7.6, fontweight="bold", color="#c2410c")

    sm_x, sm_y, sm_w, sm_h = 7.45, 1.35, 1.25, 2.45
    ax.add_patch(FancyBboxPatch((sm_x, sm_y), sm_w, sm_h, boxstyle="round,pad=0.05,rounding_size=0.14",
                                facecolor="#f0fdf4", edgecolor="#15803d", lw=1.7, zorder=3))
    ax.text(sm_x + sm_w / 2, sm_y + sm_h * 0.62, "Softmax", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#14532d", zorder=4)
    ax.text(sm_x + sm_w / 2, sm_y + sm_h * 0.35, r"$p_0, p_1, \ldots, p_K$" + "\n(sum = 1)", ha="center", va="center", fontsize=8.0, color="#166534", zorder=4)
    for ny, col in [(neuron_ys["Cand 1"], "#2b5c8f"), (neuron_ys["Cand 2"], "#2b5c8f"), (neuron_ys["Cand K"], "#2b5c8f"), (s0_y, "#c2410c")]:
        ax.annotate("", xy=(sm_x - 0.06, np.clip(ny, sm_y + 0.25, sm_y + sm_h - 0.25)), xytext=(nx + nr + 0.04, ny),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=col, lw=1.5), zorder=2)

    rl_x, rl_y, rl_w, rl_h = 9.40, 1.15, 2.75, 2.85
    ax.add_patch(FancyBboxPatch((rl_x, rl_y), rl_w, rl_h, boxstyle="round,pad=0.06,rounding_size=0.14",
                                facecolor="#f8fafc", edgecolor="#334155", lw=1.6, zorder=3))
    ax.text(rl_x + rl_w / 2, rl_y + rl_h - 0.30, "Deterministic Selection", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#0f172a", zorder=4)
    ax.text(rl_x + 0.16, rl_y + rl_h - 0.62,
            "1. Abstain (NONE):\n   if  p_null ≥ 0.50\n\n2. Otherwise, pick the\n   EARLIEST candidate i\n   with  p_i ≥ 0.15\n   and   p_i > p_null\n\n3. Fallback:\n   argmax_i p_i",
            ha="left", va="top", fontsize=8.3, color="#1e293b", linespacing=1.28, zorder=4)
    ax.annotate("", xy=(rl_x - 0.08, sm_y + sm_h / 2), xytext=(sm_x + sm_w + 0.06, sm_y + sm_h / 2),
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color="#15803d", lw=1.8), zorder=4)

    fig.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "listwise_model_diagram.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_findings_figures(samples):
    """Generate Figs. 4–8 (Findings) and Figs. A1–A2 (Appendix A)."""
    # Fig. 4: Overall by surprise sign
    fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=300)
    cats = ["Negative Revenue Surprise", "Positive Revenue Surprise", "Negative EPS Surprise", "Positive EPS Surprise"]
    vals = [
        samples["Revenue"][samples["Revenue"]["surp"] < 0]["loc"].mean(),
        samples["Revenue"][samples["Revenue"]["surp"] > 0]["loc"].mean(),
        samples["EPS"][samples["EPS"]["surp"] < 0]["loc"].mean(),
        samples["EPS"][samples["EPS"]["surp"] > 0]["loc"].mean(),
    ]
    bars = ax.barh(cats, vals, color=["red", "blue", "red", "blue"], height=0.72)
    for b, v in zip(bars, vals):
        ax.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v*100:.1f}%", va="center", ha="left", fontsize=10)
    ax.set_xlim(0, 0.50)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", linestyle="--", alpha=0.45, color="#cbd5e1")
    ax.set_xlabel("Mean word position in prepared remarks", fontsize=10.5)
    ax.set_title("Overall Average Announcement Location within Earnings Calls", fontsize=12.5, pad=10)
    _clean_ax(ax)
    fig.savefig(FIG_DIR / "figA_v2.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Fig. 5: By fiscal quarter
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 6.2), dpi=300)
    qs = ["Q4", "Q3", "Q2", "Q1"]
    for ax, m in zip(axes, ["EPS", "Revenue"]):
        means = [samples[m][samples[m]["Quarter"] == q]["loc"].mean() for q in qs]
        bars = ax.barh(qs, means, color="skyblue", height=0.72)
        for b, v in zip(bars, means):
            ax.text(v + 0.006, b.get_y() + b.get_height() / 2, f"{v*100:.1f}%", va="center", ha="left", fontsize=9.5)
        ax.set_xlim(0, 0.48)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_ylabel("Quarter", fontsize=10)
        ax.set_xlabel("Mean word position in prepared remarks", fontsize=9.5)
        ax.set_title(f"Mean {m} Announcement Location by Quarter", fontsize=11.5, pad=6)
        _clean_ax(ax)
    fig.tight_layout(h_pad=1.4)
    fig.savefig(FIG_DIR / "figB_v2.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Fig. 6: By Noble et al. (2021) sector group
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 6.0), dpi=300)
    grps = ["Growth", "Other", "Value"]
    for ax, m in zip(axes, ["EPS", "Revenue"]):
        s = samples[m].assign(grp=samples[m]["Sector"].map(sector_group))
        means = [s[s["grp"] == g]["loc"].mean() for g in grps]
        bars = ax.barh(grps, means, color="skyblue", height=0.70)
        for b, v in zip(bars, means):
            ax.text(v + 0.006, b.get_y() + b.get_height() / 2, f"{v*100:.1f}%", va="center", ha="left", fontsize=9.8)
        ax.set_xlim(0, 0.52)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_ylabel("Sector Group", fontsize=10)
        ax.set_xlabel("Mean word position in prepared remarks", fontsize=9.5)
        ax.set_title(f"Mean {m} Announcement Location by Sector Group", fontsize=11.5, pad=6)
        _clean_ax(ax)
    fig.tight_layout(h_pad=1.4)
    fig.savefig(FIG_DIR / "figC_v2.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Figs. 7 & 8: Surprise vigintiles
    for m, fname in [("EPS", "figD_v2.png"), ("Revenue", "figE_v2.png")]:
        s = samples[m].sort_values("surp").reset_index(drop=True)
        s["vig"] = pd.qcut(s.index, 20, labels=range(1, 21))
        vg = s.groupby("vig", observed=True).agg(loc=("loc", "mean"), surp=("surp", "mean"))
        overall_mean = s["loc"].mean()
        fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=300)
        ax.barh(range(1, 21), vg["loc"], color=["red" if v < 0 else "blue" for v in vg["surp"]], height=0.74)
        ax.axvline(overall_mean, color="purple", linestyle="--", lw=1.8, label=f"Mean Location ({overall_mean*100:.1f}%)")
        ax.set_yticks(range(1, 21))
        ax.set_xlim(0, max(vg["loc"]) * 1.12)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(axis="x", linestyle="-", alpha=0.35, color="#cbd5e1")
        ax.set_ylabel("Vigintile (1 = most negative surprise, 20 = most positive surprise)", fontsize=10)
        ax.set_xlabel("Mean word position in prepared remarks", fontsize=10.5)
        ax.set_title(f"Overall Mean {m} Announcement Location by {m} Surprise Vigintile", fontsize=12, pad=8)
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)
        _clean_ax(ax)
        fig.savefig(FIG_DIR / fname, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    # Appendix A: Figs. A1 & A2
    sec_order = sorted(samples["EPS"]["Sector"].unique(), reverse=True)
    for m, fname in [("EPS", "figA1_v2.png"), ("Revenue", "figA2_v2.png")]:
        means = [samples[m][samples[m]["Sector"] == sec]["loc"].mean() for sec in sec_order]
        fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=300)
        bars = ax.barh(sec_order, means, color="skyblue", height=0.72)
        for b, v in zip(bars, means):
            ax.text(v + 0.006, b.get_y() + b.get_height() / 2, f"{v*100:.1f}%", va="center", ha="left", fontsize=9.2)
        ax.set_xlim(0, 0.62)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_ylabel("Sector", fontsize=10)
        ax.set_xlabel("Mean word position in prepared remarks", fontsize=10)
        ax.set_title(f"Mean {m} Announcement Location by Individual Sector", fontsize=11.8, pad=8)
        _clean_ax(ax)
        fig.savefig(FIG_DIR / fname, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def print_table1_tests(samples):
    """Print measurement-error-adjusted Welch / paired t-tests for all 5 primary claims (Table 1)."""
    print("\n=== TABLE 1: MEASUREMENT-ERROR-ADJUSTED SIGNIFICANCE TESTS ===")
    for m, acc in [("EPS", ACC_EPS), ("Revenue", ACC_REV)]:
        s = samples[m]
        r = adj_welch(s[s["surp"] < 0]["loc_pct"], s[s["surp"] > 0]["loc_pct"], acc)
        print(f"Claim 1 ({m} Neg > Pos): +{r['diff']:.2f} pp | t={r['t']:.2f} | p={r['p']:.3e}")

    r_unp = adj_welch(samples["EPS"]["loc_pct"], samples["Revenue"]["loc_pct"], ACC_EPS, ACC_REV)
    both = samples["EPS"][["Original Filename", "loc_pct"]].merge(
        samples["Revenue"][["Original Filename", "loc_pct"]], on="Original Filename", suffixes=("_eps", "_rev")
    )
    diff_pair = both["loc_pct_eps"] - both["loc_pct_rev"]
    v_pair = float(np.var(diff_pair, ddof=1)) + meas_var(ACC_EPS) + meas_var(ACC_REV)
    t_pair = float(np.mean(diff_pair) / np.sqrt(v_pair / len(diff_pair)))
    p_pair = float(stats.t.sf(t_pair, len(diff_pair) - 1))
    print(f"Claim 2 (EPS > Rev): +{r_unp['diff']:.2f} pp (unpaired t={r_unp['t']:.2f}, p={r_unp['p']:.3e}) | paired N={len(both):,}: +{np.mean(diff_pair):.2f} pp (t={t_pair:.2f}, p={p_pair:.3e})")

    for m, acc in [("EPS", ACC_EPS), ("Revenue", ACC_REV)]:
        s = samples[m]
        r = adj_welch(s[s["Quarter"] == "Q4"]["loc_pct"], s[s["Quarter"] != "Q4"]["loc_pct"], acc)
        print(f"Claim 3 ({m} Q4 > Q1-Q3): +{r['diff']:.2f} pp | t={r['t']:.2f} | p={r['p']:.3e}")

    seps = samples["EPS"].assign(grp=samples["EPS"]["Sector"].map(sector_group))
    for g1, g2 in [("Growth", "Other"), ("Other", "Value"), ("Growth", "Value")]:
        r = adj_welch(seps[seps["grp"] == g1]["loc_pct"], seps[seps["grp"] == g2]["loc_pct"], ACC_EPS)
        print(f"Claim 4 (EPS {g1} > {g2}): +{r['diff']:.2f} pp | t={r['t']:.2f} | p={r['p']:.3e}")

    for m, acc in [("EPS", ACC_EPS), ("Revenue", ACC_REV)]:
        s = samples[m].sort_values("surp").reset_index(drop=True)
        s["vig"] = pd.qcut(s.index, 20, labels=range(1, 21)).astype(int)
        r = adj_welch(s[s["vig"].isin([1, 20])]["loc_pct"], s[s["vig"].between(6, 15)]["loc_pct"], acc)
        print(f"Claim 5 ({m} V1&V20 > V6-V15): +{r['diff']:.2f} pp | t={r['t']:.2f} | p={r['p']:.3e}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1_flowchart()
    plot_fig2_corpus_pie()
    plot_fig3_model_diagram()
    samples = load_eligible_samples()
    plot_findings_figures(samples)
    print_table1_tests(samples)
    print(f"\nSaved all 10 paper figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
