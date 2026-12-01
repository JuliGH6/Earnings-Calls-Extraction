"""Shared candidate extraction, upgraded word-location finder, and fixed-window model input builder.

Used identically for:
  1. Generating the Colab training/validation CSV
  2. Local inference on the 22,435 matched earnings calls
  3. Evaluation on the 500 Human Review holdout
"""
import re

BIO_TAG_RE = re.compile(r"\s*\{BIO\s+\d+\s+<GO>\}")
WORD_RE = re.compile(r"\S*[\w]\S*")

NUMBER_PAT = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
SPELLED_NUM_PAT = r"(?:zero|breakeven|break-even|break\s+even|one|two|three|four|five|six|seven|eight|nine|ten)\s*(?:cents?|dollars?)?"
AMOUNT_RE = re.compile(
    rf"(?:[$€£]\s*\(?\s*{NUMBER_PAT}\)?(?:\s*(?:billion|million|thousand|bn|mm))?"
    rf"|\b{NUMBER_PAT}\s*(?:billion|million|thousand|bn|mm|cents?|dollars?)\b"
    rf"|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:cents?|dollars?)\b"
    rf"|\bbreakeven\b|\bbreak-even\b|\bbreak\s+even\b)",
    re.I,
)
PERCENT_RE = re.compile(
    rf"(?:[-\u2212]?\s*{NUMBER_PAT}\s*(?:%|percent\b|percentage\s+points?\b|basis\s+points?\b|bps\b))",
    re.I,
)
FLAT_RE = re.compile(r"\b(?:flat|unchanged|in\s+line\s+with\s+(?:last\s+year|prior\s+year|the\s+prior))\b", re.I)

EPS_RE = re.compile(
    r"\b(?:EPS|(?:diluted\s+|basic\s+|adjusted\s+|non-GAAP\s+|GAAP\s+|core\s+|operating\s+)?(?:earnings|net\s+income|income|loss|profit)\b"
    r"(?:(?!\b(?:earnings|income|loss|profit|EPS)\b)[^;!?]){0,95}?\bper\s+(?:(?:basic\s+and\s+|fully\s+)?(?:diluted|basic|common)\s+)?share\b"
    r"|per\s+(?:(?:basic\s+and\s+|fully\s+)?(?:diluted|basic|common)\s+)?share\b"
    r"|\b(?:a|per)\s+share\b)",
    re.I,
)
REVENUE_RE = re.compile(
    r"\b(?:revenues?|net\s+sales|total\s+sales|consolidated\s+sales|product\s+sales|daily\s+sales|sales|turnover|top[- ]line)\b",
    re.I,
)

# Per-share specific pattern to prioritize EPS over Net Income in "$23.2M or $1.35 per diluted share"
PER_SHARE_NUM_RE = re.compile(
    rf"({AMOUNT_RE.pattern}|{PERCENT_RE.pattern})\s*(?:per\s+(?:(?:basic\s+and\s+|fully\s+)?(?:diluted|basic|common)\s+)?share|\ba\s+share\b)",
    re.I,
)
EPS_AFTER_NUM_RE = re.compile(
    rf"\b(?:EPS|earnings\s+per\s+(?:diluted\s+|basic\s+)?share|loss\s+per\s+(?:diluted\s+|basic\s+)?share)\b[^.;!?]{{0,45}}?({AMOUNT_RE.pattern}|{PERCENT_RE.pattern})",
    re.I,
)

CLAUSE_STOP_RE = re.compile(r"(?:[;!?]|\.\s+(?=[A-Z])|\bversus\b|\bcompared\s+(?:to|with)\b|\bvs\.?\b)", re.I)
PRIOR_AFTER_RE = re.compile(r"^\s*(?:in\s+(?:the\s+)?(?:prior|last|year[- ]ago)|a\s+year\s+ago|last\s+year)", re.I)
PRIOR_BEFORE_RE = re.compile(r"\b(?:compared\s+(?:to|with)|versus|vs\.?|from|up\s+from|down\s+from)\s*$", re.I)

NON_EPS_PER_SHARE_RE = re.compile(
    r"\b(?:FFO|AFFO|core\s+FFO|FAD|book\s+value|tangible\s+book\s+value|NAV|dividend|dividends|distribution|cash\s+flow|free\s+cash\s+flow|EBITDA|repurchas|buyback|price)\s+(?:per\s+(?:diluted\s+|basic\s+|common\s+)?share|was\s+\$[\d.]+\s+per\s+share)",
    re.I,
)


def clean_para(text: str) -> str:
    return BIO_TAG_RE.sub("", text).strip()


def word_spans(text: str):
    return list(WORD_RE.finditer(text))


def split_sentences(text: str):
    """Split paragraph into sentence (start, end, text) spans without breaking decimals like $1.35."""
    spans = []
    start = 0
    for m in re.finditer(r"(?<!\b[A-Z])(?<!\bvs)(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bInc)(?<!\bCorp)[.!?]+(?:\s+|$)", text):
        end = m.end()
        if end > start:
            spans.append((start, end, text[start:end].strip()))
            start = end
    if start < len(text):
        spans.append((start, len(text), text[start:].strip()))
    return [(s, e, t) for s, e, t in spans if t]


def linked_number(clause: str, metric: str, metric_match: re.Match):
    """Upgraded word-location finder: returns (char_offset_in_clause, evidence_text) or None."""
    # 1. For EPS: strongly prefer a number directly attached to "per share" or immediately after "EPS"
    if metric == "eps":
        for m in PER_SHARE_NUM_RE.finditer(clause):
            num_start, num_end = m.start(1), m.end(1)
            if PRIOR_BEFORE_RE.search(clause[max(0, num_start - 35):num_start]):
                continue
            if PRIOR_AFTER_RE.search(clause[m.end():m.end() + 40]):
                continue
            return num_start, m.group(1).strip()
        for m in EPS_AFTER_NUM_RE.finditer(clause):
            num_start, num_end = m.start(1), m.end(1)
            if PRIOR_BEFORE_RE.search(clause[max(0, num_start - 35):num_start]):
                continue
            return num_start, m.group(1).strip()

    # 2. General search near metric_match (stopping at comparison clauses)
    other_re = REVENUE_RE if metric == "eps" else EPS_RE
    start = metric_match.start()
    following = other_re.search(clause, metric_match.end())
    stop = following.start() if following else len(clause)
    after = clause[metric_match.end():stop]
    after = CLAUSE_STOP_RE.split(after, maxsplit=1)[0]
    stop = metric_match.end() + len(after[:120])

    before = clause[max(0, start - 55):start]
    before_tail = re.split(r"[,;]|\band\b|\bwith\b|\bwhile\b|\bon\b", before, flags=re.I)[-1]
    before_base = start - len(before_tail)

    for pattern in (AMOUNT_RE, PERCENT_RE, FLAT_RE):
        offsets = [(m.start(), m.end(), m.group().strip()) for m in pattern.finditer(clause, start, stop)]
        if not other_re.search(before_tail):
            for m in pattern.finditer(before_tail):
                offsets.append((before_base + m.start(), before_base + m.end(), m.group().strip()))
        for left, right, text in offsets:
            if PRIOR_AFTER_RE.search(clause[right:right + 40]) or PRIOR_BEFORE_RE.search(clause[max(0, left - 35):left]):
                continue
            return left, text

    # 3. Fallback: any amount/percent/flat in the clause not preceded by comparison cue
    for pattern in (AMOUNT_RE, PERCENT_RE, FLAT_RE):
        for m in pattern.finditer(clause):
            if PRIOR_BEFORE_RE.search(clause[max(0, m.start() - 35):m.start()]):
                continue
            return m.start(), m.group().strip()
    return None


def extract_candidates(paragraphs, start_para: int, end_para: int, metric: str):
    """Extract all permissive candidate clauses for metric in 1-based [start_para, end_para]."""
    term_re = EPS_RE if metric == "eps" else REVENUE_RE
    cleaned = [clean_para(p) for p in paragraphs]
    word_counts = [len(word_spans(p)) for p in cleaned]

    pres_start_word = 1 + sum(word_counts[: start_para - 1])
    pres_end_word = sum(word_counts[:end_para])
    pres_len = max(1, pres_end_word - pres_start_word)

    cands = []
    cur_speaker = "Unknown"
    for pno in range(start_para, end_para + 1):
        para = cleaned[pno - 1]
        if not para:
            continue
        # Detect short speaker-name lines (no digits, <= 6 words, no sentence punctuation)
        if word_counts[pno - 1] <= 6 and not re.search(r"[\d.,;!?]", para):
            cur_speaker = para
            continue

        spans = word_spans(para)
        para_word_base = 1 + sum(word_counts[: pno - 1])

        for s_start, s_end, sent in split_sentences(para):
            m = term_re.search(sent)
            if not m:
                continue
            if metric == "eps" and NON_EPS_PER_SHARE_RE.search(sent) and not re.search(r"\b(?:EPS|earnings\s+per|net\s+(?:income|loss)\b.*\bper\s+share)\b", sent, re.I):
                continue
            ln = linked_number(sent, metric, m)
            if ln is None:
                continue
            rel_off, ev_text = ln
            abs_char_off = s_start + rel_off
            word_in_para = sum(1 for w in spans if w.end() <= abs_char_off)
            numeric_word = para_word_base + word_in_para
            word_pct = max(0.0, min(100.0, (numeric_word - pres_start_word) / pres_len * 100.0))

            cands.append({
                "paragraph_location": pno,
                "sent_start_char": s_start,
                "sent_end_char": s_end,
                "numeric_transcript_word_location": numeric_word,
                "word_pct": round(word_pct, 3),
                "numeric_evidence": ev_text,
                "clause": sent,
                "speaker": cur_speaker,
            })
    return cands


def build_model_input(
    paragraphs,
    start_para: int,
    end_para: int,
    company: str,
    target_yq: str,
    metric: str,
    cand: dict,
    rank_idx: int,
    total_cands: int,
    words_before: int = 160,
    words_after: int = 80,
) -> str:
    """Build fixed-word-window model input with <<clause>> markers (no is_Q4 flag)."""
    pno = int(cand["paragraph_location"])
    s_start = int(cand["sent_start_char"])
    s_end = int(cand["sent_end_char"])
    clause = cand["clause"]

    # Collect text before the candidate clause across prepared remarks (preserving \n)
    before_chunks = []
    for p in range(start_para, pno):
        t = clean_para(paragraphs[p - 1])
        if t:
            before_chunks.append(t)
    target_para = clean_para(paragraphs[pno - 1])
    prefix_in_para = target_para[:s_start].strip()
    suffix_in_para = target_para[s_end:].strip()

    # Gather last `words_before` words with paragraph breaks preserved
    before_tokens = []
    for chunk in before_chunks:
        before_tokens.extend(chunk.split())
        before_tokens.append("\n")
    if prefix_in_para:
        before_tokens.extend(prefix_in_para.split())

    # Trim from the left keeping exactly `words_before` non-newline words
    kept_before = []
    wcount = 0
    for tok in reversed(before_tokens):
        if tok == "\n":
            kept_before.append(tok)
        else:
            if wcount >= words_before:
                break
            kept_before.append(tok)
            wcount += 1
    kept_before.reverse()
    before_str = " ".join(kept_before).replace(" \n ", "\n").replace("\n ", "\n").strip()

    # Gather first `words_after` words with paragraph breaks preserved
    after_tokens = []
    if suffix_in_para:
        after_tokens.extend(suffix_in_para.split())
        after_tokens.append("\n")
    for p in range(pno + 1, end_para + 1):
        t = clean_para(paragraphs[p - 1])
        if t:
            after_tokens.extend(t.split())
            after_tokens.append("\n")
        if sum(1 for x in after_tokens if x != "\n") >= words_after:
            break

    kept_after = []
    wcount = 0
    for tok in after_tokens:
        if tok == "\n":
            kept_after.append(tok)
        else:
            if wcount >= words_after:
                break
            kept_after.append(tok)
            wcount += 1
    after_str = " ".join(kept_after).replace(" \n ", "\n").replace(" \n", "\n").strip()

    sep_before = " " if prefix_in_para else ("\n" if before_str else "")
    sep_after = " " if suffix_in_para else ("\n" if after_str else "")
    window_text = f"{before_str}{sep_before}<<{clause}>>{sep_after}{after_str}".strip()

    header = (
        f"metric: {metric.upper()} | company: {company} | target_yq: {target_yq} | "
        f"speaker: {cand.get('speaker', 'Unknown')} | pos: {cand['word_pct']:.1f}% | "
        f"cand_rank: {rank_idx} of {total_cands}"
    )
    return f"{header}\n{window_text}"
