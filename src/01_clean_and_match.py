"""Step 1: Clean Bloomberg earnings call PDFs, isolate prepared remarks, and match to Bloomberg financial data.

Reads local PDFs from ``data/PDF_transcripts/`` and Bloomberg financial workbooks from
``data/Bloomberg_financial_data/``, removes headers/footers/page numbers/biomarkers/duplicates,
isolates the prepared remarks ("Presentation" to "Questions And Answers"), exports cleaned TXT files
to ``data/TXT_transcripts/``, and writes matched records & issue counts to ``data/``.
"""
import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
PDF_DIR = DATA_DIR / "PDF_transcripts"
TXT_DIR = DATA_DIR / "TXT_transcripts"
BLOOMBERG_DIR = DATA_DIR / "Bloomberg_financial_data"
OUTPUT_DIR = DATA_DIR
CLEANING_MODE = "strict"


class FileIssue(RuntimeError):
    """Raised when a transcript PDF cannot be cleanly parsed."""



# --- Section from pipeline stage (cell 6) ---
def normalize_text(s):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', s)).strip()

FOOTER_RE = re.compile(r'^(?:Page\s+\d+(?:\s+of\s+\d+)?|\d+|©.*|Copyright\b.*|'
                       r'This document is being provided.*|Bloomberg\s+L\.?P\.?.*)$', re.I)

def preprocess_pdf(pdf_bytes):
    import pymupdf
    notes = []
    with pymupdf.open(stream=pdf_bytes, filetype='pdf') as doc:
        if doc.needs_pass:
            raise FileIssue('pdf: encrypted/password protected')
        if not len(doc):
            raise FileIssue('pdf: no pages')
        header = doc[0].get_text(sort=True)
        start = next((i for i in range(len(doc)) if re.search(
            r'\b(?:FINAL|INITIAL\s+DRAFT)\s+TRANSCRIPT\b', doc[i].get_text(), re.I)), None)
        if start is None:
            raise FileIssue('presentation_start: FINAL/INITIAL DRAFT TRANSCRIPT marker not found; scanned PDF may need OCR')
        header += '\n' + doc[start].get_text(sort=True)
        paragraphs = []
        for page in doc[start:]:
            blocks = [b for b in page.get_text('blocks', sort=True) if len(b) < 7 or b[6] == 0]
            if CLEANING_MODE == 'legacy':
                blocks = blocks[:-1]
            for b in blocks:
                if b[1] < 50:
                    continue
                text = normalize_text(b[4])
                if not text:
                    continue
                if CLEANING_MODE == 'conservative' and FOOTER_RE.fullmatch(text):
                    continue
                continuation = not text[0].isupper() if CLEANING_MODE == 'legacy' else text[0].islower()
                if continuation and paragraphs:
                    paragraphs[-1] += ' ' + text
                else:
                    paragraphs.append(text)
        if CLEANING_MODE == 'legacy':
            paragraphs = paragraphs[:-1]
            notes.append('legacy cleaning: positional header/footer removal can discard real content')
        if not paragraphs:
            raise FileIssue('pdf: no usable text after cleaning; OCR may be required')
        paragraphs.append('End of transcript.')
        return header, paragraphs, notes


# --- Section from pipeline stage (cell 8) ---
SECTORS = {re.sub(r'[^a-z]', '', s.lower()): s for s in [
    'Communications', 'Consumer Discretionary', 'Consumer Staples', 'Energy', 'Financials',
    'Healthcare', 'Industrials', 'IT', 'Materials', 'RealEstate', 'Utilities']}
SECTORS['communicationservices'] = 'Communications'
WORDS = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4}
PERIOD_PATTERNS = [
    re.compile(r'\bQ([1-4])\s*(?:FY\s*)?[\s,/-]*(20\d{2})\b', re.I),
    re.compile(r'\b(20\d{2})\s*(?:FY\s*)?[\s,/-]*Q([1-4])\b', re.I),
    re.compile(r'\b(first|second|third|fourth)\s+quarter\s+(?:of\s+)?(?:fiscal\s+)?(20\d{2})\b', re.I),
]

def header_periods(text):
    periods = set()
    for n, pattern in enumerate(PERIOD_PATTERNS):
        for m in pattern.finditer(text):
            a, b = m.groups()
            q, year = (int(b), int(a)) if n == 1 else (WORDS[a.lower()] if n == 2 else int(a), int(b))
            periods.add((year, f'Q{q}'))
    return periods

def normalize_ticker(value):
    if value is None or pd.isna(value):
        return None
    # Preserve punctuation: don't guess ticker changes or collapse share classes.
    value = str(value).strip().upper().split()
    return value[0] if value else None

def extract_metadata(file_path, header):
    name = PurePosixPath(file_path).name
    row = {'filepath': file_path, 'filename': name}
    m = re.match(r'^(\d{8})_(.+?)-_?Earnings_Call_', name, re.I)
    if m:
        row['company'] = m[2].replace('_', ' ').strip('- ')
        try:
            date = datetime.strptime(m[1], '%Y%m%d')
            row.update(call_date=date.date().isoformat(), call_year=date.year)
        except ValueError:
            pass
    for part in PurePosixPath(file_path).parts[:-1]:
        key = re.sub(r'[^a-z]', '', part.lower())
        local_folder = re.fullmatch(r'(20\d{2})-(20\d{2})_(.+)_PDFs', part, re.I)
        if local_folder and int(local_folder[2]) == int(local_folder[1]) + 1:
            row['collection_year'] = int(local_folder[1])
            key = re.sub(r'[^a-z]', '', local_folder[3].lower())
        if key in SECTORS:
            row['sector'] = SECTORS[key]
        m = re.search(r'Transcripts\s+\d{4}(20\d{2})', part)
        if m:
            row['collection_year'] = int(m[1])
    # Only title/header material before participant list or presentation.
    title = re.split(r'\b(?:Corporate Participants|Company Participants|Call Participants|'
                     r'Presentation|Prepared Remarks)\b', header, maxsplit=1, flags=re.I)[0]
    title = title[:2500]
    tickers = set(re.findall(r'\(([A-Z0-9][A-Z0-9./-]{0,14})\s+[A-Z]{1,4}(?:\s+Equity)?\)', title))
    if len(tickers) == 1:
        row['ticker'] = tickers.pop()
    elif len(tickers) > 1:
        row['metadata_issue'] = 'ticker: conflicting header tickers'
    periods = header_periods(title)
    if len(periods) == 1:
        row['year'], row['quarter'] = periods.pop()
        row['year_quarter'] = f'{row["year"]}{row["quarter"]}'
    elif len(periods) > 1:
        row['metadata_issue'] = (row.get('metadata_issue', '') + '; year/quarter: conflicting header periods').strip('; ')
    row['period_evidence'] = normalize_text(title)[:700]
    row['period_source'] = 'explicit transcript header' if row.get('year_quarter') else None
    return row


# --- Section from pipeline stage (cell 10) ---
PRESENTATION_RE = re.compile(r'^(?:Presentation|Prepared\s+Remarks)(?:\s*\{BIO\b[^}]*\})*\s*[:.]?$', re.I)
QA_RE = re.compile(r'^(?:Questions?\s*(?:and|&)\s*Answers?|Q\s*&\s*A)'
                   r'(?:\s+Session)?(?:\s*\{BIO\b[^}]*\})*\s*[:.]?$', re.I)
INLINE_QA_RE = re.compile(r'\(\s*Questions?\s*(?:and|&)\s*Answers?\s*\)(?:\s*\{BIO\b[^}]*\})*\s*$', re.I)
Q_TURN_RE = re.compile(r'^Q\s*-\s+\S')
INTERVIEW_QA_RE = re.compile(r'\bfor\s+(?:his|her|your)\s+first\s+question\b', re.I)
EPS_RE = re.compile(r'\b(?:EPS|(?:earnings|income|loss)\b(?:(?!\b(?:earnings|income|loss|EPS)\b)[^;!?]){0,95}?'
                    r'\bper\s+(?:(?:basic\s+and\s+|fully\s+)?(?:diluted|basic|common)\s+)?share)\b', re.I)
REVENUE_RE = re.compile(r'\b(?:revenues?|sales|turnover)\b', re.I)
NUMBER = r'[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
AMOUNT_RE = re.compile(r'(?:[$€£]\s*\(?\s*' + NUMBER + r'\)?(?:\s*(?:billion|million|thousand|bn|mm))?'
                       r'|\b' + NUMBER + r'\s*(?:billion|million|thousand|dollars?|cents?|euros?|pounds?)\b)', re.I)
PERCENT_RE = re.compile(NUMBER + r'\s*(?:%|percent\b)', re.I)
ACTUAL_RE = re.compile(r'\b(?:was|were|is|are|of|at|reported|generated|delivered|achieved|totaled|totalled|'
                       r'increased|decreased|grew|growth|declined|rose|fell|up|down|reached|came\s+in|produced|resulted|'
                       r'improved?|improvement|drove|led\s+to)\b', re.I)
BACKWARD_BENCHMARK_RE = re.compile(
    r'(?:in\s+line\s+with|consistent\s+with|ahead\s+of|better\s+than|above|below|within|'
    r'exceed(?:ed|ing)?|beat(?:ing)?|met|meeting|surpass(?:ed|ing)?|versus|vs\.?|compared\s+to|'
    r'at\s+(?:the\s+)?(?:high|top|low|upper|lower|mid\w*)\s+end\s+of)\s+'
    r'(?:the\s+|our\s+|prior\s+|previous\s+|street\s+|consensus\s+|analyst\s+)?'
    r'(?:(?:high|top|low|upper|lower)\s+end\s+of\s+(?:the\s+|our\s+)?)?'
    r'(?:guidance(?:\s+range)?|expectations?|targets?|outlooks?|estimates?|forecasts?)'
    r'(?:\s+(?:and|with)\s+(?:the\s+|our\s+)?(?:guidance(?:\s+range)?|expectations?|targets?|outlooks?|estimates?|forecasts?))?'
    r'|\bguidance\s+(?:of\s+[^,.]{1,50}?\s+)?(?:that\s+)?(?:we\s+)?(?:provided|gave|issued|set)\s+(?:last|earlier|previous)\w*'
    r'|\bexpectations\s+(?:we\s+)?(?:set|provided|had)', re.I)
GUIDANCE_RE = re.compile(r'\b(?:expect\w*|anticipat\w*|forecast\w*|guidance|outlook|project\w*|'
                         r'target\w*|will|would|could|should|next\s+quarter)\b', re.I)
ANNUAL_RE = re.compile(r'\b(?:full[ -]year|fiscal\s+year|year[ -]to[ -]date|annual(?:ly)?|'
                       r'fiscal\s+\x27?(?:20)?\d{2}|(?:for|in|during)\s+(?:the\s+)?(?:full\s+)?(?:year|20\d{2})\b|'
                       r'this\s+past\s+year|(?:first|second)\s+half|(?:first\s+)?(?:six|nine|twelve)\s+months|'
                       r'(?:another|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th))\s+(?:consecutive\s+)?year\s+of)\b'
                       r'|(?<!quarter\s)(?<!Q1\s)(?<!Q2\s)(?<!Q3\s)(?<!Q4\s)\b20\d{2}\s+(?:results|performance)\b', re.I)
QUARTER_RE = re.compile(r'\b(?:(?:first|second|third|fourth)\s+quarter|quarter(?:ly)?|Q[1-4]|three\s+months)\b', re.I)
PRIOR_RE = re.compile(r'\b(?:last\s+year|prior[ -](?:year|quarter|period)|previous\s+(?:year|quarter|period)|'
                      r'year[ -]ago|a\s+year\s+(?:ago|earlier))\b', re.I)
INLINE_PRIOR_COMP_RE = re.compile(
    r'(?:(?:as\s+)?compared\s+(?:to|with)|versus|vs\.?|consistent\s+with)\s+'
    r'(?:the\s+)?(?:prior|last|previous|same|comparable)\s+(?:year|quarter|period)\b'
    r'(?!\s*(?:of|\x27s|figure\s+of|level\s+of)?\s*[$€£(-]?\d)', re.I)
SEGMENT_RE = re.compile(r'\b(?:segment|division|business\s+unit|same[ -]store|comparable[ -]store)\b', re.I)
SUBCOMPONENT_REV_RE = re.compile(
    r'\b(?:ad|advertising|mobile|subscriptions?|affiliate|retransmission|political|equipment|services?|'
    r'voice|data|transport|broadband|iot|wireless|wireline|cable|broadcast|publishing|studio|parks|'
    r'theatrical|box\s+office|licensing|content|circulation|digital|print|direct|e-commerce|self-serve|'
    r'enterprise|commercial|residential|business\s+services|wholesale|retail|international|domestic|'
    r'u\.s\.|uk|regional|segments?|divisions?|channels?|categor(?:y|ies)|products?|hardware|software|'
    r'cloud|streaming|recorded\s+music|aftermarket|legacy|other|non-advertising|global\s+sales|'
    r'library|royalt(?:y|ies)|transactions?|commissions?|fees?|'
    r'consumer|lodging|internet|pay-per-view|video|home\s+sales|gross)\b', re.I)
EXPLICIT_TOTAL_REV_RE = re.compile(
    r'\b(?:total|consolidated|consolidating|company(?:\x27s)?)\s+'
    r'(?:(?:reported|company|consolidated|net|gaap|non-gaap|operating|first|second|third|fourth|q[1-4])\s+){0,3}'
    r'(?:revenues?|sales|turnover)\b', re.I)
REV_NON_METRIC_RE = re.compile(
    r'\b(?:cost\s+of\s+(?:revenues?|sales)|percent(?:age)?\s+of\s+(?:total\s+)?(?:revenues?|sales)|'
    r'every\s+(?:net\s+)?revenue\s+dollar|revenue\s+dollar|sales\s+volume|sales\s+force|sales\s+team|'
    r'day\s+sales\s+outstanding|run[- ]rate\s+(?:[\w-]+\s+){0,2}(?:revenues?|sales)|'
    r'revenue\s+days?|adjustment\s+to\s+revenue|revenue\s+recognition|revenue\s+sources?|'
    r'revenue\s+categories|revenue\s+trends?|average\s+revenue\s+per\s+\w+|pending\s+home\s+sales|deferred\s+(?:revenues?|sales))\b|'
    r'%\s+of\s+(?:our\s+|total\s+)?(?:[\w-]+\s+){0,2}(?:revenues?|sales)\b|'
    r'(?:margin|ebitda|ebita|oibda|income|profit)\s+(?:on|as\s+a\s+percent(?:age)?\s+of)\s+(?:net\s+|total\s+)?(?:revenues?|sales)\b|'
    r'\bdeferral\s+of\s+[^,.]{0,25}?(?:revenues?|sales)\b|'
    r'\b(?:leads|conversion\s+rate)[^,.]{0,25}?\bof\s+sales\b', re.I)
EPS_NON_METRIC_RE = re.compile(
    r'(?:impact|effect|headwind|tailwind|benefit|drag|hit|charge|dilution|accretion|reduction|increase)\s+'
    r'(?:to|on|of)\s+(?:\w+\s+){0,2}(?:EPS|earnings\s+per\s+share)|'
    r'(?:impacted|affected|benefited|reduced|hurt|helped)\s+(?:\w+\s+){0,4}(?:EPS|earnings\s+per\s+share)|'
    r'\bEPS\s+(?:impact|headwind|benefit|dilution|accretion|growth\s+rate\s+by)\b|'
    r'\bper\s+share\s+(?:dividend|distribution|repurchase|buyback|consideration|offer|price|cash)\b', re.I)
FFO_RE = re.compile(r'\b(?:FFO|AFFO|funds\s+from\s+operations|cash\s+flow)\b', re.I)
COMP_SPLIT_RE = re.compile(
    r'\b(?:versus|vs\.?|as\s+compared\s+(?:to|with)|in\s+comparison\s+(?:to|with)|comparison\s+(?:to|with)|'
    r'compared\s+(?:to|with)|compares\s+(?:to|with)|'
    r'(?:higher|lower|better|worse|above|below|up|down|more|less)\s+than|'
    r'(?:decrease|decline|drop|reduction|increase|growth|up|down)\s+from\b|'
    r'from\s+(?=(?:[$€£(-]|\d|a\s+year\s+(?:ago|earlier)|last\s+year|(?:the\s+)?(?:(?:prior|last|previous|same|comparable)\b|Q[1-4]\b|(?:first|second|third|fourth)\s+quarter\b|20\d{2}\b)))|'
    r'(?:over|to|against)\s+(?=(?:a\s+year\s+(?:ago|earlier)|last\s+year|(?:the\s+)?(?:(?:prior|last|previous|same|comparable)\b|Q[1-4]\b|(?:first|second|third|fourth)\s+quarter\b|20\d{2}\b))))'
    r'|,\s*excluding\s+(?:the\s+)?(?:impact|effect|benefit)\b', re.I)
CLAUSE_STOP_RE = re.compile(
    r'(?:,?\s+(?:and|while|as|driven\s+by|offset\s+by)|,\s+with)\s+'
    r'(?!(?:up|down|grew|growing|declin\w*|increas\w*|decreas\w*|rose|fell|or|to|reaching|'
    r'over|year-over-year|yoy|on\s+a)\b)|'
    r';|\b(?:EBITDA|OIBDA|operating\s+income|operating\s+profit|net\s+income|net\s+loss|'
    r'free\s+cash\s+flow|expenses?|margin)\b', re.I)
BEFORE_TAIL_RE = re.compile(
    r'\s*(?:'
    r'(?:(?:(?:year-over-year|yoy|sequential|annualized)\s+)?(?:increase|improvement|growth|decline|decrease|drop|rise|gain|reduction)\s+(?:in|of)\s+|(?:in|of|for|to)\s+)(?:[\w-]+\s+){0,3}'
    r'|(?:(?:total|net|reported|adjusted|non-gaap|gaap|consolidated|diluted|basic|quarterly|record|higher|lower)\s+){0,2}'
    r')', re.I)
SEGMENT_CLAUSE_PREFIX_RE = re.compile(
    r'^(?:(?i:In|At|Within|For|On))\s+(?:(?i:the|our)\s+)?'
    r'(?!(?i:Q[1-4]\b|(?:first|second|third|fourth)\s+quarter\b|GAAP\b|non-GAAP\b|adjusted\b|consolidated\b|constant\b|reported\b|this\s+quarter\b|period\b|quarter\b|company\b|whole\b|total\b))'
    r'(?:[A-Z][\w&.\x27-]*(?:\s+(?:and\s+)?[A-Z][\w&.\x27-]*){0,3}'
    r'|(?i:[\w-]+\s+(?:side(?:\s+of\s+(?:the\s+)?business)?|channel|market|region|geography|unit|portfolio|platform|franchise)))'
    r'\s*,')


def get_presentation(paragraphs):
    starts = [i for i, p in enumerate(paragraphs) if PRESENTATION_RE.fullmatch(p)]
    start_index = starts[0] if len(starts) == 1 else None
    first = start_index + 1 if start_index is not None else 0
    end = next((i for i in range(first, len(paragraphs)) if QA_RE.fullmatch(paragraphs[i])), None)
    if end is None:
        end = next((i + 1 for i in range(first, len(paragraphs)) if INLINE_QA_RE.search(paragraphs[i])), None)
    if end is None:
        end = next((i for i in range(first, len(paragraphs)) if Q_TURN_RE.search(paragraphs[i])), None)
    if end is None:
        end = next((i + 1 for i in range(first, len(paragraphs)) if INTERVIEW_QA_RE.search(paragraphs[i])), None)
    issues = []
    if start_index is None:
        issues.append('Presentation start not found' if not starts else 'Presentation start ambiguous')
    if end is None or end == 0:
        end = None
        issues.append('Presentation end not found')
    elif end == first:
        issues.append('Presentation body is empty')
    return (start_index + 1 if start_index is not None else None), end, ' | '.join(issues) or None


WORD_RE = re.compile(r'\S+')
SENTENCE_BREAK_RE = re.compile(
    r'(?<=[!?;])\s+|'
    r'(?<!U\.S)(?<!U\.K)(?<!Mr)(?<!Ms)(?<!Mrs)(?<!Dr)(?<!St)(?<!Inc)(?<!Corp)(?<!Co)(?<!Ltd)(?<!vs)(?<!approx)(?<!No)(?<=[.])\s+(?=[A-Z])'
)


def word_spans(text):
    """Whitespace tokens containing a letter or digit; standalone punctuation is ignored."""
    return [m for m in WORD_RE.finditer(text) if any(c.isalnum() for c in m.group())]


def sentence_spans(text):
    """Yield sentence text and its original character offset without losing offsets."""
    start = 0
    for boundary in SENTENCE_BREAK_RE.finditer(text):
        yield start, text[start:boundary.start()]
        start = boundary.end()
    yield start, text[start:]


def split_relative_clauses(sentence):
    """Split ', which produced/resulted...' so prior comparisons don't mask a subsequent result clause."""
    parts = []
    start = 0
    for m in re.finditer(r',\s+(?=which\s+(?:produced|resulted|yielded|translated|equated|is|was|represents)\b)', sentence, re.I):
        parts.append((start, sentence[start:m.start()]))
        start = m.end()
    parts.append((start, sentence[start:]))
    return parts


def get_announcement(paragraphs, start, end, metric, year_quarter, amount_only=False):
    def before_linked_num(text, pat):
        matches = list(pat.finditer(text))
        if not matches:
            return None
        m = matches[-1]
        return m if BEFORE_TAIL_RE.fullmatch(text[m.end():]) else None

    term = EPS_RE if metric == 'eps' else REVENUE_RE
    other_metric = REVENUE_RE if metric == 'eps' else EPS_RE
    candidates = []
    counts = [len(word_spans(p)) for p in paragraphs]
    total_words = sum(counts[start:end])  # exclude Presentation and Q&A headings
    if total_words == 0:
        return {}
    segment_speaker_context = None
    handoff_pending = False
    speaker_topics = {}
    for idx in range(start, end):  # exclude heading, include final presentation paragraph
        para = paragraphs[idx]
        if len(para.split()) <= 5 and '{BIO' not in para:
            if handoff_pending:
                handoff_pending = False
            else:
                # Reset speaker-level segment context on subsequent speaker labels.
                segment_speaker_context = None
        for spk, topic in re.findall(
                r'\b([A-Z][a-z]+),?\s+(?:who\s+)?will\s+'
                r'(?:talk|speak|discuss|cover|review|follow\s+with|walk\s+(?:you\s+)?through|update(?:\s+you)?\s+on)'
                r'(?:\s+(?:about|on|our|the|an|a))?\s+(?!Q[1-4]\b|Financial\b|Results\b|First\b|Second\b|Third\b|Fourth\b)([A-Z][\w&-]+)', para):
            speaker_topics[spk] = topic
        m_handoff = re.search(
            r'(?i:turn\s+(?:it|the\s+call)\s+over\s+to\s+([A-Z]\w+)[^.]{0,60}?'
            r'(?:talk|speak|discuss|cover|review|walk\s+(?:you\s+)?through|update(?:\s+you)?\s+on)'
            r'\s+(?:about\s+|on\s+|our\s+|the\s+)?)(?!Q[1-4]\b|Financial\b|Results\b|First\b|Second\b|Third\b|Fourth\b)([A-Z][\w&-]+)', para)
        if m_handoff:
            segment_speaker_context = m_handoff.group(2)
            handoff_pending = True
        else:
            m_turn = re.search(r'turn\s+(?:it|the\s+call)\s+over\s+to\s+([A-Z]\w+)\b', para, re.I)
            if m_turn and m_turn.group(1) in speaker_topics:
                segment_speaker_context = speaker_topics[m_turn.group(1)]
                handoff_pending = True
        para_period_mode = None
        for sentence_offset, sentence in sentence_spans(para):
            has_annual = bool(ANNUAL_RE.search(sentence))
            has_quarter = bool(QUARTER_RE.search(sentence))
            if has_annual and not has_quarter:
                if (not GUIDANCE_RE.search(BACKWARD_BENCHMARK_RE.sub(' ', sentence))
                        and re.search(r'\b(?:revenues?|sales|turnover|earnings|income|loss|EPS|results|performance)\b', sentence, re.I)):
                    para_period_mode = 'annual'
                continue
            if has_quarter:
                para_period_mode = 'quarter'
            elif para_period_mode == 'annual':
                continue
            if not term.search(sentence):
                continue
            for clause_offset, clause in split_relative_clauses(sentence):
                if not term.search(clause) or not ACTUAL_RE.search(clause):
                    continue
                guidance_check = BACKWARD_BENCHMARK_RE.sub(' ', clause)
                if GUIDANCE_RE.search(guidance_check):
                    continue
                # Preserve character offsets while ignoring inline prior-period comparison phrases before numbers.
                clause_masked = INLINE_PRIOR_COMP_RE.sub(lambda m: ' ' * len(m.group()), clause)
                # Comparison after 'versus/compared to/from ...' does not invalidate a current result.
                lead = COMP_SPLIT_RE.split(clause_masked, maxsplit=1)[0]
                if PRIOR_RE.search(lead):
                    continue
                periods = header_periods(lead)
                if periods and any(f'{y}{q}' != year_quarter for y, q in periods):
                    continue
                quarter_mentions = re.findall(r'\bQ([1-4])\b', lead, re.I)
                word_quarters = re.findall(r'\b(first|second|third|fourth)\s+quarter\b', lead, re.I)
                if year_quarter and any(f'Q{q}' != year_quarter[-2:] for q in quarter_mentions):
                    continue
                if year_quarter and any(f'Q{WORDS[q.lower()]}' != year_quarter[-2:] for q in word_quarters):
                    continue
                # Strip trailing annual clause in mixed annual+quarterly sentences before matching.
                if has_annual and has_quarter:
                    lead_q = re.sub(r',?\s+and\s+[^;]{0,60}?\bfor\s+the\s+(?:full\s+)?year\b.*', '', lead, flags=re.I)
                else:
                    lead_q = lead
                for match in term.finditer(lead_q):
                    inside = match.group()
                    pre_ctx = lead_q[max(0, match.start() - 55):match.start()]
                    local_pre = re.split(r'[,;]|\band\b|\bbut\b|\bwhile\b|\bthat\b', pre_ctx, flags=re.I)[-1]
                    if has_annual and has_quarter:
                        if ANNUAL_RE.search(local_pre) and not QUARTER_RE.search(local_pre):
                            continue
                        if re.match(r'\s+(?:for|in)\s+(?:the\s+)?(?:full[ -]year|fiscal\s+year|year|20\d{2})\b'
                                    r'(?!\s+and\s+(?:Q[1-4]|(?:first|second|third|fourth)\s+quarter)\b)',
                                    lead_q[match.end():match.end() + 45], re.I):
                            continue
                    if metric == 'eps':
                        local_eps_win = lead_q[max(0, match.start() - 40):min(len(lead_q), match.end() + 45)]
                        if FFO_RE.search(local_eps_win) or EPS_NON_METRIC_RE.search(local_eps_win):
                            continue
                    else:
                        local_rev_ctx = local_pre + inside
                        local_rev_win = local_rev_ctx + lead_q[match.end():min(len(lead_q), match.end() + 45)]
                        if REV_NON_METRIC_RE.search(local_rev_win) or re.search(r'\b[\w-]+\s+channel\s+which\s+represents\b', clause, re.I):
                            continue
                        is_explicit_total = (bool(EXPLICIT_TOTAL_REV_RE.search(local_rev_ctx))
                                             and not SUBCOMPONENT_REV_RE.search(local_rev_ctx)
                                             and not SEGMENT_RE.search(local_rev_ctx))
                        if not is_explicit_total:
                            if SUBCOMPONENT_REV_RE.search(local_pre) or SEGMENT_RE.search(local_rev_win) or SEGMENT_RE.search(pre_ctx):
                                continue
                            if SEGMENT_CLAUSE_PREFIX_RE.search(clause):
                                continue
                            if re.match(r'^(?!(?:We|It|They|I|Our|GAAP)\b)[A-Z]{2,5}\s+(?:achieved|delivered|generated|reported|posted|recorded|saw|had)\b', clause):
                                continue
                            if re.search(r'^\s+(?:(?:growth|increase|decline|decrease|drop)\s+)?(?:from|in|of|at|for|through)\s+(?:our\s+)?(?:[A-Z][\w-]+|self-serve|direct|ad|advertising|subscription|affiliate)\b', lead_q[match.end():match.end() + 50]):
                                continue
                            if re.search(r'\borganic\s+(?:net\s+)?(?:revenues?|sales|growth)\b', local_rev_win, re.I):
                                continue
                            if re.search(r'\b(?:(?!(?:GAAP|Q[1-4])\b)[A-Z][A-Z0-9]{1,5}|Cable|Print|Direct|Broadband|Circulation|Licensing)\s+$', local_pre):
                                continue
                            if segment_speaker_context and re.search(r'\b' + re.escape(segment_speaker_context) + r'\b', para, re.I):
                                continue
                    after_raw = other_metric.split(lead_q[match.end():match.end() + 140], maxsplit=1)[0]
                    after = CLAUSE_STOP_RE.split(after_raw, maxsplit=1)[0]
                    before_raw = lead_q[max(0, match.start() - 45):match.start()]
                    if other_metric.search(before_raw):
                        before = ''
                    else:
                        before = re.split(r'[,;]|\band\b|\bwith\b|\bwhile\b', before_raw, flags=re.I)[-1]
                    if metric == 'eps':
                        # Prefer per-share amount over preceding net-income total when both appear.
                        per_share_m = re.search(r'(' + AMOUNT_RE.pattern + r')\s*(?:per\s+(?:(?:basic\s+and\s+|fully\s+)?(?:diluted|basic|common)\s+)?share)\b', inside + after, re.I)
                        amount = per_share_m or AMOUNT_RE.search(inside) or AMOUNT_RE.search(after) or before_linked_num(before, AMOUNT_RE)
                    else:
                        amount = AMOUNT_RE.search(inside) or AMOUNT_RE.search(after) or before_linked_num(before, AMOUNT_RE)
                    change = PERCENT_RE.search(inside) or PERCENT_RE.search(after) or before_linked_num(before, PERCENT_RE)
                    if not amount and (amount_only or not change):
                        continue
                    if metric == 'revenue' and not is_explicit_total and re.search(r'\b(?:constant[ -]currency|currency[ -]neutral)\b', after_raw + local_pre, re.I) and not amount and not re.search(r'\breported\b|\bU\.S\.\s+dollars\b', clause, re.I):
                        # Allow consolidated constant-currency growth only if no reported amount and clearly company-wide.
                        if not has_quarter:
                            continue
                    basis = ('adjusted' if re.search(r'\b(?:adjusted|non[ -]GAAP)\b', clause, re.I)
                             else 'GAAP' if re.search(r'\bGAAP\b', clause) else 'unspecified')
                    # Anchor at the first word of the matched metric phrase (EPS/earnings/revenue/etc.).
                    char_offset = sentence_offset + clause_offset + match.start()
                    spans = word_spans(para)
                    in_paragraph = sum(m.end() <= char_offset for m in spans)
                    words_before = sum(counts[start:idx]) + in_paragraph
                    evidence_match = amount or change
                    if metric == 'eps' and amount and per_share_m is amount:
                        evidence_offset = match.start() + amount.start(1)
                        evidence_text = amount.group(1)
                    elif evidence_match.string is inside:
                        evidence_offset = match.start() + evidence_match.start()
                        evidence_text = evidence_match.group()
                    elif evidence_match.string is after:
                        evidence_offset = match.end() + evidence_match.start()
                        evidence_text = evidence_match.group()
                    else:
                        evidence_offset = match.start() - len(before) + evidence_match.start()
                        evidence_text = evidence_match.group()
                    first_digit = re.search(r'\d', evidence_text)
                    number_offset = sentence_offset + clause_offset + evidence_offset + (
                        first_digit.start() if first_digit else 0)
                    numeric_word = 1 + sum(counts[:idx]) + sum(w.end() <= number_offset for w in spans)
                    candidates.append({'location': words_before + 1,
                                       'paragraph_location': idx + 1,
                                       'transcript_word_location': sum(counts[:idx]) + in_paragraph + 1,
                                       'relative_location': words_before / total_words,
                                       'location_percent': 100 * words_before / total_words,
                                       'evidence': sentence[:1500],
                                       'numeric_evidence': evidence_text, 'numeric_transcript_word_location': numeric_word,
                                       'basis': basis,
                                       'segment_section': bool(metric == 'revenue' and segment_speaker_context and not is_explicit_total)})
                    break
    if not candidates:
        return {}
    if any(not c.get('segment_section') for c in candidates):
        candidates = [c for c in candidates if not c.get('segment_section')]
    result = {k: v for k, v in candidates[0].items() if k != 'segment_section'}
    result['candidate_count'] = len(candidates)
    return result


def get_eps_location(paragraphs, start, end, year_quarter):
    return get_announcement(paragraphs, start, end, 'eps', year_quarter)


def get_revenue_location(paragraphs, start, end, year_quarter):
    return get_announcement(paragraphs, start, end, 'revenue', year_quarter)


def announcement_regex(paragraphs, start, end, year_quarter):
    """Return per-metric hits from the existing announcement rules."""
    return {metric: get_announcement(paragraphs, start, end, metric, year_quarter)
            for metric in ('eps', 'revenue')}


def announcement_regex_amount_only(paragraphs, start, end, year_quarter):
    """Use the same rules and require a monetary amount instead of a growth rate alone."""
    return {metric: get_announcement(paragraphs, start, end, metric, year_quarter, amount_only=True)
            for metric in ('eps', 'revenue')}


LOCATION_METHODS = {'regex': announcement_regex, 'regex_amount_only': announcement_regex_amount_only}

from decimal import Decimal, ROUND_HALF_UP

NUMBER_RE = re.compile(
    r'(?<![\w.,$€/£%+\-−])(?P<open>\()?\s*(?P<sign>[+\-−])?\s*'
    r'(?P<currency>[$€£])?\s*(?P<inner_sign>[\-−])?\s*'
    r'(?P<number>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)'
    r'(?!\d|[.,]\d)(?:\s*(?P<scale>billion|million|thousand|bn|mm|[bmk])\b)?'
    r'(?!\w)(?P<cents>\s*cents?\b|\s*¢)?(?P<close>\s*\))?', re.I)
NUMBER_SCALES = {'billion': 10**9, 'bn': 10**9, 'b': 10**9,
                 'million': 10**6, 'mm': 10**6, 'm': 10**6,
                 'thousand': 1000, 'k': 1000}


def find_reported_number(paragraphs, start, end, metric, actual):
    """Prefer exact values; return (paragraph, offset, match type) or None."""
    if is_missing(actual):
        return None
    wanted = Decimal(str(actual))
    if not wanted.is_finite():
        return None
    rounded_hit = None
    percent_limit = abs(wanted) * Decimal('0.01')
    limit = max(Decimal('0.01'), percent_limit) if metric == 'eps' else percent_limit
    for index in range(start, end):
        text = paragraphs[index]
        for match in NUMBER_RE.finditer(text):
            if re.match(r'\s*(?:%|percent\b|[–—/-]\s*\d)', text[match.end():], re.I):
                continue
            number = Decimal(match['number'].replace(',', ''))
            precision = Decimal(1).scaleb(number.as_tuple().exponent)
            scale = match['scale']
            if metric == 'eps' and (scale or (not match['currency'] and not match['cents']
                    and not re.search(r'\b(?:EPS|earnings|loss|income|per share)\b',
                                      text[max(0, match.start()-65):match.end()+45], re.I))):
                continue
            if metric == 'revenue' and (match['cents'] or (not scale and not match['currency']
                    and abs(number) < 1000)):
                continue
            if scale:
                multiplier = NUMBER_SCALES[scale.lower()]
                number *= multiplier
                precision *= multiplier
            if match['cents']:
                number /= 100
                precision /= 100
            loss = re.search(r'\bloss\s+(?:(?:per\s+(?:diluted\s+)?share\s+)?(?:of|was|were|at)\s+)?$',
                             text[max(0, match.start()-45):match.start()].rstrip() + ' ', re.I)
            if (match['sign'] in ('-', '−') or match['inner_sign']
                    or (match['open'] and match['close']) or (wanted < 0 and metric == 'eps' and loss)):
                number = -number
            if number == wanted:
                return index + 1, match.start('number'), 'Exact'
            difference = abs(number - wanted)
            same_sign = number.is_zero() or number * wanted > 0 or (metric == 'eps' and wanted.is_zero())
            if not same_sign or difference > limit:
                continue
            display_rounded = (wanted / precision).to_integral_value(rounding=ROUND_HALF_UP) * precision
            # EPS returns the first qualifying mention in document order.
            if metric == 'eps':
                kind = 'Display-rounded' if display_rounded == number else 'Within EPS tolerance'
                return index + 1, match.start('number'), kind
            if rounded_hit is None and display_rounded == number:
                rounded_hit = (index + 1, match.start('number'), 'Display-rounded')
    return rounded_hit


def location_values(paragraphs, start, end, paragraph, transcript_word):
    """Convert the anchor to whole-transcript positions and presentation percentages."""
    counts = [len(word_spans(text)) for text in paragraphs]
    words_before_body = sum(counts[:start])
    return (transcript_word, paragraph,
            100 * (transcript_word - 1 - words_before_body) / sum(counts[start:end]),
            100 * (paragraph - start - 1) / (end - start))


# --- Section from pipeline stage (cell 12) ---
BASE_COLUMNS = {
    'filename': 'Original Filename', 'filepath': 'PDF Filepath', 'txt_filepath': 'TXT Filepath',
    'year': 'Year', 'quarter': 'Quarter', 'sector': 'Sector', 'company': 'Company', 'ticker': 'Company Ticker',
    'EPS Reported': 'Actual EPS', 'EPS Estimated': 'Expected EPS', 'EPS Surprise': 'EPS Surprise',
    'Revenue Reported': 'Actual Revenue', 'Revenue Estimated': 'Expected Revenue',
    'Revenue Surprise': 'Revenue Surprise',
    'presentation_start_word': 'Presentation Start (word count)',
    'presentation_start': 'Presentation Start (paragraph count)',
    'presentation_end_word': 'Presentation End (word count)',
    'presentation_end': 'Presentation End (paragraph count)',
}
LOCATION_LABELS = ('total word count', 'total paragraph count',
                   'relative word count (%)', 'relative paragraph count (%)')


RANGE_NOTE = 'after presentation heading through presentation end; missing start/end uses document start/end'

def output_columns():
    columns = BASE_COLUMNS.copy()
    for metric in ('EPS', 'Revenue'):
        prefix = f'bloomberg_{metric.lower()}'
        rule = 'exact or within $0.01 or 1%' if metric == 'EPS' else 'exact or display-rounded within 1%'
        for i, unit in enumerate(LOCATION_LABELS):
            basis = f'; {RANGE_NOTE}' if i >= 2 else ''
            columns[f'{prefix}_{i}'] = f'Bloomberg actual {metric} location ({unit}; {rule}{basis})'
        columns[f'{prefix}_match'] = f'Bloomberg actual {metric} match type ({rule})'
    return columns


def process_document(file_path, bloomberg_index):
    file_path = str(file_path)
    row = extract_metadata(file_path, '')
    try:
        if SOURCE == 'local':
            path = Path(file_path)
            if path.stat().st_size > MAX_PDF_MB * 1024**2:
                raise FileIssue(f'PDF exceeds {MAX_PDF_MB} MB limit')
            data = path.read_bytes()
        else:
            data = get_document_from_sharepoint(file_path)
        row['pdf_sha256'] = hashlib.sha256(data).hexdigest()
        header, paragraphs, _ = preprocess_pdf(data)
    except AuthError:
        raise
    except Exception as error:
        row['processing_error'] = f'PDF read or preprocessing failed: {error}'
        return row

    text = '\n'.join(paragraphs)
    row['text_sha256'] = hashlib.sha256(text.encode()).hexdigest()
    if SAVE_CLEANED_TXT:
        text_dir = TXT_DIR
        path_id = hashlib.sha256(file_path.encode()).hexdigest()[:16]
        txt_path = text_dir / path_id / Path(file_path).with_suffix('.txt').name
        txt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = txt_path.with_suffix('.tmp')
        tmp.write_text(text, encoding='utf-8')
        os.replace(tmp, txt_path)
        row['txt_filepath'] = str(txt_path.resolve())
    row.update(extract_metadata(file_path, header))
    key = transcript_key(row)
    candidates = bloomberg_index.get(key, []) if all(key) else []
    if not all(key):
        row['match_issue'] = 'Transcript has missing or ambiguous ticker/year-quarter'
    elif not candidates:
        row['match_issue'] = 'no bloomberg row found'
    elif len(candidates) != 1:
        row['match_issue'] = 'Bloomberg has conflicting rows for this ticker/year-quarter'
    else:
        financial = candidates[0]
        row.update({col: financial[col] for col in FINANCIAL_FIELDS})
        row['financial_issue'] = financial.get('financial_issue')

    if paragraphs and paragraphs[-1] == 'End of transcript.':
        paragraphs = paragraphs[:-1]
    start, end, issue = get_presentation(paragraphs)
    row.update(presentation_start=start, presentation_end=end, boundary_issue=issue)
    if start is not None:
        row['presentation_start_word'] = 1 + sum(len(word_spans(p)) for p in paragraphs[:start-1])
    if end is not None:
        row['presentation_end_word'] = sum(len(word_spans(p)) for p in paragraphs[:end])
    left, right = start if start is not None else 0, end if end is not None else len(paragraphs)
    reference = None
    if start is None or end is None:
        reference = ('Presentation start' if start is not None else 'Document start') + ' to ' + (
            'presentation end' if end is not None else 'document end')
    row['location_reference'] = reference or 'Presentation body'
    if not any(word_spans(p) for p in paragraphs[left:right]):
        row['processing_error'] = 'Search range contains no countable words'
        return row

    def save_location(prefix, paragraph, word):
        values = location_values(paragraphs, left, right, paragraph, word)
        row.update({f'{prefix}_{i}': value for i, value in enumerate(values)})

    for metric in ('EPS', 'Revenue'):
        actual = row.get(metric + ' Reported')
        prefix = f'bloomberg_{metric.lower()}'
        if is_missing(actual) or not Decimal(str(actual)).is_finite():
            continue
        hit = find_reported_number(paragraphs, left, right, metric.lower(), actual)
        if not hit:
            row[f'{prefix}_match'] = 'Reported number not found'
            continue
        paragraph, offset, match_type = hit
        absolute_word = (1 + sum(len(word_spans(p)) for p in paragraphs[:paragraph-1])
                         + sum(w.end() <= offset for w in word_spans(paragraphs[paragraph-1])))
        save_location(prefix, paragraph, absolute_word)
        row[f'{prefix}_match'] = match_type

    return row


# --- Section from pipeline stage (cell 14) ---
def is_missing(value):
    return value is None or (isinstance(value, str) and not value.strip()) or bool(pd.isna(value))


def removal_reason(row):
    reasons = []
    if row.get('processing_error'):
        reasons.append(row['processing_error'])
    if row.get('metadata_issue'):
        reasons.append(row['metadata_issue'])
    missing = [c for c in ('filename', 'company', 'ticker', 'year_quarter', 'sector', 'presentation_start', 'presentation_end') if is_missing(row.get(c))]
    if missing:
        reasons.append('missing cells: ' + ', '.join(missing))
    return '; '.join(reasons)


def split_complete_and_removed(rows):
    rows = [dict(r) for r in rows]
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, row in enumerate(rows):
        keys = [(name, row.get(name)) for name in ['pdf_sha256', 'text_sha256'] if row.get(name)]
        if row.get('company') and row.get('call_date'):
            company = re.sub(r'[^a-z0-9]', '', row['company'].casefold())
            keys.append(('company_call_date', (company, row['call_date'])))
        for key in keys:
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    groups = {}
    for i in range(len(rows)):
        groups.setdefault(find(i), []).append(i)
    duplicate_of = {}
    for group in groups.values():
        winner = min(group, key=lambda i: (bool(removal_reason(rows[i])),
                       'INITIAL' in rows[i]['filename'].upper(), rows[i]['filepath']))
        for i in group:
            if i != winner:
                duplicate_of[i] = rows[winner]['filepath']
    good, bad = [], []
    for i, row in enumerate(rows):
        reason = removal_reason(row)
        if i in duplicate_of:
            reason = f'duplicate: retained representative {duplicate_of[i]}' + ('; ' + reason if reason else '')
        if reason:
            bad.append({**row, 'removal_reason': reason})
        else:
            good.append(row)
    return good, bad


def write_excel(path, sheets):
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.xlsx')
    workbook = Workbook(write_only=True)
    try:
        for name, df in sheets.items():
            if len(df) > 1048575:
                raise ValueError('Excel row limit exceeded; split the run')
            sheet = workbook.create_sheet(name)
            sheet.freeze_panes = 'A2'
            sheet.auto_filter.ref = f'A1:{get_column_letter(len(df.columns))}{len(df) + 1}'
            headers = []
            for index, label in enumerate(df.columns, 1):
                column = get_column_letter(index)
                sheet.column_dimensions[column].width = min(48, max(15, len(label) + 2))
                cell = WriteOnlyCell(sheet, value=label)
                cell.font = Font(bold=True, color='FFFFFF')
                cell.fill = PatternFill('solid', fgColor='24476A')
                headers.append(cell)
            sheet.append(headers)
            for row in df.itertuples(index=False, name=None):
                values = []
                for value in row:
                    if is_missing(value):
                        values.append(None)
                    elif isinstance(value, str):
                        cell = WriteOnlyCell(sheet, value=value)
                        cell.data_type = 's'
                        values.append(cell)
                    else:
                        values.append(value)
                sheet.append(values)
        workbook.save(tmp)
        os.replace(tmp, path)
    finally:
        workbook.close()
        if tmp.exists():
            tmp.unlink()
def save_count_sheet(path, title, counts, *, replace=False):
    """Preserve previous run sheets and serialize concurrent updates on macOS/Linux."""
    import fcntl
    import tempfile
    from openpyxl import Workbook, load_workbook
    from openpyxl.utils import get_column_letter

    path = Path(path)
    with path.with_name('.' + path.stem + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        book = load_workbook(path) if path.exists() else Workbook()
        if not path.exists():
            book.remove(book.active)
        try:
            if replace and title in book.sheetnames:
                del book[title]
            elif title in book.sheetnames:
                sequence = 2
                while f'{title[:27]}_{sequence}' in book.sheetnames:
                    sequence += 1
                title = f'{title[:27]}_{sequence}'
            sheet = book.create_sheet(title, 0 if replace else None)
            sheet.append(list(counts.columns))
            for row in counts.itertuples(index=False, name=None):
                sheet.append(row)
            sheet.auto_filter.ref = sheet.dimensions
            sheet.freeze_panes = 'D2'
            for i, column in enumerate(counts.columns, 1):
                sheet.column_dimensions[get_column_letter(i)].width = min(58, max(14, len(column) + 2))
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.xlsx', delete=False) as temp:
                staging = Path(temp.name)
            try:
                book.save(staging)
                staging.replace(path)
                return sheet.title
            finally:
                staging.unlink(missing_ok=True)
        finally:
            book.close()


# --- Section from pipeline stage (cell 16) ---
FINANCIAL_FIELDS = ['EPS Reported', 'EPS Estimated', 'EPS Surprise', 'Revenue Reported',
                    'Revenue Estimated', 'Revenue Surprise']


def load_bloomberg(files):
    frames = []
    for path in files:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f'Bloomberg workbook missing: {path}')
        df = pd.read_excel(path, sheet_name='Values', engine='openpyxl')
        df.columns = [normalize_text(str(c)) for c in df.columns]
        df = df.rename(columns={'EPS Estimate': 'EPS Estimated', 'Revenue Estimate': 'Revenue Estimated'})
        # 2019 has two identically named Surprise headers (pandas adds .1).
        cols = list(df.columns)
        if 'EPS Surprise' not in cols and 'Surprise' in cols:
            i = cols.index('Surprise')
            if i > 0 and cols[i-1] == 'EPS Estimated':
                df = df.rename(columns={'Surprise': 'EPS Surprise'})
        if 'Revenue Surprise' not in cols and 'Surprise.1' in cols:
            i = cols.index('Surprise.1')
            if i > 0 and cols[i-1] == 'Revenue Estimated':
                df = df.rename(columns={'Surprise.1': 'Revenue Surprise'})
        required = ['Ticker', 'Quarter'] + FINANCIAL_FIELDS
        missing = set(required) - set(df.columns)
        if missing:
            raise ValueError(f'{path.name}: missing columns {sorted(missing)}')
        df['source_file'] = path.name
        df['source_excel_row'] = df.index + 2
        df = df.dropna(subset=required, how='all')
        df['key_ticker'] = df['Ticker'].map(normalize_ticker)
        df['key_period'] = df['Quarter'].map(lambda x: re.sub(r'\s+', '', str(x)).upper() if pd.notna(x) else None)
        for col in FINANCIAL_FIELDS + (['Market Cap'] if 'Market Cap' in df.columns else []):
            df[col] = pd.to_numeric(df[col], errors='coerce')
        frames.append(df)
    if not frames:
        raise ValueError('No Bloomberg inputs configured')
    result = pd.concat(frames, ignore_index=True)
    result['financial_issue'] = result.apply(financial_issue, axis=1)
    return result


def financial_issue(row):
    errors = []
    if is_missing(row.get('key_ticker')):
        errors.append('missing Bloomberg Ticker')
    if not re.fullmatch(r'20\d{2}Q[1-4]', str(row.get('key_period', ''))):
        errors.append('missing/invalid Bloomberg Quarter')
    for c in FINANCIAL_FIELDS:
        value = row.get(c)
        if is_missing(value) or not __import__('math').isfinite(float(value)):
            errors.append('missing/non-numeric Bloomberg ' + c)
    for metric in ['EPS', 'Revenue']:
        actual, estimate, surprise = (row.get(metric + ' ' + s) for s in ['Reported', 'Estimated', 'Surprise'])
        if not any(is_missing(v) for v in [actual, estimate, surprise]):
            if estimate == 0:
                errors.append(metric + ' estimate is zero; relative surprise undefined')
            else:
                recomputed = (actual - estimate) / abs(estimate)
                if abs(recomputed - surprise) > max(1e-6, abs(recomputed)*1e-4):
                    errors.append(metric + ' saved surprise inconsistent with actual/estimate')
    return '; '.join(errors)




def transcript_key(row):
    return normalize_ticker(row.get('ticker')), row.get('year_quarter')


def index_bloomberg(financials):
    identity = ['key_ticker', 'key_period', 'Ticker'] + FINANCIAL_FIELDS
    identity += [field for field in ('Name', 'Market Cap') if field in financials]
    records = financials.drop_duplicates(identity).to_dict('records')
    index = {}
    for record in records:
        key = record.get('key_ticker'), record.get('key_period')
        index.setdefault(key, []).append(record)
    return index


NO_BLOOMBERG = 'no bloomberg row found'
NO_TRANSCRIPT = 'no transcript found'
METRICS = ('EPS', 'Revenue')


DUPLICATE_FIELDS = ('filename', 'filepath', 'txt_filepath', 'sector', 'year', 'quarter')

def describe_document(row, columns, duplicate, key_counts):
    """Fill missing cells while keeping numeric values in successful cells."""
    if duplicate:
        return {**dict.fromkeys(columns, 'duplicate'),
                **{key: row.get(key) if not is_missing(row.get(key)) else 'Unavailable' for key in DUPLICATE_FIELDS},
                'row_type': 'duplicate', 'match_status': 'duplicate', 'issue_details': 'duplicate'}
    result = row.copy()
    match_issue = row.get('match_issue')
    if row.get('processing_error', '').startswith('PDF read'):
        match_issue = 'Bloomberg match unavailable: transcript preprocessing failed'
    elif not match_issue and key_counts.get(transcript_key(row), 0) > 1:
        match_issue = 'Multiple distinct transcripts for this ticker/year-quarter'
    result['row_type'] = 'Transcript'
    result['match_status'] = match_issue or 'Matched by ticker and reporting quarter'

    for key, label in (('year', 'Reporting year'), ('quarter', 'Reporting quarter'),
                       ('sector', 'Sector'), ('company', 'Company'), ('ticker', 'Company ticker')):
        if is_missing(result.get(key)):
            result[key] = f'{label} not identified'
    if is_missing(row.get('txt_filepath')):
        result['txt_filepath'] = 'Cleaned TXT not saved' if not SAVE_CLEANED_TXT else 'Cleaned TXT unavailable'
    boundary_issue = row.get('boundary_issue') or ''
    start_state = 'Presentation start ambiguous' if 'start ambiguous' in boundary_issue else 'Presentation start not found'
    for bound, state in (('start', start_state), ('end', 'Presentation end not found')):
        for key in (f'presentation_{bound}', f'presentation_{bound}_word'):
            if is_missing(row.get(key)):
                result[key] = state

    for field in FINANCIAL_FIELDS:
        if match_issue:
            result[field] = NO_BLOOMBERG
        elif is_missing(result.get(field)) or not Decimal(str(result[field])).is_finite():
            result[field] = f'Bloomberg {field} unavailable'

    for metric in METRICS:
        prefix = f'bloomberg_{metric.lower()}'
        status = row.get(f'{prefix}_match')
        if match_issue:
            reason = NO_BLOOMBERG
        elif row.get('processing_error'):
            reason = row['processing_error']
        elif is_missing(row.get(f'{metric} Reported')) or not Decimal(str(row[f'{metric} Reported'])).is_finite():
            reason = f'Bloomberg reported {metric} unavailable'
        else:
            reason = f'Bloomberg reported {metric} number not found'
        if match_issue or status not in ('Exact', 'Display-rounded', 'Within EPS tolerance'):
            for key in [f'{prefix}_{i}' for i in range(4)] + [f'{prefix}_match']:
                result[key] = reason
    reasons = [match_issue, row.get('financial_issue'), boundary_issue,
               row.get('metadata_issue'), row.get('processing_error'), duplicate]
    result['issue_details'] = ' | '.join(reason for reason in reasons if reason)
    return result


def summarize_issues(records):
    keys = ['Year', 'Quarter', 'Sector']
    counted = []
    for row in records:
        transcript = row['row_type'] == 'Transcript'
        status = row['match_status']
        issues = row['issue_details']
        counts = {
            'Year': str(row.get('group_year') or 'Unknown'),
            'Quarter': row.get('group_quarter') or 'Unknown',
            'Sector': row.get('group_sector') or 'Unknown',
            'Transcript files': int(transcript or status == 'duplicate'),
            'Matched transcript files': int(transcript and status.startswith('Matched by')),
            'No Bloomberg row found': int(transcript and status == NO_BLOOMBERG),
            'Transcript key missing or ambiguous': int(transcript and status.startswith('Transcript has missing')),
            'Conflicting Bloomberg rows': int(transcript and status.startswith('Bloomberg has conflicting')),
            'Multiple distinct transcripts for key': int(transcript and status.startswith('Multiple distinct')),
            'Bloomberg rows with no transcript': int(status == NO_TRANSCRIPT),
            'Bloomberg rows with no unique pairing': int(row['row_type'] == 'Bloomberg only' and status != NO_TRANSCRIPT),
            'Duplicate transcript files': int(status == 'duplicate'),
            'Bloomberg data with validation issues': int(bool(row.get('financial_issue'))),
            'Transcript processing failed': int(transcript and bool(row.get('processing_error'))),
            'Transcript metadata validation issue': int(transcript and bool(row.get('metadata_issue'))),
            'Presentation start missing or ambiguous': int(transcript and isinstance(row['presentation_start'], str)),
            'Presentation end missing': int(transcript and isinstance(row['presentation_end'], str)),
            'Full-document fallback': int(transcript and row.get('location_reference') == 'Document start to document end'),
        }
        for metric in METRICS:
            prefix = f'bloomberg_{metric.lower()}'
            exact = transcript and row[f'{prefix}_match'] == 'Exact'
            rounded = transcript and row[f'{prefix}_match'] == 'Display-rounded'
            within_tolerance = transcript and row[f'{prefix}_match'] == 'Within EPS tolerance'
            if metric == 'EPS':
                counts['Bloomberg EPS within tolerance, other than display rounding'] = int(within_tolerance)
            counts.update({
                f'Bloomberg {metric} found': int(exact or rounded or within_tolerance),
                f'Bloomberg {metric} exact': int(exact),
                f'Bloomberg {metric} display-rounded': int(rounded),
                f'Bloomberg {metric} not found': int(transcript and row[f'{prefix}_match'] == f'Bloomberg reported {metric} number not found'),
                f'Bloomberg reported {metric} unavailable': int(transcript and row[f'{prefix}_match'] == f'Bloomberg reported {metric} unavailable'),
            })
        counted.append(counts)
    if not counted:
        return pd.DataFrame(columns=keys + ['Transcript files'])
    details = pd.DataFrame(counted)
    measures = [name for name in details if name not in keys]
    result = details.groupby(keys, as_index=False)[measures].sum()
    years = {str(y) for y in range(2019, 2024)} | (set(result['Year']) - {'Unknown'})
    grid = pd.MultiIndex.from_product(
        [sorted(years), ['Q1', 'Q2', 'Q3', 'Q4'], sorted(set(SECTORS.values()))], names=keys)
    indexed = result.set_index(keys)
    result = indexed.reindex(grid.union(indexed.index), fill_value=0).reset_index()
    total = {'Year': 'All', 'Quarter': 'All', 'Sector': 'All', **details[measures].sum().to_dict()}
    return pd.concat([pd.DataFrame([total]), result], ignore_index=True)


def build_workbook(rows, bloomberg_index, full_inventory):
    _, flagged = split_complete_and_removed(rows)
    duplicates = {r['filepath']: r['removal_reason'].split('; ', 1)[0] for r in flagged
                  if r['removal_reason'].startswith('duplicate:')}
    columns = output_columns()
    key_counts = {}
    sectors_by_ticker = {}
    for row in rows:
        key = transcript_key(row)
        if all(key) and row['filepath'] not in duplicates:
            key_counts[key] = key_counts.get(key, 0) + 1
        if key[0] and row.get('sector'):
            sectors_by_ticker.setdefault(key[0], set()).add(row['sector'])

    records = []
    used_keys = set()
    for row in rows:
        duplicate = duplicates.get(row['filepath'])
        record = describe_document(row, columns, duplicate, key_counts)
        record.update(group_year=row.get('year'), group_quarter=row.get('quarter'), group_sector=row.get('sector'))
        if record['match_status'].startswith('Matched by') and duplicate is None:
            used_keys.add(transcript_key(row))
        records.append(record)

    source_fields = ('filename', 'filepath', 'txt_filepath', 'sector', 'presentation_start_word',
                     'presentation_start', 'presentation_end_word', 'presentation_end')
    location_fields = [k for k in columns if k.startswith(('bloomberg_', 'specified_'))]
    for key, candidates in bloomberg_index.items():
        if key in used_keys or (not full_inventory and key not in key_counts):
            continue
        status = 'no unique transcript match' if key in key_counts else NO_TRANSCRIPT
        sectors = sectors_by_ticker.get(key[0], set())
        period = re.fullmatch(r'(20\d{2})(Q[1-4])', str(key[1]))
        year, quarter = (int(period[1]), period[2]) if period else (None, None)
        for fin in candidates:
            issue = fin.get('financial_issue')
            records.append({
                **dict.fromkeys([*source_fields, *location_fields], status),
                **{c: f'Bloomberg {c} unavailable' if is_missing(fin.get(c))
                   or not Decimal(str(fin[c])).is_finite() else fin[c] for c in FINANCIAL_FIELDS},
                'year': year or 'Reporting year unavailable', 'quarter': quarter or 'Reporting quarter unavailable',
                'company': fin.get('Name') if not is_missing(fin.get('Name')) else 'Bloomberg company unavailable',
                'ticker': key[0] or 'Bloomberg ticker unavailable',
                'row_type': 'Bloomberg only', 'match_status': status, 'financial_issue': issue,
                'issue_details': ' | '.join(x for x in (status,
                    'Conflicting Bloomberg rows for this ticker/year-quarter' if len(candidates) > 1 else None, issue) if x),
                'group_year': year, 'group_quarter': quarter,
                'group_sector': next(iter(sectors)) if len(sectors) == 1 else None,
            })
    columns.update({'row_type': 'Row Source', 'match_status': 'Match Status', 'issue_details': 'Issue Details'})
    main = pd.DataFrame(records).reindex(columns=list(columns)).rename(columns=columns)
    return main, summarize_issues(records)


def pipeline_cache():
    """Read completed rows for this source, method and set of Bloomberg inputs."""
    notebook_path = PROJECT_DIR / '01_SharePoint_PDFs_to_Regex_Locations_and_Bloomberg_Match.ipynb'
    if not notebook_path.is_file():
        return None, {}, None
    code = [cell['source'] for cell in json.loads(notebook_path.read_text())['cells']
            if cell['cell_type'] == 'code']
    config = (PIPELINE_VERSION, SOURCE, CLEANING_MODE, MAX_PDF_MB, SAVE_CLEANED_TXT, str(OUTPUT_DIR))
    digest = hashlib.sha256(json.dumps([code, config], sort_keys=True).encode())
    for path in BLOOMBERG_FILES:
        digest.update(hashlib.sha256(Path(path).read_bytes()).digest())
    fingerprint = digest.hexdigest()
    checkpoint = OUTPUT_DIR / f'.bloomberg_locations_{fingerprint[:16]}.jsonl'
    cache = {}
    if checkpoint.exists():
        with checkpoint.open() as log:
            for line in log:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cache[item['row']['filepath']] = item
        with checkpoint.open('rb+') as log:
            if log.seek(0, 2):
                log.seek(-1, 2)
                if log.read(1) != b'\n':
                    log.write(b'\n')
    return checkpoint, cache, fingerprint


def source_version(file_path):
    if SOURCE == 'local':
        try:
            stat = Path(file_path).stat()
            return [stat.st_size, stat.st_mtime_ns]
        except OSError:
            return None
    return _INVENTORY.get(file_path, {}).get('eTag')


def run_pipeline():
    if SOURCE not in {'local', 'sharepoint'} or CLEANING_MODE not in {'legacy', 'conservative'}:
        raise ValueError('Invalid SOURCE or CLEANING_MODE')
    financials = load_bloomberg(BLOOMBERG_FILES)
    bloomberg_index = index_bloomberg(financials)
    if SOURCE == 'local':
        paths = sorted(str(p.resolve()) for p in LOCAL_PDF_ROOT.glob('*/*.pdf') if p.is_file())
    else:
        paths = list_pdf_paths()
    if LIMIT is not None:
        paths = paths[:LIMIT]
    if not paths:
        raise RuntimeError('No PDFs found in the configured source')
    from contextlib import nullcontext
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint, cache, fingerprint = pipeline_cache()
    rows = []
    with checkpoint.open('a') if checkpoint else nullcontext() as log:
        for i, file_path in enumerate(paths, 1):
            version = source_version(file_path) if log else None
            saved = cache.get(file_path)
            if (version is not None and saved and saved.get('fingerprint') == fingerprint
                    and saved.get('version') == version
                    and (not SAVE_CLEANED_TXT or Path(saved['row'].get('txt_filepath', '')).is_file())):
                row = saved['row']
            else:
                row = process_document(file_path, bloomberg_index)
                if log and version is not None and not row.get('processing_error', '').startswith('PDF read'):
                    log.write(json.dumps({'fingerprint': fingerprint, 'version': version, 'row': row}) + '\n')
                    log.flush()
            rows.append(row)
            if i % CHECKPOINT_EVERY == 0 or i == len(paths):
                print(f'{i}/{len(paths)} PDFs processed')
    main, counts = build_workbook(rows, bloomberg_index, LIMIT is None)
    result = OUTPUT_DIR / '02_Transcript_Locations_Matched_with_Bloomberg.xlsx'
    summary = OUTPUT_DIR / '03_Transcript_Issue_Counts.xlsx'
    write_excel(result, {'transcripts': main})
    save_count_sheet(summary, 'issue_counts', counts, replace=True)
    print(f'{len(main)} main rows | {len(counts)} count rows')
    print(result.resolve())
    print(summary.resolve())
    return result, summary


def main():
    """Run local PDF cleaning, prepared-remarks isolation, and Bloomberg matching."""
    TXT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(PDF_DIR.rglob("*.pdf"))
    bloomberg_files = sorted(BLOOMBERG_DIR.glob("*.xlsx"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found under {PDF_DIR}. Place downloaded Bloomberg PDFs there.")
    if not bloomberg_files:
        raise FileNotFoundError(f"No Bloomberg Excel files found under {BLOOMBERG_DIR}.")
    print(f"Found {len(pdf_files):,} PDFs and {len(bloomberg_files)} Bloomberg financial workbooks.")
    print("Use the helper functions above (preprocess_pdf, extract_metadata, load_bloomberg, build_matched_workbook)")
    print("to run the full local cleaning and matching pipeline.")


if __name__ == "__main__":
    main()
