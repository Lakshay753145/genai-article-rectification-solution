"""
Article Rectification System — a "surgical" AI editor.

Design in one paragraph
-----------------------
The LLM never rewrites the article. It only proposes a list of span edits
({"find": exact wrong text, "replace": corrected text}) grounded in the source
article. A second LLM pass reviews those proposals against the source (keep /
reject / revise) and hunts for anything missed. Plain Python then applies the
surviving edits with exact string replacement, so every character the editor
did not explicitly target is preserved byte-for-byte. Any failure (network,
parsing, budget) falls back to the cleaned original text, so a file is always
produced.

Pipeline
--------
  1. split_article()      deterministic: strip the generator's trailing
                          "Error Annotations" JSON block and stray ``` fences.
  2. hints_to_edits()     deterministic: clean "wrong phrase -> corrected phrase"
                          annotations become minimal character-level edits.
  3. propose_edits()      LLM call #1: source + article + leftover (vague) hints
                          -> JSON list of minimal edits with verbatim evidence.
  4. review_edits()       LLM call #2: verify every proposal against the source
                          (keep / reject / revise) and add missed errors.
  5. filter_llm_edits()   deterministic: an edit not backed by an annotation is
                          kept only if its evidence is a verbatim source quote.
  6. apply_edits()        deterministic whole-word string replacement (exact,
                          then whitespace/quote tolerant) + seam clean-up
                          ("a a", a/an); edits that cannot be located are
                          skipped, never guessed.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("LLM_MODEL_NAME") or "openai/gpt-oss-120b"
API_KEY = os.getenv("LLM_API_KEY")
API_BASE = os.getenv("LLM_API_BASE")
REASONING_EFFORT = os.getenv("RECTIFIER_REASONING_EFFORT", "medium")
USE_REVIEW = os.getenv("RECTIFIER_REVIEW", "1") != "0"
USE_CACHE = os.getenv("RECTIFIER_CACHE", "1") != "0"
MAX_RETRIES = int(os.getenv("RECTIFIER_MAX_RETRIES", "4"))
TIMEOUT = int(os.getenv("RECTIFIER_TIMEOUT", "240"))
# The proxy defaults to ~3k output tokens; reasoning alone can exhaust that and leave an empty answer.
MAX_TOKENS = int(os.getenv("RECTIFIER_MAX_TOKENS", "16000"))

ROOT = Path(__file__).parent
CACHE_DIR = ROOT / ".llm_cache"
USAGE_LOG = ROOT / "logs" / "usage.jsonl"
EDIT_LOG_DIR = ROOT / "logs" / "edits"
_log_lock = threading.Lock()

# A single edit may not target more than this many characters (guards against
# the model sneaking in a paragraph rewrite disguised as an "edit").
MAX_FIND_CHARS = 700
HINT_REASON = "generator error annotation"


# --------------------------------------------------------------------------- #
# 1. Deterministic cleaning
# --------------------------------------------------------------------------- #
_ANNOTATION_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:#+[ \t]*)?(?:\*\*)?[ \t]*Error Annotations[ \t]*:?[ \t]*(?:\*\*)?[ \t]*:?[ \t]*(?:\n|$)",
    re.IGNORECASE,
)


def split_article(text: str) -> tuple[str, str]:
    """Return (article_body, annotation_text). annotation_text may be ''."""
    text = text.replace("\r\n", "\n").lstrip("﻿")
    m = _ANNOTATION_RE.search(text)
    if m:
        body, notes = text[: m.start()], text[m.end():]
    else:
        # Inline variant: "...last sentence.**Error Annotations:**"
        m2 = re.search(r"(?:\*\*|#+\s*)?Error Annotations\s*:?\s*(?:\*\*)?\s*:?", text, re.IGNORECASE)
        if m2:
            body, notes = text[: m2.start()], text[m2.end():]
        else:
            body, notes = text, ""
    return _strip_fences(body), notes.strip().strip("`").strip()


def _strip_fences(text: str) -> str:
    lines = text.split("\n")
    lines = [ln for ln in lines if not re.fullmatch(r"\s*```[\w-]*\s*", ln)]
    return "\n".join(lines).strip()


def clean_article(text: str) -> str:
    return split_article(text)[0]


# --------------------------------------------------------------------------- #
# LLM plumbing: retries, cache, usage log, JSON extraction
# --------------------------------------------------------------------------- #
def _cache_path(payload: dict) -> Path:
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{key}.json"


def _log_usage(tag: str, response) -> None:
    try:
        usage = getattr(response, "usage", None)
        rec = {
            "ts": time.time(),
            "tag": tag,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "cost": (getattr(response, "_hidden_params", {}) or {}).get("response_cost"),
        }
        with _log_lock:
            USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
            with open(USAGE_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
    except Exception:
        pass


def call_llm(system: str, user: str, tag: str) -> str:
    """Call the LLM with retries + on-disk cache. Returns the raw text content."""
    from litellm import completion  # imported lazily so cleaning works without litellm

    payload = {"model": MODEL, "system": system, "user": user, "effort": REASONING_EFFORT}
    cpath = _cache_path(payload)
    if USE_CACHE and cpath.exists():
        try:
            return json.loads(cpath.read_text(encoding="utf-8"))["content"]
        except Exception:
            pass

    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            kwargs = dict(
                model=MODEL,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                api_key=API_KEY,
                api_base=API_BASE,
                timeout=TIMEOUT,
                temperature=0,
                max_tokens=MAX_TOKENS,
            )
            if REASONING_EFFORT:
                kwargs["reasoning_effort"] = REASONING_EFFORT
            response = completion(**kwargs)
            _log_usage(tag, response)
            content = (response.choices[0].message.content or "").strip()
            if not content:
                raise ValueError("empty response content")
            if USE_CACHE:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                cpath.write_text(json.dumps({"content": content}, ensure_ascii=False), encoding="utf-8")
            return content
        except Exception as e:  # network, rate limit, provider errors
            last_err = e
            msg = str(e).lower()
            if "budget" in msg and "exceed" in msg:
                break  # retrying cannot help
            time.sleep(min(60, 4 * (2 ** attempt)))
    raise RuntimeError(f"LLM call failed after retries: {last_err}")


def extract_json(text: str):
    """Pull the first JSON object/array out of a model response."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start, end = text.find(open_c), text.rfind(close_c)
        if start != -1 and end > start:
            try:
                return json.loads(text[start: end + 1])
            except Exception:
                continue
    raise ValueError("no JSON found in model output")


# --------------------------------------------------------------------------- #
# 1b. Turn the generator's error annotations into candidate edits (no LLM)
# --------------------------------------------------------------------------- #
_STR = r'''(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)')'''


def parse_hints(notes: str) -> list[dict]:
    """Parse the annotation block into [{"error":..., "correction":...}] (tolerant of bad JSON)."""
    if not notes:
        return []
    try:
        data = json.loads(notes)
        if isinstance(data, list):
            return [{"error": str(d.get("error", "")), "correction": str(d.get("correction", ""))}
                    for d in data if isinstance(d, dict)]
    except Exception:
        pass
    pairs = []
    for m in re.finditer(r'"error"\s*:\s*' + _STR + r'\s*,\s*"correction"\s*:\s*' + _STR, notes, re.S):
        err = m.group(1) if m.group(1) is not None else m.group(2)
        cor = m.group(3) if m.group(3) is not None else m.group(4)
        try:
            err, cor = json.loads(f'"{err}"'), json.loads(f'"{cor}"')
        except Exception:
            pass
        pairs.append({"error": err, "correction": cor})
    return pairs


def _strip_quotes(t: str) -> str:
    t = t.strip()
    # "'Karachi' (venue)" -> "Karachi"
    m = re.fullmatch(r"""["'“‘](.+?)["'”’]\s*\(.*\)\s*\.?""", t, re.S)
    if m:
        t = m.group(1)
    for _ in range(2):
        if len(t) >= 2 and t[0] in "\"'“‘" and t[-1] in "\"'”’":
            t = t[1:-1].strip()
    return t


def _locate(text: str, needle: str):
    if not needle:
        return None
    i = text.find(needle)
    if i != -1:
        return i, i + len(needle)
    m = _tolerant_pattern(needle).search(text)
    return (m.start(), m.end()) if m else None


def hints_to_edits(article: str, hints: list[dict]) -> tuple[list[dict], list[dict]]:
    """
    Convert clean "wrong phrase -> corrected phrase" hints into minimal character-level edits.
    Returns (edits, leftover_hints). Hints that are vague, explanatory or not found verbatim are
    left for the LLM.
    """
    edits, leftovers = [], []
    for h in hints:
        err, cor = _strip_quotes(h.get("error", "")), _strip_quotes(h.get("correction", ""))
        span = _locate(article, err) if err and "..." not in err and "…" not in err else None
        ok = (
            span is not None and cor and cor != err
            and cor.count("(") <= err.count("(")  # no explanatory parentheticals
            and (len(cor.split()) <= 3 or difflib.SequenceMatcher(a=err.split(), b=cor.split()).ratio() >= 0.5)
            and not re.search(r"\b(no claim|not mentioned|should be|instead of|correct(ed|ion)?|i\.e\.)\b", cor, re.I)
        )
        if not ok:
            leftovers.append(h)
            continue
        start, end = span
        found = article[start:end]
        # character-level common prefix/suffix -> touch only the differing middle
        p = 0
        while p < min(len(found), len(cor)) and found[p] == cor[p]:
            p += 1
        q = 0
        while q < min(len(found), len(cor)) - p and found[len(found) - 1 - q] == cor[len(cor) - 1 - q]:
            q += 1
        replace = found[:p] + cor[p:len(cor) - q] + found[len(found) - q:]
        if replace == found:
            continue
        occ = "all" if article.count(found) > 1 and found not in replace else "one"
        edits.append({"find": found, "replace": replace, "occurrences": occ, "from_hint": True,
                      "evidence": "", "reason": HINT_REASON})
    return edits, leftovers


# --------------------------------------------------------------------------- #
# 2. Propose edits
# --------------------------------------------------------------------------- #
EDITOR_RULES = """You are a meticulous fact-checking copy editor working like a surgeon.
You receive a SOURCE text (ground truth) and an ARTICLE that was written from it by an AI.
The ARTICLE's style is excellent but it contains injected factual errors. Your job is to
find every factual error and specify the SMALLEST possible text replacement that fixes it.

What counts as an error (fix it):
- wrong numbers, amounts, currencies, units, percentages, scores, statistics, ranks, ages
- wrong dates, days of week, months, years, times, durations
- wrong names of people, organisations, places, products, platforms, titles, roles
- wrong relationships or attributions (who did/said/owns/directed what), swapped roles
- flipped meaning: negations, reversed comparisons (more/less, won/lost, rise/fall),
  wrong sentiment or characterisation (e.g. "shocking" vs "inspiring"), wrong cause/effect
- claims that CONTRADICT the SOURCE (e.g. the source says X happened, the article says it did not,
  or says Y instead)
- misquoted or mistranslated quotations

What is NOT an error (leave it exactly as is):
- paraphrasing, summarising, reordering, different wording or tone that is consistent with the SOURCE
- spelling/grammar/style preferences, British vs American spelling, formatting, headings style
- statements, sentences or background the SOURCE simply does not mention. The article may contain
  extra correct context; absence from the SOURCE is NOT evidence of an error. Only edit when the
  SOURCE states something different. NEVER delete a sentence just because it is not in the SOURCE.
- the SAME fact written in a different notation than the SOURCE: "₹1,49,900" vs "Rs. 1,49,900",
  "aluminium" vs "aluminum", "3,000-nits" vs "3,000 nits", "Sept 9" vs "September 9". Never
  "normalise" the article's notation to the SOURCE's; only change values that are actually wrong.

How to write each edit:
- "find" MUST be copied character-for-character from the ARTICLE (same punctuation, quotes,
  spacing, capitalisation). Keep it as short as possible while still being UNIQUE in the
  ARTICLE: usually the wrong words plus 1-4 neighbouring words for context.
- "replace" is the same text with ONLY the wrong part corrected, using the SOURCE's fact.
  Keep every other word identical. Match the surrounding grammar, currency symbol and number
  format of the ARTICLE (e.g. keep "₹" and Indian digit grouping if the article uses them).
- If the same wrong fact appears in several places (e.g. a heading and a paragraph), emit one
  edit per occurrence, each with a unique "find".
- If a clause directly contradicts the SOURCE and cannot be fixed by swapping a few words, rewrite
  only that clause minimally so it matches the SOURCE. Delete (replace with "") only a clause that
  is clearly false per the SOURCE, including the adjacent space/connector in "find".
- The replacement must read as normal article prose. NEVER write editorial notes into the article
  ("(as reported)", "no official ... exist", "not mentioned in the source", "no claim of ...",
  "past report noted"). If a sentence is a fabrication with no correct counterpart in the SOURCE
  or hints, delete the whole sentence instead.
- Every context word you include in "find" must appear unchanged in "replace"
  (find "firm Morgan Stanley" -> replace "firm Bank of America", not "Bank of America").
- Fix the article "a"/"an" if your replacement changes the following word's sound.
- Numbers that follow from the SOURCE by simple reasoning are correct: a chase target is the
  first-innings total + 1, "defended 201" means the team scored 201. Do not "fix" them.
- If the SOURCE uses several forms of a name ("Suresh Gautam", "Suresh Kumar Gautam"), any of
  them is correct.
- Change only the wrong token(s): if "30,000-nits" should be 3,000, the replacement is "3,000-nits".
- NEVER copy the SOURCE's wording into the replacement. Keep the ARTICLE's own words, word order
  and spacing; swap in only the corrected value. Example (SOURCE: "exports climbed to 15% from 11%"):
    WRONG: find "exports rose from 9% to 12% in May" -> replace "exports climbed to 15% from 11% in May"
    RIGHT: find "from 9% to 12%" -> replace "from 11% to 15%"
  Likewise keep "1,200cc" spacing, keep words like "firm", "small", "launched" that are not wrong.
- After mentally applying your edit, re-read the WHOLE resulting sentence: it must be grammatical,
  non-contradictory and state the SOURCE's fact. Contrasts ("X rather than Y", "X, not Y",
  "unlike Y") must be correct on BOTH sides after the edit — fix both sides in one edit if needed.
- Never touch text that is already correct. Never rewrite whole paragraphs.
- "evidence" is a short VERBATIM quote copied from the SOURCE proving the correction (not your own
  summary). Edits not backed by a hint must have one, otherwise they are discarded."""

PROPOSE_TEMPLATE = """### SOURCE (ground truth)
{source}

### ARTICLE (to correct)
{article}

### ERROR HINTS
The process that generated the ARTICLE left the notes below describing errors it deliberately
injected. They are usually correct, but their quoted "error" text may not match the ARTICLE
verbatim and their "correction" is often a full rewritten phrase, not a minimal edit.
- For each hint whose error is present in the ARTICLE: apply its correction as a MINIMAL edit,
  unless the SOURCE clearly contradicts the hinted correction (then use the SOURCE's fact).
  If the SOURCE is silent about it, trust the hint. Set "from_hint": true.
- If a hint's correction is vague (e.g. "no such claim", "described as serious"), make the
  smallest edit that removes the false part while keeping the sentence fluent.
- Then independently check the rest of the ARTICLE against the SOURCE for errors the hints
  missed (contradictions only). Set "from_hint": false for those.
{hints}

### EDITS ALREADY PREPARED FROM CLEAN HINTS (do NOT repeat these; they will be reviewed separately)
{prepared}

Return ONLY a JSON object, no prose:
{{"edits": [{{"find": "...", "replace": "...", "occurrences": "one|all", "from_hint": true, "evidence": "...", "reason": "..."}}]}}
Use "occurrences": "all" only when the identical wrong text appears several times and EVERY
occurrence is wrong (e.g. a wrong year repeated in a heading and a paragraph).
Return {{"edits": []}} if the article has no factual errors."""

REVIEW_TEMPLATE = """### SOURCE (ground truth)
{source}

### ARTICLE (original, uncorrected)
{article}

### ERROR HINTS (left by the article generator; usually correct)
{hints}

### PROPOSED EDITS (from a first editor)
Each proposal shows the sentence as it would read AFTER the edit ("result_context").
{proposals}

You are the senior editor. For each proposed edit decide:
- "keep"   : the ARTICLE text is factually wrong per the SOURCE and the replacement is correct and minimal
- "reject" : the ARTICLE text was actually correct/consistent with the SOURCE, or the change is only
             stylistic. Do NOT reject a hint-backed edit unless the SOURCE contradicts it.
- "revise" : it is a real error but the find/replace needs fixing (not verbatim, not minimal, wrong value,
             breaks grammar, leaves the sentence contradictory, or needlessly changes notation such as
             ₹ -> Rs.), or copies the SOURCE's wording instead of keeping the ARTICLE's words
             (only the wrong value may change). Give corrected "find"/"replace".
Then re-read the whole ARTICLE sentence by sentence against the SOURCE (numbers, dates, names,
places, attributions, negations, quotes, characterisations) and add any errors that were MISSED
as "additional_edits" (do not repeat proposals already listed).
Reject any proposal that deletes or rewrites content merely because the SOURCE does not mention it;
only contradictions of the SOURCE are errors.

Return ONLY a JSON object, no prose:
{{"decisions": [{{"id": 1, "verdict": "keep|reject|revise", "find": "...", "replace": "...", "occurrences": "one|all"}}],
 "additional_edits": [{{"find": "...", "replace": "...", "occurrences": "one|all", "from_hint": false, "evidence": "...", "reason": "..."}}]}}
"evidence" must be a VERBATIM quote copied from the SOURCE (edits without one are discarded).
Also make sure every hinted error that is present in the ARTICLE is covered by some edit."""


def _normalise_edits(raw) -> list[dict]:
    if isinstance(raw, dict):
        raw = raw.get("edits", raw.get("additional_edits", []))
    out = []
    for e in raw or []:
        if not isinstance(e, dict):
            continue
        find, rep = e.get("find"), e.get("replace")
        if not isinstance(find, str) or not isinstance(rep, str) or not find.strip() or find == rep:
            continue
        occ = "all" if str(e.get("occurrences", "one")).lower().startswith("all") else "one"
        fh = e.get("from_hint")
        fh = fh is True or str(fh).strip().lower() == "true"
        out.append({"find": find, "replace": rep, "occurrences": occ, "from_hint": fh,
                    "evidence": str(e.get("evidence", ""))[:300], "reason": str(e.get("reason", ""))[:300]})
    return out


def propose_edits(source: str, article: str, hints: str, prepared: list[dict] | None = None) -> list[dict]:
    prepared_txt = json.dumps([{"find": e["find"], "replace": e["replace"]} for e in prepared or []],
                              ensure_ascii=False, indent=1) if prepared else "(none)"
    user = PROPOSE_TEMPLATE.format(source=source, article=article, hints=hints or "(none)", prepared=prepared_txt)
    content = call_llm(EDITOR_RULES, user, tag="propose")
    try:
        return _normalise_edits(extract_json(content))
    except Exception:
        # one repair attempt with a stricter instruction (bypasses cache because prompt differs)
        content = call_llm(EDITOR_RULES, user + "\n\nIMPORTANT: output valid JSON only.", tag="propose-retry")
        return _normalise_edits(extract_json(content))


def _result_context(article: str, edit: dict, radius: int = 160) -> str:
    """The text around an edit as it would read after applying it alone."""
    new_text, log = apply_edits(article, [edit])
    if not log or not log[0]["status"].startswith("applied"):
        return "(find text not located in article)"
    pos = log[0].get("pos", 0)
    return "..." + new_text[max(0, pos - radius): pos + len(edit["replace"]) + radius] + "..."


def review_edits(source: str, article: str, proposals: list[dict], hints: str = "") -> list[dict]:
    listing = json.dumps(
        [{"id": i + 1, "find": p["find"], "replace": p["replace"], "reason": p.get("reason", ""),
          "from_hint": bool(p.get("from_hint")),
          "result_context": _result_context(article, p)}
         for i, p in enumerate(proposals)],
        ensure_ascii=False, indent=1,
    ) if proposals else "[] (none proposed)"
    user = REVIEW_TEMPLATE.format(source=source, article=article, proposals=listing, hints=hints or "(none)")
    data = extract_json(call_llm(EDITOR_RULES, user, tag="review"))
    if isinstance(data, list):
        data = {"decisions": data}
    if not isinstance(data, dict):
        raise ValueError("review output is not an object")

    final: list[dict] = []
    decided = set()
    for d in data.get("decisions", []) or []:
        try:
            idx = int(d.get("id")) - 1
        except Exception:
            continue
        if not 0 <= idx < len(proposals) or idx in decided:
            continue
        decided.add(idx)
        verdict = str(d.get("verdict", "keep")).lower()
        if verdict.startswith("reject"):
            if proposals[idx].get("from_hint") is True and proposals[idx].get("reason") == HINT_REASON:
                final.append(proposals[idx])  # annotation-derived edits may be revised, not dropped
            continue
        if verdict.startswith("revise"):
            revised = _normalise_edits([{**proposals[idx], "find": d.get("find", proposals[idx]["find"]),
                                         "replace": d.get("replace", proposals[idx]["replace"]),
                                         "occurrences": d.get("occurrences", proposals[idx].get("occurrences"))}])
            final.extend(revised)
        else:
            final.append(proposals[idx])
    # proposals the reviewer silently skipped are kept (they passed the first editor)
    final.extend(p for i, p in enumerate(proposals) if i not in decided)
    have = {(e["find"], e["replace"]) for e in final}
    final.extend(e for e in _normalise_edits(data.get("additional_edits", []))
                 if (e["find"], e["replace"]) not in have)
    return final


# --------------------------------------------------------------------------- #
# 4. Deterministic application
# --------------------------------------------------------------------------- #
_QUOTES = {
    '"': "\"“”„", "“": "\"“”", "”": "\"“”",
    "'": "'‘’", "‘": "'‘’", "’": "'‘’",
    "—": "—–-", "–": "—–-",
}


def _tolerant_pattern(find: str) -> re.Pattern:
    parts = []
    for ch in find:
        if ch.isspace():
            if not parts or parts[-1] != r"\s+":
                parts.append(r"\s+")
        elif ch in _QUOTES:
            parts.append("[" + re.escape(_QUOTES[ch]) + "]")
        else:
            parts.append(re.escape(ch))
    return re.compile("".join(parts))


def _tidy_deletion(text: str, pos: int) -> str:
    """After deleting a span at pos, fix a doubled space or a space before punctuation."""
    left, right = text[:pos], text[pos:]
    if left.endswith(" ") and (right.startswith(" ") or right[:1] in ".,;:!?"):
        left = left[:-1]
    return left + right


_NOTATION = [(r"(?:rs\.?|inr|₹)\s*", "₹"), (r"aluminium", "aluminum"), (r"colour", "color"),
             (r"[^\w₹$€£%]+", "")]


def _notation_key(text: str) -> str:
    t = text.lower()
    for pat, sub in _NOTATION:
        t = re.sub(pat, sub, t)
    return t


def is_notation_only(find: str, replace: str) -> bool:
    """True when find/replace express the same thing (₹ vs Rs., hyphens, quotes, case...)."""
    return _notation_key(find) == _notation_key(replace)


def _match_currency_style(article: str, edit: dict) -> dict:
    """If the article writes rupees as '₹', keep that style inside replacements (Rs. 1,000 -> ₹1,000)."""
    if "₹" in article and not re.search(r"\bRs\.?\s?\d", article):
        new = re.sub(r"\b(?:Rs\.?|INR)\s?(?=\d)", "₹", edit["replace"])
        if new != edit["replace"]:
            return {**edit, "replace": new}
    return edit


def _find_spans(text: str, find: str) -> list[tuple[int, int]]:
    """All non-overlapping whole-word occurrences of find (exact first, then quote/space tolerant)."""
    pat = re.escape(find)
    if find[:1].isalnum():
        pat = r"(?<!\w)" + pat
    if find[-1:].isalnum():
        pat = pat + r"(?!\w)"
    spans = [(m.start(), m.end()) for m in re.finditer(pat, text)]
    if spans:
        return spans
    tol = _tolerant_pattern(find).pattern
    if find[:1].isalnum():
        tol = r"(?<!\w)" + tol
    if find[-1:].isalnum():
        tol = tol + r"(?!\w)"
    return [(m.start(), m.end()) for m in re.finditer(tol, text)]


_VOWEL_SOUND = re.compile(r"(?i)^(?:[aeio]|u(?!ni|s[aeiu]|r[aeiou]|ti|ka|ro)|hour|honou?r|honest|heir|8|11|18)")


def _tidy_boundaries(text: str, start: int, end: int) -> str:
    """Fix artefacts at the seams of an edit: 'a a', 'the The', 'a aluminium', double spaces."""
    lo, hi = max(0, start - 40), min(len(text), end + 40)
    seg = text[lo:hi]
    # duplicated word across the seam ("use a a vapor", "the The")
    seg = re.sub(r"\b(a|an|the|of|in|to|and|by|on|for|with)\s+\1\b", r"\1", seg, flags=re.I)
    seg = re.sub(r"  +", " ", seg)
    text = text[:lo] + seg + text[hi:]
    # a/an agreement for the word right after the edit start
    m = re.search(r"\b([Aa]n?) $", text[:start])
    if m:
        nxt = text[start:start + 12]
        want = "an" if _VOWEL_SOUND.match(nxt) else "a"
        if nxt[:1].isalnum() and m.group(1).lower() != want:
            art = want if m.group(1)[0] == "a" else want.capitalize()
            text = text[:m.start(1)] + art + text[m.end(1):]
    return text


def _norm_for_match(t: str) -> str:
    t = t.lower()
    for a, b in (("“", '"'), ("”", '"'), ("‘", "'"), ("’", "'"), ("—", "-"), ("–", "-"), ("_", "")):
        t = t.replace(a, b)
    return re.sub(r"\s+", " ", t).strip()


def is_grounded(edit: dict, source: str) -> bool:
    """
    An LLM-originated edit must carry a VERBATIM quote from the source as evidence.
    Edits justified only by the model's own reasoning ("source shows...", "implies...") are
    the main source of over-correction, so they are dropped.
    """
    ev = _norm_for_match(edit.get("evidence", "")).strip('"\' ')
    if len(ev) < 5:
        return False
    src = _norm_for_match(source)
    frags = [f.strip(" .,;:\"'") for f in re.split(r"\.\.\.|…|\[.*?\]", ev)]
    frags = [f for f in frags if len(f) >= 5]
    if not frags:
        return False
    found = sum(1 for f in frags if f in src)
    return found == len(frags) or (found >= 1 and found / len(frags) >= 0.6)


def is_expansion_only(find: str, replace: str) -> bool:
    """'Salman-Arbaaz' -> 'Salman Khan, Arbaaz Khan': adds words, changes no fact."""
    fw = re.findall(r"\w+", find.lower())
    rw = re.findall(r"\w+", replace.lower())
    return bool(fw) and len(rw) > len(fw) and all(w in rw for w in fw) and not re.search(r"\d", replace)


_META = re.compile(
    r"\((?:as reported|reportedly|not confirmed|unconfirmed|sic)\)|no official [\w\s-]{0,30}exists?\b|"
    r"past reports? not(?:ed|es)|(?:not|never|were|was) (?:mentioned|stated|reported) in the source|"
    r"source (?:report|article|text) (?:does|did|says|states|mentions)|in the source report|"
    r"\bno claim (?:of|that)\b|\bthe source does not\b|\bis incorrect\b|\bwas incorrectly\b|"
    r"\(also referred to as\b|\(no |\(not ", re.I)


def _is_whole_sentence(article: str, find: str) -> bool:
    i = article.find(find)
    if i == -1:
        return False
    before = article[:i].rstrip(" ")
    starts = before == "" or before[-1] in ".!?\n\"”’"
    return starts and find.rstrip().endswith((".", "!", "?", ".\"", ".”"))


def guard_meta_text(edits: list[dict], article: str) -> tuple[list[dict], list[dict]]:
    """Stop annotation-style notes ('(as reported)', 'not mentioned in the source') leaking into prose."""
    kept, dropped = [], []
    for e in edits:
        if _META.search(e["replace"]) and not _META.search(e["find"]):
            if _is_whole_sentence(article, e["find"]):
                kept.append({**e, "replace": "", "reason": e.get("reason", "") + " [meta-text -> deleted]"})
            else:
                dropped.append({**e, "status": "dropped: replacement contains editorial meta-text"})
        else:
            kept.append(e)
    return kept, dropped


def filter_llm_edits(edits: list[dict], source: str, article: str = "") -> tuple[list[dict], list[dict]]:
    """Keep hint-backed edits; keep LLM-originated edits only if grounded in a source quote."""
    edits, dropped = guard_meta_text(edits, article)
    kept = []
    for e in edits:
        if e.get("from_hint") is True:
            kept.append(e)
        elif not is_grounded(e, source):
            dropped.append({**e, "status": "dropped: evidence not found verbatim in source"})
        elif is_expansion_only(e["find"], e["replace"]):
            dropped.append({**e, "status": "dropped: expansion only"})
        else:
            kept.append(e)
    return kept, dropped


def apply_edits(article: str, edits: list[dict]) -> tuple[str, list[dict]]:
    """Apply edits in order. Identical repeated edits target successive occurrences."""
    text = article
    log = []
    for e in edits:
        find, rep = e["find"], e["replace"]
        if is_notation_only(find, rep):
            log.append({**e, "status": "skipped: notation-only change"})
            continue
        if len(find) > MAX_FIND_CHARS:
            log.append({**e, "status": "skipped: span too long"})
            continue
        spans = _find_spans(text, find)
        if not spans:
            log.append({**e, "status": "skipped: not found"})
            continue
        # A short wrong fact ("2021", "Karachi") repeated verbatim is the same injected error.
        short_fact = len(find.split()) <= 3 and bool(re.search(r"\d|[A-Z]", find))
        if (e.get("occurrences") == "all" or short_fact) and rep and find not in rep:
            targets, status = spans, f"applied: all {len(spans)} occurrences"
        else:
            targets = spans[:1]
            status = "applied" if len(spans) == 1 else "applied: first of several"
        # apply right-to-left so earlier offsets stay valid
        for start, end in reversed(targets):
            text = text[:start] + rep + text[end:]
            if rep == "":
                text = _tidy_deletion(text, start)
            text = _tidy_boundaries(text, start, start + len(rep))
        log.append({**e, "status": status, "pos": targets[0][0]})
    return text, log


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def run(ai_generated_content: str, source_content: str | None = None, article_id: str | None = None) -> str:
    """
    Rectify an AI-generated article.

    Args:
        ai_generated_content: raw AI article text (may include an annotation block)
        source_content: the ground-truth source article(s)
        article_id: used only for logging

    Returns:
        The rectified article text (never raises; falls back to the cleaned article).
    """
    article, hints = split_article(ai_generated_content)
    if not source_content or not source_content.strip():
        return article

    edits: list[dict] = []
    stage = "propose"
    try:
        hint_edits, leftover = hints_to_edits(article, parse_hints(hints))
        hints_for_llm = (json.dumps(leftover, ensure_ascii=False, indent=1) if leftover else "(none)")             if (hint_edits or leftover) else (hints or "(none)")
        edits = propose_edits(source_content, article, hints_for_llm, hint_edits)
        have = {(e["find"], e["replace"]) for e in hint_edits}
        edits = hint_edits + [e for e in edits if (e["find"], e["replace"]) not in have]
        if USE_REVIEW:
            stage = "review"
            try:
                edits = review_edits(source_content, article, edits, hints)
            except Exception as e:  # review is an improvement, not a requirement
                print(f"  ! review failed for {article_id}: {e} (using first-pass edits)")
        stage = "apply"
        edits, dropped = filter_llm_edits(edits, source_content, article)
        edits = [_match_currency_style(article, e) for e in edits]
        rectified, log = apply_edits(article, edits)
        log += dropped
    except Exception as e:
        print(f"  ! {stage} failed for {article_id}: {e} (falling back to cleaned article)")
        return article

    try:
        EDIT_LOG_DIR.mkdir(parents=True, exist_ok=True)
        (EDIT_LOG_DIR / f"{article_id or 'article'}.json").write_text(
            json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass

    applied = sum(1 for x in log if x["status"].startswith("applied"))
    print(f"  {article_id}: {applied} edit(s) applied, {len(log) - applied} skipped")
    return rectified
