"""
Evaluate rectified articles against the 10 human-edited references.

Usage:
    python evaluate.py              # compare rectified_articles/ with reference_rectified/
    python evaluate.py --show-diff  # also print the remaining word-level differences

Metrics (all word-level, whitespace-insensitive):
  - exact      : output identical to the human reference
  - sim_ai     : similarity(AI article, reference)   -> the "do nothing" baseline
  - sim_out    : similarity(our output, reference)   -> should be close to 1.0
  - gold_fixed : share of the human's edit hunks that our output reproduces exactly
  - extra_words: words we changed that the human did NOT change (over-editing, lower is better)
"""
import argparse
import difflib
import json
import re
import sys
from pathlib import Path

from rectification_system import clean_article

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).parent


def words(text: str):
    return re.findall(r"\S+", text)


def hunks(a, b):
    """Word-level edit hunks turning a into b: list of (i1, i2, replacement_words)."""
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    return [(i1, i2, tuple(b[j1:j2])) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]


def changed_positions(hs):
    pos = set()
    for i1, i2, rep in hs:
        pos.update(range(i1, i2) if i2 > i1 else [i1 - 0.5])
    return pos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref-dir", default="reference_rectified")
    parser.add_argument("--out-dir", default="rectified_articles")
    parser.add_argument("--show-diff", action="store_true")
    args = parser.parse_args()

    mapping = json.loads((ROOT / "article_mapping.json").read_text(encoding="utf-8"))
    rows = []
    for item in mapping:
        ref_path = ROOT / args.ref_dir / f"{item['article_id']}.txt"
        out_path = ROOT / args.out_dir / f"{item['article_id']}.txt"
        if not ref_path.exists():
            continue
        if not out_path.exists():
            print(f"{item['article_id']}: missing output")
            continue
        ai = words(clean_article((ROOT / item["ai_generated_file"]).read_text(encoding="utf-8")))
        ref = words(ref_path.read_text(encoding="utf-8"))
        out = words(out_path.read_text(encoding="utf-8"))

        gold = hunks(ai, ref)
        pred = hunks(ai, out)
        pred_set = set(pred)
        gold_fixed = sum(1 for h in gold if h in pred_set)
        extra = changed_positions(pred) - changed_positions(gold)

        row = {
            "id": item["article_id"],
            "exact": out == ref,
            "sim_ai": difflib.SequenceMatcher(a=ai, b=ref, autojunk=False).ratio(),
            "sim_out": difflib.SequenceMatcher(a=out, b=ref, autojunk=False).ratio(),
            "gold": len(gold),
            "fixed": gold_fixed,
            "extra": len(extra),
        }
        rows.append(row)
        print(f"{row['id']}  exact={str(row['exact']):5}  sim_ai={row['sim_ai']:.4f}  "
              f"sim_out={row['sim_out']:.4f}  gold_fixed={gold_fixed}/{len(gold)}  extra_words={len(extra)}")

        if args.show_diff and out != ref:
            sm = difflib.SequenceMatcher(a=out, b=ref, autojunk=False)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == "equal":
                    continue
                ctx = " ".join(out[max(0, i1 - 6):i1])
                print(f"    ...{ctx} [OURS: {' '.join(out[i1:i2])}] [REF: {' '.join(ref[j1:j2])}]")

    if rows:
        n = len(rows)
        print("-" * 70)
        print(f"articles={n}  exact={sum(r['exact'] for r in rows)}/{n}  "
              f"mean sim_ai={sum(r['sim_ai'] for r in rows)/n:.4f}  "
              f"mean sim_out={sum(r['sim_out'] for r in rows)/n:.4f}  "
              f"gold_fixed={sum(r['fixed'] for r in rows)}/{sum(r['gold'] for r in rows)}  "
              f"extra_words={sum(r['extra'] for r in rows)}")


if __name__ == "__main__":
    main()
