"""Offline replay for Yuliang-Liu/MultimodalOCR at f9545f5 or its patched checkout.

From the repository root run python /path/to/check_markdown.py. Requires
lxml, numpy, tqdm, rapidfuzz and markdown-it-py. Add --controls with lynxteds
and nltk installed to verify every original table/document score without CDM.
Only reads the two Public example_eval files. No inference, TeX, or image input.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

from markdown_it import MarkdownIt

ROOT = Path("OCRBench_v2_2")
sys.path.insert(0, str((ROOT / "eval_scripts").resolve()))
import TEDS_metric as metric

PINS = {
    "Muse-Glimmer-1.5-30B": "6b3f1b79531bfaef878f489c50c57e9be35be715cea18db7baf394d8ac010534",
    "Qwen4-35B-A3B": "0a32badf097e9e11a7d75b385f38e56924153f6653e8453767cb6c0933e8f570",
}
teds = metric.TEDS()
md = MarkdownIt("commonmark").enable("table")


def remove_optional_pipes(text):
    lines = text.splitlines()
    indices = [i for i, s in enumerate(lines) if s.strip().startswith("|") and s.strip().endswith("|")]
    if len(indices) < 4:
        return None
    assert indices == list(range(indices[0], indices[-1] + 1))
    block = "\n".join(lines[i] for i in indices)
    # Keep header, separator, last row, blank final cells and surrounding prose unchanged.
    for i in indices[2:-1]:
        row = lines[i].rstrip()[:-1]
        if not row.rstrip().endswith("|"):
            lines[i] = row
    after = "\n".join(lines[i] for i in indices)
    assert block != after
    expected = md.render(block)
    assert expected.count("<tr>") == len(indices) - 1
    assert md.render(after) == expected
    return "\n".join(lines)


def score(text, row):
    if row["category"].startswith("document parsing "):
        lang = row["category"].split()[-1]
        return max(metric.doc_parsing_evaluation(text, gt, lang=lang) for gt in row["answer"])
    parse = metric.convert_markdown_table_to_html if row["eval_rule"] == "table_teds_markdown" else metric.extract_html_tables_str
    return max(teds.evaluate(parse(text), parse(gt)) for gt in row["answer"])


def replay(controls):
    stats = Counter()
    verified = skipped = 0
    for model, digest in PINS.items():
        data = (ROOT / "example_eval" / f"{model}.json").read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
        for row in json.loads(data):
            document = row["category"].startswith("document parsing ")
            if not document and not row["category"].startswith("table parsing "):
                continue
            if document:
                bodies = (metric._extract_doc_tables_and_strip(gold)[1] for gold in row["answer"])
                if any(metric._extract_doc_formulas_and_strip(rest)[0] for rest in bodies):
                    skipped += 1
                    continue
            if controls:
                actual = score(row["predict"], row)
                assert math.isclose(actual, row["score"], abs_tol=1e-9, rel_tol=0)
                verified += 1

            # Select outputs containing a Markdown table scored against a reference table.
            if document and not any("<table" in gold.lower() for gold in row["answer"]):
                continue
            if not document and row["eval_rule"] != "table_teds_markdown":
                continue
            text = row["predict"]
            changed = remove_optional_pipes(text)
            if changed is None:
                continue
            original = score(text, row)
            assert math.isclose(original, row["score"], abs_tol=1e-12, rel_tol=0)
            modified = score(changed, row)
            delta = modified - original
            stats["unchanged" if abs(delta) < 1e-12 else "higher" if delta > 0 else "lower"] += 1
            print(f"{model:24s} {row['index']:>4s}  {original:.9f} -> {modified:.9f}")
    assert sum(stats.values()) == 10
    print(dict(stats))
    if controls:
        assert (verified, skipped) == (538, 34)
        print(f"Original scores reproduced: {verified}. Formula-bearing documents skipped: {skipped}.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the replay.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true")
    replay(parser.parse_args().controls)
