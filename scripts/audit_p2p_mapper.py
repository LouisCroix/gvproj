"""Offline diagnostics on the frozen four-category manifest. No model downloads."""
import json
import sys
from collections import Counter
from pathlib import Path

from transformers import CLIPTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adaptive_p2p import EditCase, alignment, cosine_window


def main():
    tokenizer = CLIPTokenizer.from_pretrained(ROOT / "tests/fixtures/tokenizer", local_files_only=True)
    manifest = ROOT / "results/pie_four_class_preflight/manifest.json"
    samples = json.loads(manifest.read_text(encoding="utf8"))["samples"]
    counts = Counter()
    for sample in samples:
        if sample["split"] != "test":
            continue
        case = EditCase(**sample["case"])
        mapper, changed, src, tgt = alignment(case, tokenizer)
        flags = ["total"]
        if len(changed) > 1:
            flags.append("multi_word")
        if len(src) != len(tgt):
            flags.append("unequal")
        if (mapper.sum(1) - 1).abs().max() > 1e-5:
            flags.append("row_error")
        # Exclude EOS and padding. Check the unchanged suffix after the last edit.
        suffix = len(tokenizer.encode(case.source_prompt)) - 2 - max(src)
        if any(mapper[max(src)+i, max(tgt)+i] != 1 for i in range(1, suffix+1)):
            flags.append("suffix_error")
        for group in ("all", sample["category"], "pilot" if sample["order"] < 4 else "remaining"):
            counts.update((group, flag) for flag in flags)
        if "unequal" in flags:
            print(sample["id"], sample["category"], sample["order"], len(src), len(tgt), flags)
    for group in ("all", "pilot", "remaining", "1", "5", "6", "7"):
        print(group, {k: v for (g, k), v in counts.items() if g == group})
    print("fixed weight sum", sum(.75 * cosine_window(i, 30, .4) for i in range(30)))


if __name__ == "__main__":
    main()
