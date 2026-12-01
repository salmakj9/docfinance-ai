"""Lance RapidOCR une fois sur une partition de CORD et enregistre le résultat.

L'extraction se développe ensuite sur ce cache, en quelques secondes au lieu de plusieurs minutes.

    python scripts/run_ocr.py --split validation
    python scripts/run_ocr.py --split test
"""

import argparse
import json

from datasets import load_from_disk

from docfinance.ocr.rapid_ocr import run_lines
from docfinance.paths import CORD_DIR, PROCESSED


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "validation", "test"], required=True)
    args = parser.parse_args()

    split_dir = CORD_DIR / args.split
    dataset = load_from_disk(str(split_dir)) if split_dir.exists() and (split_dir / "state.json").exists() \
        else load_from_disk(str(CORD_DIR))[args.split]

    out = PROCESSED / "ocr_cache" / f"cord_{args.split}_rapidocr.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i, example in enumerate(dataset):
            gt = json.loads(example["ground_truth"])
            record = {"index": i, "image_id": gt["meta"]["image_id"],
                      "width": example["image"].width, "height": example["image"].height,
                      "lines": run_lines(example["image"]), "gt_parse": gt["gt_parse"]}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"\r{args.split} : {i + 1}/{len(dataset)}", end="", flush=True)
    print(f"\nÉcrit : {out}")


if __name__ == "__main__":
    main()
