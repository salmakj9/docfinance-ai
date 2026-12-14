"""Fait lire les tickets CORD par qwen2.5vl (2e méthode d'extraction) et enregistre les réponses.

Lent sur un ordinateur portable (environ 20 à 60 s par ticket) : le script reprend là où il
s'est arrêté si on l'interrompt (Ctrl + C) puis qu'on le relance.

    python scripts/run_vlm_extraction.py --split test --limit 3     # essai rapide
    python scripts/run_vlm_extraction.py --split test               # les 100 tickets de test

Ensuite : python -m docfinance.eval.extraction_eval --split test --method vlm
"""

import argparse
import json
import time

from datasets import load_from_disk

from docfinance.extraction.vlm import extract_vlm, vlm_model
from docfinance.paths import CORD_DIR, PROCESSED


def cache_path(split: str, model: str):
    return PROCESSED / "vlm_cache" / f"cord_{split}_{model.replace(':', '-')}.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    llm = vlm_model()
    split_dir = CORD_DIR / args.split
    dataset = load_from_disk(str(split_dir)) if (split_dir / "state.json").exists() \
        else load_from_disk(str(CORD_DIR))[args.split]
    n = min(args.limit or len(dataset), len(dataset))

    out = cache_path(args.split, llm.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["index"] for line in out.open(encoding="utf-8")}
    print(f"Modèle : {llm.model} — {len(done)} tickets déjà faits, {n - len(done & set(range(n)))} à faire")

    with out.open("a", encoding="utf-8") as f:
        for i in range(n):
            if i in done:
                continue
            example = dataset[i]
            start = time.perf_counter()
            try:
                fields, error = extract_vlm(example["image"], llm), None
            except Exception as exc:  # un ticket en erreur ne doit pas arrêter tout le lot
                fields, error = {}, str(exc)
            seconds = time.perf_counter() - start
            gt = json.loads(example["ground_truth"])
            f.write(json.dumps({"index": i, "image_id": gt["meta"]["image_id"], "model": llm.model,
                                "fields": fields, "seconds": round(seconds, 1), "error": error,
                                "gt_parse": gt["gt_parse"]}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i + 1}/{n}  {seconds:.0f} s  total={fields.get('total_price')}"
                  + (f"  ERREUR : {error}" if error else ""))
    print(f"\nRéponses enregistrées : {out}")


if __name__ == "__main__":
    main()
