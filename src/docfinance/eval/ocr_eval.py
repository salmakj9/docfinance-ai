"""Évaluation de l'OCR sur le test officiel CORD (100 reçus).

Référence : les mots annotés de CORD (`valid_line`). Les zones floutées par les auteurs
(nom du magasin, adresse) ne sont pas annotées : l'OCR peut y lire du texte en plus, ce qui
n'est pas compté comme une erreur dans les métriques de rappel.

Métriques par reçu :
- word_recall   : part des mots annotés retrouvés par l'OCR (au mot près, sans la casse)
- number_recall : idem, seulement pour les mots qui contiennent des chiffres (prix, quantités)
- total_found   : le montant total annoté apparaît-il dans le texte lu ? (prérequis de l'extraction)
- cer           : taux d'erreur caractère, en comparant les textes dans l'ordre de lecture

    python -m docfinance.eval.ocr_eval                          # 100 reçus, les 3 moteurs
    python -m docfinance.eval.ocr_eval --engines rapidocr       # un seul moteur
    python -m docfinance.eval.ocr_eval --limit 10               # essai rapide
"""

import argparse
import json
import re
import time
from collections import Counter

import pandas as pd
from datasets import load_from_disk

from docfinance.ocr import ENGINES, get_engine
from docfinance.ocr.preprocess import sharpness
from docfinance.paths import CORD_DIR, PROCESSED


def normalize(token: str) -> str:
    return token.lower().strip()


def digits(token: str) -> str:
    return re.sub(r"\D", "", token)


def reference_words(gt: dict) -> list[str]:
    """Mots annotés, dans l'ordre de lecture (ligne par ligne, de gauche à droite)."""
    words = [w for line in gt["valid_line"] for w in line["words"]]
    rows: dict[int, list[dict]] = {}
    for w in words:
        rows.setdefault(w["row_id"], []).append(w)
    ordered = sorted(rows.values(), key=lambda r: sum(w["quad"]["y1"] for w in r) / len(r))
    return [w["text"] for row in ordered for w in sorted(row, key=lambda w: w["quad"]["x1"])]


def edit_distance(a: str, b: str) -> int:
    """Distance de Levenshtein (programmation dynamique, mémoire linéaire)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def recall(reference: list[str], predicted: list[str]) -> float | None:
    if not reference:
        return None
    ref, pred = Counter(reference), Counter(predicted)
    return sum(min(n, pred[w]) for w, n in ref.items()) / sum(ref.values())


def total_value(gt: dict) -> str | None:
    total = gt["gt_parse"].get("total")
    total = total[0] if isinstance(total, list) and total else total
    if isinstance(total, dict) and isinstance(total.get("total_price"), str):
        return digits(total["total_price"]) or None
    return None


def evaluate_receipt(example: dict, ocr_fn) -> dict:
    gt = json.loads(example["ground_truth"])
    ref = [normalize(w) for w in reference_words(gt)]
    start = time.perf_counter()
    ocr = ocr_fn(example["image"])
    seconds = time.perf_counter() - start
    pred = [normalize(w.text) for w in ocr]

    ref_text, pred_text = " ".join(ref), " ".join(pred)
    total = total_value(gt)
    pred_digits = {digits(p) for p in pred}
    return {
        "image_id": gt["meta"]["image_id"],
        "word_recall": recall(ref, pred),
        "number_recall": recall([w for w in ref if digits(w)], [p for p in pred if digits(p)]),
        "total_found": (total in pred_digits) if total else None,
        "cer": edit_distance(ref_text, pred_text) / max(len(ref_text), 1),
        "mean_conf": sum(w.conf for w in ocr) / len(ocr) if ocr else 0.0,
        "sharpness": sharpness(example["image"]),
        "seconds": seconds,
        "n_ref_words": len(ref),
        "n_ocr_words": len(pred),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="nombre de reçus (défaut : 100)")
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=ENGINES)
    args = parser.parse_args()

    test = load_from_disk(str(CORD_DIR / "test")) if (CORD_DIR / "test").exists() else None
    if test is None:
        test = load_from_disk(str(CORD_DIR))["test"]
    if args.limit:
        test = test.select(range(min(args.limit, len(test))))

    rows = []
    for engine in args.engines:
        ocr_fn = get_engine(engine)
        for i, example in enumerate(test):
            row = evaluate_receipt(example, ocr_fn)
            row["engine"] = engine
            rows.append(row)
            print(f"\r{engine} : {i + 1}/{len(test)}", end="", flush=True)
        print()

    df = pd.DataFrame(rows)
    summary = (df.groupby("engine")[["word_recall", "number_recall", "total_found", "cer", "mean_conf", "seconds"]]
               .mean(numeric_only=False).round(3))
    summary["total_found"] = df.groupby("engine")["total_found"].apply(
        lambda s: round(s.dropna().astype(float).mean(), 3))
    print("\nMoyennes sur", len(test), "reçus :\n")
    print(summary.to_string())

    worst = df[df["engine"] == args.engines[-1]].nsmallest(5, "word_recall")
    print(f"\nReçus les plus mal lus par {args.engines[-1]} (pour l'analyse d'erreurs) :")
    print(worst[["image_id", "word_recall", "cer", "sharpness", "mean_conf"]].to_string(index=False))

    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED / "ocr_eval_per_receipt.csv", index=False)
    (PROCESSED / "ocr_eval_summary.json").write_text(summary.to_json(indent=2), encoding="utf-8")
    print(f"\nDétail par reçu : {PROCESSED / 'ocr_eval_per_receipt.csv'}")


if __name__ == "__main__":
    main()
