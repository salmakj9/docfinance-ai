"""Évaluation de l'extraction sur CORD (F1 par champ), à partir du cache OCR.

Prérequis : python scripts/run_ocr.py --split validation   (et --split test pour la mesure finale)

Comptage par reçu et par champ (montants comparés chiffre par chiffre) :
- vrai positif  : valeur prédite = valeur annotée
- faux positif  : valeur prédite alors qu'elle est fausse ou que le champ n'est pas annoté
- faux négatif  : champ annoté mais non trouvé ou faux
« plafond OCR » = part des valeurs annotées présentes quelque part dans le texte lu :
aucune règle ne peut faire mieux sans un meilleur OCR.

    python -m docfinance.eval.extraction_eval --split validation   # pour développer les règles
    python -m docfinance.eval.extraction_eval --split test         # mesure finale, une seule fois
"""

import argparse
import json

import pandas as pd

from docfinance.extraction.rules import FIELDS, digits, extract
from docfinance.paths import PROCESSED

GT_GROUP = {"total_price": "total", "cashprice": "total", "changeprice": "total",
            "subtotal_price": "sub_total", "tax_price": "sub_total"}


def gt_value(gt_parse: dict, field: str) -> str | None:
    group = gt_parse.get(GT_GROUP[field])
    group = group[0] if isinstance(group, list) and group else group
    value = group.get(field) if isinstance(group, dict) else None
    return digits(value) if isinstance(value, str) else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()

    cache = PROCESSED / "ocr_cache" / f"cord_{args.split}_rapidocr.jsonl"
    records = [json.loads(line) for line in cache.open(encoding="utf-8")]

    rows = []
    for rec in records:
        pred = extract(rec["lines"])
        ocr_numbers = {digits(seg["text"]) for seg in rec["lines"]} | {
            digits(tok) for seg in rec["lines"] for tok in seg["text"].split()}
        for field in FIELDS:
            gold, guess = gt_value(rec["gt_parse"], field), digits(pred[field])
            rows.append({"image_id": rec["image_id"], "field": field, "gold": gold, "pred": guess,
                         "tp": gold is not None and guess == gold,
                         "fp": guess is not None and guess != gold,
                         "fn": gold is not None and guess != gold,
                         "in_ocr": gold is not None and gold in ocr_numbers})
    df = pd.DataFrame(rows)

    table = []
    for field in FIELDS + ["TOUS"]:
        sub = df if field == "TOUS" else df[df["field"] == field]
        tp, fp, fn = sub["tp"].sum(), sub["fp"].sum(), sub["fn"].sum()
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        n_gold = sub["gold"].notna().sum()
        table.append({"champ": field, "annotés": int(n_gold),
                      "précision": round(p, 3), "rappel": round(r, 3),
                      "F1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
                      "plafond_OCR": round(sub["in_ocr"].sum() / n_gold, 3) if n_gold else None})
    table = pd.DataFrame(table).set_index("champ")
    print(f"Extraction par règles — CORD {args.split} ({len(records)} reçus)\n")
    print(table.to_string())

    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED / f"extraction_rules_{args.split}_details.csv", index=False)
    table.to_json(PROCESSED / f"extraction_rules_{args.split}_summary.json", indent=2, force_ascii=False)
    print(f"\nErreurs détaillées : {PROCESSED / f'extraction_rules_{args.split}_details.csv'}")


if __name__ == "__main__":
    main()
