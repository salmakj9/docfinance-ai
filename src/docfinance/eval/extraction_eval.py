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
    python -m docfinance.eval.extraction_eval --split test --method vlm   # 2e méthode (qwen2.5vl)
    python -m docfinance.eval.extraction_eval --split test --method compare  # les deux, mêmes tickets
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
    parser.add_argument("--method", choices=["rules", "vlm", "compare"], default="rules")
    parser.add_argument("--vlm-model", default="qwen2.5vl:7b")
    args = parser.parse_args()

    ocr = load_ocr(args.split)
    vlm = load_vlm(args.split, args.vlm_model) if args.method != "rules" else {}
    if args.method != "rules" and not vlm:
        raise SystemExit("Aucune réponse du modèle vision : lancez d'abord scripts/run_vlm_extraction.py")
    # Comparaison juste : les deux méthodes sur exactement les mêmes tickets
    indexes = sorted(vlm) if args.method != "rules" else sorted(ocr)
    methods = {"rules": ["rules"], "vlm": ["vlm"], "compare": ["rules", "vlm"]}[args.method]

    for method in methods:
        df = score(method, indexes, ocr, vlm)
        table = summarize(df)
        title = "règles (RapidOCR + règles)" if method == "rules" else f"modèle vision ({args.vlm_model})"
        print(f"\nExtraction par {title} — CORD {args.split} ({len(indexes)} reçus)\n")
        print(table.to_string())
        if method == "vlm":
            secs = [vlm[i]["seconds"] for i in indexes]
            errors = sum(1 for i in indexes if vlm[i].get("error"))
            print(f"\nTemps moyen par ticket : {sum(secs) / len(secs):.1f} s — erreurs : {errors}")
        PROCESSED.mkdir(parents=True, exist_ok=True)
        tag = f"extraction_{method}_{args.split}"
        df.to_csv(PROCESSED / f"{tag}_details.csv", index=False)
        table.to_json(PROCESSED / f"{tag}_summary.json", indent=2, force_ascii=False)
        print(f"Erreurs détaillées : {PROCESSED / f'{tag}_details.csv'}")


def load_ocr(split: str) -> dict:
    cache = PROCESSED / "ocr_cache" / f"cord_{split}_rapidocr.jsonl"
    return {r["index"]: r for r in map(json.loads, cache.open(encoding="utf-8"))}


def load_vlm(split: str, model: str) -> dict:
    cache = PROCESSED / "vlm_cache" / f"cord_{split}_{model.replace(':', '-')}.jsonl"
    if not cache.exists():
        return {}
    return {r["index"]: r for r in map(json.loads, cache.open(encoding="utf-8"))}


def score(method: str, indexes: list[int], ocr: dict, vlm: dict) -> pd.DataFrame:
    rows = []
    for i in indexes:
        rec = ocr[i]
        pred = extract(rec["lines"]) if method == "rules" else vlm[i]["fields"]
        ocr_numbers = {digits(seg["text"]) for seg in rec["lines"]} | {
            digits(tok) for seg in rec["lines"] for tok in seg["text"].split()}
        for field in FIELDS:
            gold, guess = gt_value(rec["gt_parse"], field), digits(pred.get(field))
            rows.append({"image_id": rec["image_id"], "field": field, "gold": gold, "pred": guess,
                         "tp": gold is not None and guess == gold,
                         "fp": guess is not None and guess != gold,
                         "fn": gold is not None and guess != gold,
                         "in_ocr": gold is not None and gold in ocr_numbers})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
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
    return pd.DataFrame(table).set_index("champ")


if __name__ == "__main__":
    main()
