"""Remplit la base SQLite avec les reçus CORD traités par le pipeline.

Pour chaque reçu :
- montants (total, sous-total, taxe, espèces, monnaie) : OCR RapidOCR + extraction par règles ;
- articles : annotations CORD (l'extraction des lignes d'articles n'est pas encore faite),
  marqués items_source = 'annotation' ;
- catégorie de chaque article : modèle 1, avec « Non classé » sous le seuil de confiance ;
- contrôle de cohérence : les reçus incohérents sont marqués « a_verifier ».

Prérequis :
    python -m docfinance.models.category_model
    python scripts/run_ocr.py --split validation      (et/ou --split test)

    python scripts/build_db.py --splits validation test
"""

import argparse
import json

from docfinance.db.store import check_receipt, connect, insert_receipt, parse_amount, total_spent
from docfinance.extraction.rules import extract
from docfinance.models.category_model import MODEL_NAME, predict_categories
from docfinance.paths import DB_PATH, PROCESSED

# Sous ce seuil, la catégorie prédite est jugée trop incertaine (décalage de domaine :
# AMuRD = produits de supermarché, CORD = restaurants et boulangeries).
CONFIDENCE_THRESHOLD = 0.35
UNCLASSIFIED = "Non classé"


def menu_items(gt_parse: dict) -> list[dict]:
    menu = gt_parse.get("menu", [])
    menu = [menu] if isinstance(menu, dict) else menu
    items = []
    for it in menu:
        name = it.get("nm")
        if isinstance(name, list):
            name = " ".join(map(str, name))
        if not isinstance(name, str) or not name.strip():
            continue
        cnt = it.get("cnt") if isinstance(it.get("cnt"), str) else None
        price = it.get("price") if isinstance(it.get("price"), str) else None
        items.append({"name": name.strip(),
                      "quantity": parse_amount(cnt.upper().replace("X", "")) if cnt else None,
                      "price": parse_amount(price)})
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["validation", "test"],
                        choices=["train", "validation", "test"])
    args = parser.parse_args()

    con = connect()
    n_items = 0
    for split in args.splits:
        cache = PROCESSED / "ocr_cache" / f"cord_{split}_rapidocr.jsonl"
        if not cache.exists():
            print(f"{cache} absent : lancez python scripts/run_ocr.py --split {split}")
            continue
        for line in cache.open(encoding="utf-8"):
            rec = json.loads(line)
            fields = extract(rec["lines"])
            amounts = {k: parse_amount(v) for k, v in fields.items()}
            status, reason = check_receipt(amounts["total_price"], amounts["subtotal_price"],
                                           amounts["tax_price"], amounts["cashprice"],
                                           amounts["changeprice"])
            items = menu_items(rec["gt_parse"])
            for it, (cat, conf) in zip(items, predict_categories([i["name"] for i in items])):
                it["category"] = cat if conf >= CONFIDENCE_THRESHOLD else UNCLASSIFIED
                it["category_confidence"] = round(conf, 3)
                it["category_model"] = MODEL_NAME
            receipt = {
                "source": "cord", "source_ref": f"cord/{split}/{rec['index']}", "currency": "IDR",
                "total": amounts["total_price"], "subtotal": amounts["subtotal_price"],
                "tax": amounts["tax_price"], "cash": amounts["cashprice"], "change": amounts["changeprice"],
                "total_text": fields["total_price"], "extraction_method": "rules_v1",
                "items_source": "annotation", "check_status": status, "check_reason": reason,
                "ocr_text": "\n".join(seg["text"] for seg in rec["lines"]),
            }
            insert_receipt(con, receipt, items)
            n_items += len(items)
    con.commit()

    summary = total_spent(con)
    review = con.execute("SELECT COUNT(*) FROM receipts WHERE check_status = 'a_verifier'").fetchone()[0]
    unclassified = con.execute("SELECT COUNT(*) FROM items WHERE category = ?", (UNCLASSIFIED,)).fetchone()[0]
    total_items = con.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    print(f"Base : {DB_PATH}")
    print(f"{summary['receipts']} reçus avec total, {review} à vérifier")
    print(f"{total_items} articles, dont {unclassified} « {UNCLASSIFIED} » "
          f"(confiance < {CONFIDENCE_THRESHOLD})")


if __name__ == "__main__":
    main()
