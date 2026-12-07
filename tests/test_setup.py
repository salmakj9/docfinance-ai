"""Vérifie que l'environnement est bien installé : lancer `pytest`."""

import importlib

import pytest

REQUIRED = ["pandas", "numpy", "sklearn", "xgboost", "datasets", "cv2", "PIL", "matplotlib"]


@pytest.mark.parametrize("module", REQUIRED)
def test_library_installed(module):
    importlib.import_module(module)


def test_project_package():
    from docfinance.paths import ROOT

    assert (ROOT / "pyproject.toml").exists()


def test_case_duplicates_are_detected_and_merged():
    import pandas as pd

    from docfinance.data.amurd import CATEGORY_MERGES, clean_labels, find_case_duplicates

    labels = pd.Series(["Chips & Crackers", "Chips & crackers", "Water", "Tea and Coffee"])
    assert find_case_duplicates(labels) == {"chips & crackers": ["Chips & Crackers", "Chips & crackers"]}
    cleaned = clean_labels(labels)
    assert set(cleaned) == {"Chips & Crackers", "Water", "Tea, Coffee & Hot Drinks"}
    # une catégorie cible ne doit jamais être elle-même fusionnée ailleurs
    assert not set(CATEGORY_MERGES.values()) & set(CATEGORY_MERGES)


def test_ocr_metrics():
    from docfinance.eval.ocr_eval import edit_distance, recall

    assert edit_distance("total", "tota1") == 1
    assert edit_distance("", "abc") == 3
    assert recall(["total", "25.000", "25.000"], ["total", "25.000"]) == 2 / 3
    assert recall([], ["x"]) is None


def test_unknown_ocr_engine():
    from docfinance.ocr import get_engine

    with pytest.raises(ValueError):
        get_engine("inconnu")


def test_rule_extraction_on_a_simple_receipt():
    from docfinance.extraction.rules import digits, extract

    def seg(text, x, y):
        return {"text": text, "box": [x, y, 80, 20], "conf": 0.9}

    lines = [seg("1 EGG TART", 10, 100), seg("13,000", 300, 101),
             seg("Net Total", 10, 140), seg("13,000", 300, 141),
             seg("1Total", 10, 180), seg("14.300", 300, 182),      # OCR déformé + vrai total
             seg("Tunai", 10, 220), seg(".20.000", 300, 219),
             seg("Kembalian", 10, 260), seg("5,700", 300, 262)]
    result = {k: digits(v) for k, v in extract(lines).items()}
    assert result["total_price"] == "14300"      # le total le plus bas l'emporte
    assert result["cashprice"] == "20000"
    assert result["changeprice"] == "5700"
    assert result["tax_price"] is None


def test_parse_amount():
    from docfinance.db.store import parse_amount

    assert parse_amount("45,500") == 45500
    assert parse_amount("Rp.56.000") == 56000
    assert parse_amount("12,50") == 12.5
    assert parse_amount("-Rp34,363") == -34363
    assert parse_amount("TOTAL") is None
    assert parse_amount(None) is None


def test_database_roundtrip_and_checks():
    from docfinance.db.store import (check_receipt, connect, insert_receipt, receipt_detail,
                                     receipts_to_review, spend_by_category, total_spent)

    con = connect(":memory:")
    for ref, total, cash, change in [("r1", 20000, 50000, 30000), ("r2", 45500, 100000, 45500)]:
        status, reason = check_receipt(total, None, None, cash, change)
        rid = insert_receipt(con, {"source": "test", "source_ref": ref, "total": total, "cash": cash,
                                   "change": change, "extraction_method": "rules_v1",
                                   "items_source": "annotation", "check_status": status,
                                   "check_reason": reason},
                             [{"name": "ICED TEA", "price": total, "category": "Drinks"}])
    assert total_spent(con) == {"receipts": 2, "total": 65500}
    assert [r["source_ref"] for r in receipts_to_review(con)] == ["r2"]   # 100000 - 45500 != 45500
    assert spend_by_category(con)[0] == {"category": "Drinks", "items": 2, "amount": 65500}
    assert receipt_detail(con, rid)["items"][0]["name"] == "ICED TEA"
    # réinsérer le même reçu le remplace au lieu de le dupliquer
    insert_receipt(con, {"source": "test", "source_ref": "r1", "total": 1, "extraction_method": "x",
                         "items_source": "annotation", "check_status": "ok"}, [])
    assert total_spent(con)["receipts"] == 2


def test_category_baseline_runs_on_tiny_data():
    from docfinance.models.category_baseline import build_model

    names = ["lait centrale 1l", "lait jaouda 1l", "eau sidi ali", "eau ain saiss",
             "doliprane 1000", "doliprane 500"] * 3
    labels = ["Dairy", "Dairy", "Water", "Water", "Pharmacy", "Pharmacy"] * 3
    model = build_model()
    model.fit(names, labels)
    assert model.predict(["lait 1l"])[0] == "Dairy"
