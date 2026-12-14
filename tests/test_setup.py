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


def _agent_db():
    from docfinance.db.store import connect, insert_receipt

    con = connect(":memory:")
    data = [("r1", 20000, [("AVOCADO COFFEE", 20000, "Tea, Coffee & Hot Drinks")]),
            ("r2", 55000, [("NASI GORENG", 30000, "Non classé"), ("ICED TEA", 25000, "Non classé")])]
    for ref, total, items in data:
        insert_receipt(con, {"source": "t", "source_ref": ref, "total": total,
                             "extraction_method": "x", "items_source": "annotation",
                             "check_status": "ok", "ocr_text": " ".join(n for n, _, _ in items)},
                       [{"name": n, "price": p, "category": c} for n, p, c in items])
    con.commit()
    return con


def test_sql_tool_refuses_writes():
    from docfinance.agent.sql_tool import UnsafeSQLError, check_sql

    assert check_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    for bad in ["DELETE FROM items", "SELECT 1; DROP TABLE items", "PRAGMA table_info(items)",
                "ATTACH DATABASE 'x' AS y"]:
        with pytest.raises(UnsafeSQLError):
            check_sql(bad)


def test_rag_finds_receipt_and_abstains_off_topic():
    from docfinance.agent.llm import FakeLLM
    from docfinance.agent.rag import ABSTAIN, ReceiptIndex, answer

    index = ReceiptIndex(_agent_db())
    assert index.search("Quel ticket contient un nasi goreng ?")[0].receipt_id == 2
    llm = FakeLLM(lambda m, j: "Le nasi goreng est sur le [ticket 2].")
    out = answer("Où ai-je mangé un nasi goreng ?", index, llm)
    assert out["sources"] == [2] and not out["abstained"]
    out = answer("Quel temps fera-t-il demain ?", index, llm)
    assert out["answer"] == ABSTAIN and out["sources"] == [] and llm.calls[-1][0]["content"].count("nasi") >= 1


def test_agent_routes_and_computes_with_sql():
    import json as _json

    from docfinance.agent.graph import ask, build_agent
    from docfinance.agent.llm import FakeLLM

    def respond(messages, json_mode):
        p = messages[-1]["content"]
        if "aiguilles" in p:
            q = p.split("Question : ")[-1]
            return _json.dumps({"route": "sql" if "total" in q else "hors_sujet"})
        if "Écris UNE requête" in p:
            return _json.dumps({"sql": "SELECT SUM(total) AS total FROM receipts"})
        return "Vous avez dépensé 75 000 IDR."

    agent = build_agent(FakeLLM(respond), _agent_db())
    out = ask(agent, "Combien ai-je dépensé au total ?")
    assert out["route"] == "sql" and out["sql_result"]["rows"] == [[75000.0]]
    out = ask(agent, "Quelle est la météo ?")
    assert out["route"] == "hors_sujet" and out["sources"] == []


def test_invented_citations_are_removed():
    from docfinance.agent.graph import drop_invented_citations

    text = "Il y a 3 tickets au-dessus de 500 000 IDR. Ce sont [ticket 1] et [ticket 2]."
    assert drop_invented_citations(text, []) == "Il y a 3 tickets au-dessus de 500 000 IDR."
    assert drop_invented_citations("Le plus cher est [ticket 42].", [42]) == "Le plus cher est [ticket 42]."


def test_vlm_extraction_parses_model_json():
    from PIL import Image

    from docfinance.agent.llm import FakeLLM
    from docfinance.extraction.vlm import extract_vlm

    reply = '```json\n{"total_price": "45,500", "subtotal_price": null, "tax_price": "null", ' \
            '"cashprice": "50,000", "changeprice": "4,500", ' \
            '"items": [{"name": "EGG TART", "quantity": "1", "price": "13,000"}, {"name": ""}]}\n```'
    llm = FakeLLM(lambda messages, json_mode: reply)
    out = extract_vlm(Image.new("RGB", (2000, 3000), "white"), llm, with_items=True)
    assert out["total_price"] == "45,500" and out["subtotal_price"] is None and out["tax_price"] is None
    assert out["items"] == [{"name": "EGG TART", "quantity": "1", "price": "13,000"}]
    message = llm.calls[0][0]
    assert message["images"] and "items" in message["content"]       # l'image est bien envoyée
    llm_bad = FakeLLM(lambda messages, json_mode: "Je ne peux pas lire ce ticket.")
    assert extract_vlm(Image.new("RGB", (10, 10)), llm_bad)["total_price"] is None


def test_numbers_in_answers():
    from docfinance.eval.agent_eval import numbers_in

    assert 16707977 in [round(v) for v in numbers_in("Total : 16 707 976,73 IDR")]
    assert 1106618 in numbers_in("Thé et café : 1,106,618 IDR")
    assert 33 in numbers_in("33 tickets sont à vérifier")
    assert 16457721 in numbers_in("s'élève à IDR 16 457 721.0.")


def test_category_baseline_runs_on_tiny_data():
    from docfinance.models.category_baseline import build_model

    names = ["lait centrale 1l", "lait jaouda 1l", "eau sidi ali", "eau ain saiss",
             "doliprane 1000", "doliprane 500"] * 3
    labels = ["Dairy", "Dairy", "Water", "Water", "Pharmacy", "Pharmacy"] * 3
    model = build_model()
    model.fit(names, labels)
    assert model.predict(["lait 1l"])[0] == "Dairy"
