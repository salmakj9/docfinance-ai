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


def test_category_baseline_runs_on_tiny_data():
    from docfinance.models.category_baseline import build_model

    names = ["lait centrale 1l", "lait jaouda 1l", "eau sidi ali", "eau ain saiss",
             "doliprane 1000", "doliprane 500"] * 3
    labels = ["Dairy", "Dairy", "Water", "Water", "Pharmacy", "Pharmacy"] * 3
    model = build_model()
    model.fit(names, labels)
    assert model.predict(["lait 1l"])[0] == "Dairy"
