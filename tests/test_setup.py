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


def test_category_baseline_runs_on_tiny_data():
    from docfinance.models.category_baseline import build_model

    names = ["lait centrale 1l", "lait jaouda 1l", "eau sidi ali", "eau ain saiss",
             "doliprane 1000", "doliprane 500"] * 3
    labels = ["Dairy", "Dairy", "Water", "Water", "Pharmacy", "Pharmacy"] * 3
    model = build_model()
    model.fit(names, labels)
    assert model.predict(["lait 1l"])[0] == "Dairy"
