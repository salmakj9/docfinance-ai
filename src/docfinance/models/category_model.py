"""Modèle 1 en production : entraîne, enregistre et utilise le classifieur de catégories.

On garde la régression logistique : c'est le meilleur modèle sur les produits inédits
(macro-F1 0,768, voir category_compare), le plus rapide, et il donne une probabilité
qui sert de score de confiance.

    python -m docfinance.models.category_model      # entraîne et enregistre le modèle
"""

from functools import lru_cache

import joblib

from docfinance.data.amurd import load_amurd
from docfinance.models.category_baseline import build_model
from docfinance.paths import CATEGORY_MODEL

MODEL_NAME = "tfidf_logreg_amurd_v1"


def train_and_save() -> None:
    train, _ = load_amurd(merge_categories=True)
    model = build_model()
    model.fit(train["Item_Name"], train["class"])
    CATEGORY_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, CATEGORY_MODEL)
    print(f"Modèle enregistré : {CATEGORY_MODEL}")


@lru_cache(maxsize=1)
def load_model():
    if not CATEGORY_MODEL.exists():
        raise FileNotFoundError(
            f"{CATEGORY_MODEL} absent : lancez d'abord python -m docfinance.models.category_model")
    return joblib.load(CATEGORY_MODEL)


def predict_categories(names: list[str]) -> list[tuple[str, float]]:
    """(catégorie, probabilité) pour chaque nom d'article."""
    if not names:
        return []
    model = load_model()
    proba = model.predict_proba(names)
    classes = model.classes_
    best = proba.argmax(axis=1)
    return [(str(classes[b]), float(proba[i, b])) for i, b in enumerate(best)]


if __name__ == "__main__":
    train_and_save()
