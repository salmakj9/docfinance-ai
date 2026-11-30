"""Modèle 1 — baseline : catégorie d'un article de reçu à partir de son nom.

TF-IDF sur des n-grammes de caractères (robuste à l'arabe, à l'anglais et aux fautes d'OCR)
+ régression logistique. C'est la référence que les autres modèles devront battre.

    python -m docfinance.models.category_baseline              # catégories nettoyées
    python -m docfinance.models.category_baseline --compare    # avant / après nettoyage
"""

import argparse
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline

from docfinance.data.amurd import load_amurd
from docfinance.paths import PROCESSED


def build_model():
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )


def evaluate(merge_categories: bool, report: bool = False) -> dict:
    train, test = load_amurd(merge_categories=merge_categories)
    model = build_model()
    model.fit(train["Item_Name"], train["class"])
    pred = model.predict(test["Item_Name"])
    if report:
        print(classification_report(test["class"], pred, zero_division=0))
    return {
        "categories": "nettoyées" if merge_categories else "brutes",
        "n_classes_train": int(train["class"].nunique()),
        "n_classes_test": int(test["class"].nunique()),
        "n_train": len(train),
        "n_test": len(test),
        "accuracy": round(accuracy_score(test["class"], pred), 4),
        "macro_f1": round(f1_score(test["class"], pred, average="macro"), 4),
        "weighted_f1": round(f1_score(test["class"], pred, average="weighted"), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true", help="compare catégories brutes et nettoyées")
    args = parser.parse_args()

    runs = [False, True] if args.compare else [True]
    results = [evaluate(merge, report=not args.compare) for merge in runs]
    for r in results:
        r["model"] = "tfidf_char_2-4 + logistic_regression (class_weight=balanced)"
        print(json.dumps(r, ensure_ascii=False, indent=2))

    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "category_baseline_results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Résultats écrits dans {out}")


if __name__ == "__main__":
    main()
