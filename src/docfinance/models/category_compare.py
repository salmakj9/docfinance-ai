"""Modèle 1 — comparaison de plusieurs classifieurs sur les catégories AMuRD nettoyées.

Chaque modèle est mesuré sur :
- le test officiel complet ;
- le sous-ensemble « inédit » : articles dont le nom n'apparaît jamais dans le train
  (environ 2/3 du test). C'est la mesure honnête de la généralisation.

    python -m docfinance.models.category_compare
    python -m docfinance.models.category_compare --models logreg svm
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from docfinance.data.amurd import load_amurd
from docfinance.paths import PROCESSED

SEED = 42


def tfidf(max_features=None):
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2,
                           sublinear_tf=True, max_features=max_features)


MODELS = {
    "logreg": lambda: make_pipeline(
        tfidf(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "svm": lambda: make_pipeline(
        tfidf(), LinearSVC(C=0.5, class_weight="balanced", random_state=SEED)),
    "random_forest": lambda: make_pipeline(
        tfidf(max_features=20000),
        RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                               n_jobs=-1, random_state=SEED)),
    "xgboost": lambda: make_pipeline(
        tfidf(max_features=20000),
        XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.2, tree_method="hist",
                      n_jobs=-1, random_state=SEED, eval_metric="mlogloss")),
}


def norm(names: pd.Series) -> pd.Series:
    return names.astype(str).str.lower().str.strip()


def scores(y_true, y_pred) -> dict:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = parser.parse_args()

    train, test = load_amurd(merge_categories=True)
    unseen = ~norm(test["Item_Name"]).isin(set(norm(train["Item_Name"])))
    print(f"Test : {len(test)} articles, dont {unseen.sum()} inédits ({unseen.mean():.0%})\n")

    # XGBoost demande des étiquettes numériques consécutives : l'encodeur n'apprend que les
    # catégories du train. Une catégorie présente seulement dans le test (« Home Textile »)
    # ne peut jamais être prédite : elle compte comme une erreur, ce qui est honnête.
    encoder = LabelEncoder().fit(train["class"])
    y_train = encoder.transform(train["class"])
    test_only = sorted(set(test["class"]) - set(encoder.classes_))
    if test_only:
        print(f"Catégories absentes du train, impossibles à prédire : {test_only}\n")

    results = []
    for name in args.models:
        model = MODELS[name]()
        start = time.perf_counter()
        model.fit(train["Item_Name"], y_train)
        fit_s = time.perf_counter() - start
        pred = encoder.inverse_transform(np.asarray(model.predict(test["Item_Name"])).ravel())

        row = {"model": name, "fit_seconds": round(fit_s, 1)}
        row.update({f"all_{k}": v for k, v in scores(test["class"], pred).items()})
        row.update({f"unseen_{k}": v for k, v in scores(test["class"][unseen], pred[unseen]).items()})
        results.append(row)
        print(f"{name:14s} macro-F1 {row['all_macro_f1']:.3f} (inédits {row['unseen_macro_f1']:.3f})"
              f"  accuracy {row['all_accuracy']:.3f}  [{fit_s:.0f} s]")

    table = pd.DataFrame(results).set_index("model")
    print("\n", table.to_string())

    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "category_compare_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nRésultats écrits dans {out}")


if __name__ == "__main__":
    main()
