"""Modèle 1 — baseline : catégorie d'un article de reçu à partir de son nom.

TF-IDF sur des n-grammes de caractères (robuste à l'arabe, à l'anglais et aux fautes d'OCR)
+ régression logistique. C'est la référence que les autres modèles devront battre.

    python -m docfinance.models.category_baseline
"""

import json

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline

from docfinance.paths import AMURD_DIR, PROCESSED


def load_amurd() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Charge AMuRD en écartant les articles sans catégorie (quelques lignes du fichier officiel)."""
    frames = []
    for name in ("train_val.csv", "test.csv"):
        df = pd.read_csv(AMURD_DIR / name)
        dropped = df["class"].isna().sum()
        if dropped:
            print(f"{name} : {dropped} articles sans catégorie écartés")
        df = df.dropna(subset=["class"]).reset_index(drop=True)
        df["Item_Name"] = df["Item_Name"].fillna("").astype(str)
        frames.append(df)
    return frames[0], frames[1]


def build_model():
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )


def main() -> None:
    train, test = load_amurd()
    model = build_model()
    model.fit(train["Item_Name"], train["class"])
    pred = model.predict(test["Item_Name"])

    results = {
        "model": "tfidf_char_2-4 + logistic_regression (class_weight=balanced)",
        "n_train": len(train),
        "n_test": len(test),
        "accuracy": round(accuracy_score(test["class"], pred), 4),
        "macro_f1": round(f1_score(test["class"], pred, average="macro"), 4),
        "weighted_f1": round(f1_score(test["class"], pred, average="weighted"), 4),
    }
    print(json.dumps(results, indent=2))
    print(classification_report(test["class"], pred, zero_division=0))

    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "category_baseline_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Résultats écrits dans {out}")


if __name__ == "__main__":
    main()
