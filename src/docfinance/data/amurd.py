"""Chargement et nettoyage d'AMuRD (catégories de produits pour le modèle 1).

Problèmes trouvés pendant l'exploration (notebook 02) :
- des articles sans catégorie (11 en train, 1 en test) : écartés ;
- une catégorie en double à cause de la casse ("Chips & crackers" / "Chips & Crackers") ;
- des petites catégories qui recouvrent une grande catégorie (ex. "Tea and Coffee",
  91 articles, contre "Tea, Coffee & Hot Drinks", 2 512 articles).

Les fusions ci-dessous sont des DÉCISIONS de projet : elles sont listées ici pour être
justifiées dans le rapport et validées avec l'encadrant.
"""

import re

import pandas as pd

from docfinance.paths import AMURD_DIR

# petite catégorie -> grande catégorie qui la contient
CATEGORY_MERGES = {
    "Chips & crackers": "Chips & Crackers",                                   # même nom, casse différente
    "Tea and Coffee": "Tea, Coffee & Hot Drinks",                             # 91 articles -> 2 512
    "Condiments, Dressings & Marinades": "Sauces, Dressings & Condiments",     # 80 -> 3 220
    "Sweets & Desserts": "Chocolates, Sweets & Desserts",                     # 143 -> 2 430
    "Fruits": "Vegetables & Fruits",                                          # 10 -> 2 379
    "Vegetables & Herbs": "Vegetables & Fruits",                              # 37 -> 2 379
    "Beef & Lamb Meat": "Beef & Processed Meat",                              # 5 -> 2 567 (à valider)
}


def _key(label: str) -> str:
    """Forme normalisée d'un nom de catégorie, pour repérer les doublons de casse ou d'espaces."""
    return re.sub(r"\s+", " ", label.strip().lower().replace(" and ", " & "))


def find_case_duplicates(labels: pd.Series) -> dict[str, list[str]]:
    """Groupes de catégories identiques à la casse, aux espaces ou au « and/& » près."""
    groups: dict[str, set[str]] = {}
    for label in labels.dropna().unique():
        groups.setdefault(_key(label), set()).add(label)
    return {k: sorted(v) for k, v in groups.items() if len(v) > 1}


def clean_labels(labels: pd.Series) -> pd.Series:
    """Applique les fusions de CATEGORY_MERGES."""
    return labels.replace(CATEGORY_MERGES)


def load_amurd(merge_categories: bool = True, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Charge train et test d'AMuRD : écarte les articles sans catégorie, puis fusionne les doublons."""
    frames = []
    for name in ("train_val.csv", "test.csv"):
        df = pd.read_csv(AMURD_DIR / name)
        dropped = int(df["class"].isna().sum())
        df = df.dropna(subset=["class"]).reset_index(drop=True)
        df["Item_Name"] = df["Item_Name"].fillna("").astype(str)
        if merge_categories:
            merged = int(df["class"].isin(CATEGORY_MERGES).sum())
            df["class"] = clean_labels(df["class"])
        if verbose:
            msg = f"{name} : {dropped} articles sans catégorie écartés"
            if merge_categories:
                msg += f", {merged} articles réaffectés par fusion de catégories"
            print(msg)
        frames.append(df)
    return frames[0], frames[1]
