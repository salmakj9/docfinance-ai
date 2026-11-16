"""Fige les partitions de test dans data/splits/test_ids.json.

À lancer UNE fois en semaine 1, puis commiter le fichier.
Règle du protocole : aucun élément listé ici n'est jamais utilisé à l'entraînement.

    python scripts/make_splits.py
"""

import hashlib
import json
from datetime import date

from docfinance.paths import AMURD_DIR, CORD_DIR, SROIE_DIR, TEST_IDS_FILE


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cord_split() -> dict | None:
    if not (CORD_DIR / "dataset_dict.json").exists():
        return None
    from datasets import load_from_disk

    test = load_from_disk(str(CORD_DIR))["test"]
    # CORD n'a pas d'identifiant : on garde l'index officiel dans la partition test
    return {"source": "naver-clova-ix/cord-v2, split 'test'", "n": len(test), "ids": list(range(len(test)))}


def amurd_split() -> dict | None:
    test_file = AMURD_DIR / "test.csv"
    if not test_file.exists():
        return None
    import pandas as pd

    n = len(pd.read_csv(test_file))
    return {"source": "AMuRD test.csv (fichier officiel)", "n": n, "sha256": sha256(test_file)}


def sroie_split() -> dict | None:
    test_dir = SROIE_DIR / "test"
    if not test_dir.exists():
        return None
    ids = sorted(p.stem for p in test_dir.rglob("*.jpg"))
    return {"source": "SROIE test (officiel)", "n": len(ids), "ids": ids}


def main() -> None:
    # Une partition déjà figée n'est JAMAIS modifiée ; on ajoute seulement celles qui manquent.
    splits = json.loads(TEST_IDS_FILE.read_text(encoding="utf-8")) if TEST_IDS_FILE.exists() else {}

    for name, fn in [("cord", cord_split), ("amurd", amurd_split), ("sroie", sroie_split)]:
        if name in splits:
            print(f"{name} : déjà figé le {splits[name]['frozen_on']}, inchangé.")
            continue
        result = fn()
        if result is None:
            print(f"{name} : données absentes, partition non figée (relancez après téléchargement).")
        else:
            result["frozen_on"] = date.today().isoformat()
            splits[name] = result
            print(f"{name} : {result['n']} éléments de test figés.")
    splits.setdefault("coru", "échantillon de test à figer après exploration (voir notebook)")

    TEST_IDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    TEST_IDS_FILE.write_text(json.dumps(splits, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nÉcrit : {TEST_IDS_FILE}  -> pensez à le commiter.")


if __name__ == "__main__":
    main()
