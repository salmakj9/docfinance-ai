"""Télécharge les datasets du projet dans data/raw/.

Usage :
    python scripts/download_data.py              # tout
    python scripts/download_data.py --only cord amurd

SROIE ne se télécharge pas automatiquement : le script affiche la marche à suivre.
"""

import argparse
import subprocess
import sys

from docfinance.paths import AMURD_DIR, CORD_DIR, CORU_DIR, SROIE_DIR


def download_cord() -> None:
    """CORD v2 : 1 000 reçus (800 train, 100 validation, 100 test)."""
    from datasets import load_dataset

    if (CORD_DIR / "dataset_dict.json").exists():
        print("CORD : déjà présent, ignoré.")
        return
    print("CORD : téléchargement depuis Hugging Face (environ 2 Go)...")
    ds = load_dataset("naver-clova-ix/cord-v2")
    ds.save_to_disk(str(CORD_DIR))
    print(f"CORD : OK -> {CORD_DIR}  {ds}")


def download_amurd() -> None:
    """AMuRD : 47 720 articles de reçus classés en 44 catégories (licence CC BY-NC 4.0)."""
    if (AMURD_DIR / "train_val.csv").exists():
        print("AMuRD : déjà présent, ignoré.")
        return
    print("AMuRD : clonage du dépôt GitHub...")
    subprocess.run(
        ["git", "clone", "--depth", "1",
         "https://github.com/Update-For-Integrated-Business-AI/AMuRD.git", str(AMURD_DIR)],
        check=True,
    )
    print(f"AMuRD : OK -> {AMURD_DIR}")


def download_coru() -> None:
    """CORU / ReceiptSense : reçus arabe-anglais. On ne prend que la partie extraction (Receipt/)."""
    from huggingface_hub import snapshot_download

    if CORU_DIR.exists() and any(CORU_DIR.iterdir()):
        print("CORU : déjà présent, ignoré.")
        return
    print("CORU : téléchargement de la partie Receipt depuis Hugging Face...")
    try:
        snapshot_download(
            repo_id="abdoelsayed/CORU",
            repo_type="dataset",
            # Partie test seulement : le dossier Receipt complet dépasse 9 Go
            allow_patterns=["README.md", "Receipt/test.json", "Receipt/test.zip", "Receipt/labels.txt"],
            local_dir=str(CORU_DIR),
        )
        print(f"CORU : OK -> {CORU_DIR}")
    except Exception as exc:  # la structure du dépôt peut changer
        print(f"CORU : échec ({exc}).")
        print("  Ouvrez https://huggingface.co/datasets/abdoelsayed/CORU et vérifiez les dossiers disponibles.")


def explain_sroie() -> None:
    SROIE_DIR.mkdir(parents=True, exist_ok=True)
    print("SROIE : téléchargement manuel.")
    print("  1. Récupérez SROIE (ICDAR 2019, tâche 3 : extraction d'informations clés)")
    print("     depuis la page officielle de la compétition (inscription gratuite).")
    print(f"  2. Décompressez les dossiers train et test dans : {SROIE_DIR}")


SOURCES = {"cord": download_cord, "amurd": download_amurd, "coru": download_coru, "sroie": explain_sroie}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=SOURCES, help="datasets à télécharger")
    args = parser.parse_args()

    failed = []
    for name in args.only or SOURCES:
        try:
            SOURCES[name]()
        except Exception as exc:
            print(f"{name.upper()} : ERREUR -> {exc}")
            failed.append(name)
    if failed:
        print(f"\nÀ relancer : python scripts/download_data.py --only {' '.join(failed)}")
        sys.exit(1)
    print("\nTerminé.")


if __name__ == "__main__":
    main()
