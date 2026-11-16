# DocFinance AI

Assistant intelligent de gestion des notes de frais : extraction de reçus, classification des dépenses, détection d'anomalies et agent IA.
PFA 2026–2027, EMSI, filière IA & Data (IADB), sujet PFA-02 étendu.

## Installation

Python 3.10 ou plus récent est requis (3.11 recommandé).

**macOS** (terminal zsh, depuis le dossier du projet) :

```bash
zsh setup_mac.sh
source .venv/bin/activate
```

**Windows** (PowerShell, depuis le dossier du projet) :

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   # une seule fois
.\setup_windows.ps1
.\.venv\Scripts\Activate.ps1
```

Le script crée l'environnement `.venv`, installe `requirements.txt`, installe le projet (`pip install -e .`), ajoute le noyau Jupyter « Python (docfinance) », copie `.env.example` en `.env` et lance les tests.

Les bibliothèques lourdes (PyTorch, OCR, LangGraph, FastAPI…) sont dans `requirements-later.txt`, à installer quand vous en aurez besoin : `pip install -r requirements-later.txt`.

## Données

```bash
python scripts/download_data.py          # télécharge CORD, AMuRD, CORU
python scripts/make_splits.py            # fige les partitions de test
```

| Dataset | Contenu | Rôle | Licence |
| --- | --- | --- | --- |
| [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) | 1 000 reçus (800 / 100 / 100) | Extraction, modèle 2 | À vérifier sur la fiche |
| [AMuRD](https://github.com/Update-For-Integrated-Business-AI/AMuRD) | 47 720 articles, 44 catégories | Modèle 1 (catégories) | CC BY-NC 4.0 (non commercial) |
| [CORU](https://huggingface.co/datasets/abdoelsayed/CORU) | Reçus arabe-anglais | Généralisation n°2 | MIT d'après sa fiche |
| SROIE (ICDAR 2019) | Environ 1 000 reçus en anglais | Généralisation n°1 | Usage recherche, téléchargement manuel |

Les données (`data/raw`, `data/processed`) ne sont pas commitées. Le fichier `data/splits/test_ids.json` **est** commité : il fige les partitions de test.

## Règles du projet

1. Une partition de test figée n'est jamais modifiée ni utilisée à l'entraînement.
2. Les questions d'évaluation sont écrites avant de voir les sorties du système.
3. Toutes les méthodes d'un même module sont comparées sur le même test.
4. Aucune clé ou token dans Git : tout va dans `.env`.

## Structure

```
docfinance-ai/
├── data/
│   ├── raw/           # datasets téléchargés (non commités)
│   ├── processed/     # données transformées, résultats (non commités)
│   └── splits/        # partitions de test figées (commitées)
├── notebooks/
│   ├── 01_exploration_cord.ipynb
│   └── 02_exploration_amurd.ipynb
├── scripts/
│   ├── download_data.py
│   └── make_splits.py
├── src/docfinance/
│   ├── paths.py
│   └── models/category_baseline.py   # modèle 1, baseline
├── tests/
├── reports/figures/
├── requirements.txt / requirements-later.txt
└── setup_mac.sh / setup_windows.ps1
```

## Premiers résultats

Modèle 1, baseline (TF-IDF caractères 2-4 + régression logistique pondérée), test officiel AMuRD :

| Accuracy | Macro-F1 | F1 pondérée |
| --- | --- | --- |
| 0,942 | 0,704 | 0,944 |

L'écart entre accuracy et macro-F1 vient du déséquilibre des 44 catégories : les petites catégories sont mal reconnues. C'est la référence que les modèles suivants (Random Forest, XGBoost, embeddings, BERT) doivent battre.

À noter : environ 32 % des lignes de test AMuRD ont un nom d'article déjà présent dans le train ; à rapporter et à tester aussi sur un test sans doublons.

Relancer : `python -m docfinance.models.category_baseline`

## Mettre le projet sur GitHub

```bash
git init
git add .
git commit -m "Initialisation du projet DocFinance AI"
git branch -M main
git remote add origin https://github.com/<votre-compte>/docfinance-ai.git
git push -u origin main
```
