#!/usr/bin/env zsh
# Installation de l'environnement DocFinance AI sur macOS.
# Usage (depuis le dossier du projet) :  zsh setup_mac.sh
set -e

PY=${PYTHON:-python3}

echo "1/5 Vérification de Python..."
if ! command -v $PY >/dev/null 2>&1; then
  echo "Python 3 introuvable. Installez-le : brew install python@3.11"
  exit 1
fi
$PY -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10 ou plus requis"' || {
  echo "Version trop ancienne : $($PY --version). Installez Python 3.11 (brew install python@3.11)"
  echo "puis relancez avec : PYTHON=python3.11 zsh setup_mac.sh"
  exit 1
}
echo "   $($PY --version) OK"

echo "2/5 Création de l'environnement virtuel .venv..."
[ -d .venv ] || $PY -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip -q

echo "3/5 Installation des bibliothèques (quelques minutes)..."
pip install -r requirements.txt -q
pip install -e . -q

echo "4/5 Configuration de Jupyter et du fichier .env..."
python -m ipykernel install --user --name docfinance --display-name "Python (docfinance)" >/dev/null
[ -f .env ] || cp .env.example .env

echo "5/5 Vérification..."
pytest -q

echo ""
echo "Environnement prêt. Prochaines étapes :"
echo "  source .venv/bin/activate"
echo "  python scripts/download_data.py"
echo "  python scripts/make_splits.py"
echo "  jupyter lab notebooks/"
