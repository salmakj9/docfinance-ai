# Installation de l'environnement DocFinance AI sur Windows (PowerShell).
# Usage (depuis le dossier du projet) :
#   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   (une seule fois)
#   .\setup_windows.ps1
$ErrorActionPreference = "Stop"

Write-Host "1/5 Vérification de Python..."
$py = Get-Command py -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Host "Python introuvable. Installez Python 3.11 depuis python.org (cochez 'Add python.exe to PATH')."
    exit 1
}
py -3 -c "import sys; assert sys.version_info >= (3, 10), 'Python 3.10 ou plus requis'"
if ($LASTEXITCODE -ne 0) { Write-Host "Installez Python 3.11 depuis python.org."; exit 1 }
py -3 --version

Write-Host "2/5 Création de l'environnement virtuel .venv..."
if (-not (Test-Path .venv)) { py -3 -m venv .venv }
. .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip -q

Write-Host "3/5 Installation des bibliothèques (quelques minutes)..."
pip install -r requirements.txt -q
pip install -e . -q

Write-Host "4/5 Configuration de Jupyter et du fichier .env..."
python -m ipykernel install --user --name docfinance --display-name "Python (docfinance)" | Out-Null
if (-not (Test-Path .env)) { Copy-Item .env.example .env }

Write-Host "5/5 Vérification..."
pytest -q

Write-Host ""
Write-Host "Environnement prêt. Prochaines étapes :"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "  python scripts\download_data.py"
Write-Host "  python scripts\make_splits.py"
Write-Host "  jupyter lab notebooks\"
