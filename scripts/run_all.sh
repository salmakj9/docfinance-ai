#!/usr/bin/env zsh
# Enchaîne : tests -> sauvegarde Git -> test de l'agent -> extraction par modèle vision -> comparaison.
# Usage (depuis le dossier du projet) :  zsh scripts/run_all.sh
# Les résultats sont écrits dans logs/ (Claude peut les lire).
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
mkdir -p logs

echo "== 1/5 Tests"
pytest -q 2>&1 | tee logs/1_tests.log
if ! grep -q "passed" logs/1_tests.log || grep -q "failed" logs/1_tests.log; then
  echo "Des tests échouent : arrêt. Envoyez logs/1_tests.log à Claude."; exit 1
fi

echo "== 2/5 Sauvegarde Git"
{ git add .gitignore .env.example requirements.txt data/eval src tests scripts \
  && git commit -m "Agent corrigé + extraction par modèle vision (qwen2.5vl)" \
  && git push; } 2>&1 | tee logs/2_git.log

echo "== 3/5 Test de l'agent sur les 11 nouvelles questions"
python -m docfinance.eval.agent_eval --set test 2>&1 | tee logs/3_agent_test.log

echo "== 4/5 Extraction par modèle vision (100 tickets, long : laissez tourner)"
python scripts/run_vlm_extraction.py --split test 2>&1 | tee logs/4_vlm.log

echo "== 5/5 Comparaison règles vs modèle vision"
python -m docfinance.eval.extraction_eval --split test --method compare 2>&1 | tee logs/5_compare.log

echo "Terminé. Dites à Claude : c'est fini."
