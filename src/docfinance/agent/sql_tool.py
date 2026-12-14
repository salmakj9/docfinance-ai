"""Outil SQL de l'agent : exécute une requête générée par le LLM, en lecture seule.

Garde-fous :
- la base est ouverte en mode lecture seule (SQLite mode=ro) : aucune écriture possible ;
- une seule instruction, qui doit commencer par SELECT ou WITH ;
- au plus MAX_ROWS lignes renvoyées.
"""

import re
import sqlite3
from pathlib import Path

from docfinance.paths import DB_PATH

MAX_ROWS = 50

SCHEMA_FOR_LLM = """\
Base SQLite de notes de frais. Montants en roupies indonésiennes (IDR), sans décimales.

Table receipts (un ticket de caisse par ligne)
  id INTEGER, source_ref TEXT (ex. 'cord/test/12'),
  total REAL (montant payé), subtotal REAL, tax REAL, cash REAL (espèces données),
  change REAL (monnaie rendue), purchase_date TEXT (toujours NULL : les tickets n'ont pas de date),
  check_status TEXT ('ok' ou 'a_verifier'), check_reason TEXT (pourquoi le ticket est à vérifier)

Table items (les articles d'un ticket)
  id INTEGER, receipt_id INTEGER (-> receipts.id), position INTEGER, name TEXT,
  quantity REAL, price REAL, category TEXT, category_confidence REAL
  ATTENTION : price est déjà le prix total de la ligne (quantité comprise) : ne jamais
  multiplier price par quantity.

Catégories possibles de items.category :
{categories}

Règles :
- un seul SELECT ;
- question sur un TYPE de dépense (boissons, produits laitiers, viande, boulangerie...) :
  filtrer sur items.category avec la catégorie (en anglais) la plus proche dans la liste ;
- question sur un PRODUIT précis nommé : items.name LIKE '%produit%' (sans tenir compte de la casse) ;
- toujours renvoyer receipts.id quand la réponse concerne des tickets précis.
"""


class UnsafeSQLError(ValueError):
    pass


def check_sql(sql: str) -> str:
    """Nettoie la requête et refuse tout ce qui n'est pas un SELECT unique."""
    cleaned = sql.strip().strip("`").strip()
    cleaned = re.sub(r"^sql\s*", "", cleaned, flags=re.IGNORECASE).strip().rstrip(";").strip()
    if ";" in cleaned:
        raise UnsafeSQLError("Une seule instruction SQL est autorisée.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, flags=re.IGNORECASE):
        raise UnsafeSQLError("Seules les requêtes SELECT sont autorisées.")
    if re.search(r"\b(ATTACH|PRAGMA|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE)\b",
                 cleaned, flags=re.IGNORECASE):
        raise UnsafeSQLError("Mot-clé interdit dans la requête.")
    return cleaned


def connect_readonly(path: Path | str = DB_PATH) -> sqlite3.Connection:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} absent : lancez python scripts/build_db.py")
    con = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def run_sql(sql: str, con: sqlite3.Connection) -> dict:
    """{'sql', 'columns', 'rows', 'truncated'} ; lève UnsafeSQLError ou sqlite3.Error."""
    query = check_sql(sql)
    cur = con.execute(query)
    rows = cur.fetchmany(MAX_ROWS + 1)
    columns = [d[0] for d in cur.description] if cur.description else []
    return {"sql": query, "columns": columns,
            "rows": [list(r) for r in rows[:MAX_ROWS]], "truncated": len(rows) > MAX_ROWS}


def schema_prompt(con: sqlite3.Connection) -> str:
    cats = [r[0] for r in con.execute(
        "SELECT DISTINCT category FROM items WHERE category IS NOT NULL ORDER BY category")]
    return SCHEMA_FOR_LLM.format(categories=", ".join(f"'{c}'" for c in cats))
