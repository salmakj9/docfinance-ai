"""Accès à la base SQLite : création, insertion d'un reçu, requêtes d'analyse.

Les requêtes sont des fonctions Python nommées : l'agent pourra les appeler comme outils,
et elles servent de référence pour vérifier le text-to-SQL.
"""

import re
import sqlite3
from pathlib import Path

from docfinance.paths import DB_PATH

SCHEMA = Path(__file__).with_name("schema.sql")


def connect(path: Path | str = DB_PATH) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA.read_text(encoding="utf-8"))
    return con


def parse_amount(text: str | None) -> float | None:
    """Montant lu -> nombre. Les montants CORD sont en roupies sans décimales :
    '45,500', '45.500' et 'Rp.45.500' valent tous 45500. Un ou deux chiffres après le dernier
    séparateur sont des décimales ('12,50' -> 12.5, '721.0' -> 721) ; trois chiffres sont
    un séparateur de milliers."""
    if not text:
        return None
    t = text.strip().upper().replace("RP", "").strip(" .:?*")
    negative = t.startswith("-")
    t = re.sub(r"[^\d.,]", "", t)
    if not re.search(r"\d", t):
        return None
    m = re.match(r"^(.*?)[.,](\d{1,2})$", t)
    if m and re.sub(r"\D", "", m.group(1)):
        value = float(re.sub(r"\D", "", m.group(1)) + "." + m.group(2))
    else:
        value = float(re.sub(r"\D", "", t))
    return -value if negative else value


def check_receipt(total, subtotal, tax, cash, change) -> tuple[str, str | None]:
    """Contrôles de cohérence simples ; un reçu incohérent est à vérifier par un humain."""
    if total is None:
        return "a_verifier", "total non trouvé"
    if cash is not None and change is not None and abs(cash - change - total) > 1:
        return "a_verifier", f"espèces - monnaie ({cash - change:,.0f}) ≠ total ({total:,.0f})"
    # Un sous-total supérieur au total n'est possible qu'avec une remise : à vérifier
    if subtotal is not None and subtotal > total + 1:
        return "a_verifier", f"sous-total ({subtotal:,.0f}) > total ({total:,.0f})"
    return "ok", None


def insert_receipt(con: sqlite3.Connection, receipt: dict, items: list[dict]) -> int:
    """Insère (ou remplace) un reçu et ses articles ; renvoie l'id du reçu."""
    con.execute("DELETE FROM receipts WHERE source = ? AND source_ref = ?",
                (receipt["source"], receipt["source_ref"]))
    cols = ", ".join(receipt)
    marks = ", ".join("?" for _ in receipt)
    cur = con.execute(f"INSERT INTO receipts ({cols}) VALUES ({marks})", tuple(receipt.values()))
    receipt_id = cur.lastrowid
    con.executemany(
        "INSERT INTO items (receipt_id, position, name, quantity, price, category, "
        "category_confidence, category_model) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [(receipt_id, i, it["name"], it.get("quantity"), it.get("price"), it.get("category"),
          it.get("category_confidence"), it.get("category_model")) for i, it in enumerate(items)])
    return receipt_id


# ---------- Requêtes d'analyse (futurs outils de l'agent) ----------

def total_spent(con, status: str | None = None) -> dict:
    sql = "SELECT COUNT(*) AS receipts, SUM(total) AS total FROM receipts WHERE total IS NOT NULL"
    args = ()
    if status:
        sql += " AND check_status = ?"
        args = (status,)
    return dict(con.execute(sql, args).fetchone())


def spend_by_category(con, limit: int = 10) -> list[dict]:
    rows = con.execute(
        "SELECT category, COUNT(*) AS items, SUM(price) AS amount FROM items "
        "WHERE price IS NOT NULL GROUP BY category ORDER BY amount DESC LIMIT ?", (limit,))
    return [dict(r) for r in rows]


def top_receipts(con, n: int = 5) -> list[dict]:
    rows = con.execute(
        "SELECT id, source_ref, total, check_status FROM receipts "
        "WHERE total IS NOT NULL ORDER BY total DESC LIMIT ?", (n,))
    return [dict(r) for r in rows]


def receipts_to_review(con) -> list[dict]:
    rows = con.execute(
        "SELECT id, source_ref, total, check_reason FROM receipts "
        "WHERE check_status = 'a_verifier' ORDER BY id")
    return [dict(r) for r in rows]


def receipt_detail(con, receipt_id: int) -> dict | None:
    r = con.execute("SELECT * FROM receipts WHERE id = ?", (receipt_id,)).fetchone()
    if r is None:
        return None
    items = con.execute("SELECT name, quantity, price, category, category_confidence "
                        "FROM items WHERE receipt_id = ? ORDER BY position", (receipt_id,))
    return {**dict(r), "items": [dict(i) for i in items]}
