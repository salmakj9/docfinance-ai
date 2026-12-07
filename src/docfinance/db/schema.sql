-- Base DocFinance AI (SQLite)
-- Un reçu a plusieurs articles. Les montants sont stockés en nombres (unités de la devise),
-- avec le texte lu d'origine à côté, pour pouvoir toujours remonter à la preuve.

CREATE TABLE IF NOT EXISTS receipts (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    source             TEXT NOT NULL,          -- dataset ou « upload »
    source_ref         TEXT NOT NULL,          -- identifiant dans la source (ex. cord/test/12)
    currency           TEXT,                   -- IDR pour CORD
    purchase_date      TEXT,                   -- AAAA-MM-JJ si connue (CORD n'en a pas)
    total              REAL,
    subtotal           REAL,
    tax                REAL,
    cash               REAL,
    change             REAL,
    total_text         TEXT,                   -- montant tel que lu par l'OCR
    extraction_method  TEXT NOT NULL,          -- ex. rules_v1
    items_source       TEXT NOT NULL,          -- « annotation » ou « extraction »
    check_status       TEXT NOT NULL,          -- ok | a_verifier
    check_reason       TEXT,
    ocr_text           TEXT,                   -- texte complet lu (sert au RAG)
    created_at         TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (source, source_ref)
);

CREATE TABLE IF NOT EXISTS items (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    receipt_id           INTEGER NOT NULL REFERENCES receipts(id) ON DELETE CASCADE,
    position             INTEGER NOT NULL,     -- ordre sur le ticket
    name                 TEXT NOT NULL,
    quantity             REAL,
    price                REAL,                 -- prix de la ligne
    category             TEXT,                 -- prédite par le modèle 1
    category_confidence  REAL,                 -- probabilité de la catégorie prédite
    category_model       TEXT
);

CREATE INDEX IF NOT EXISTS idx_items_receipt ON items(receipt_id);
CREATE INDEX IF NOT EXISTS idx_items_category ON items(category);
CREATE INDEX IF NOT EXISTS idx_receipts_status ON receipts(check_status);
