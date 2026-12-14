"""RAG sur les tickets : retrouver les justificatifs pertinents et répondre en les citant.

Recherche lexicale BM25 sur une fiche texte par ticket (montants, articles, texte lu par l'OCR).
BM25 est adapté ici : les questions portent sur des noms de produits précis (« ICED TEA »,
« Nasi Goreng ») que les embeddings génériques rapprochent mal.

Abstention : si le meilleur ticket contient moins de la moitié des mots importants de la
question, aucun ticket n'est jugé pertinent et l'agent répond qu'il ne trouve pas
l'information, au lieu d'inventer. Ce critère ne dépend pas de la taille de la base,
contrairement à un seuil sur le score BM25.
"""

import math
import re
import sqlite3
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

MIN_COVERAGE = 0.5  # part minimale des mots de la question présents dans le meilleur ticket
ABSTAIN = "Je ne trouve pas cette information dans vos justificatifs."

STOPWORDS = {
    "le", "la", "les", "de", "des", "du", "un", "une", "et", "ou", "a", "à", "au", "aux", "en",
    "dans", "sur", "pour", "par", "avec", "ce", "cet", "cette", "ces", "qui", "que", "quoi",
    "quel", "quelle", "quels", "quelles", "est", "sont", "ai", "j", "je", "mon", "ma", "mes",
    "il", "y", "t", "ticket", "tickets", "reçu", "reçus", "acheté", "achat", "contient",
    "contenant", "montre", "moi", "combien", "the", "of", "what", "which", "receipt",
    "où", "quand", "avec", "l", "d", "mangé", "pris", "bu", "payé", "coûtait", "coûte", "coute",
    "prix", "ci", "dernier", "dernière", "montant",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9à-ÿ]+", text.lower()) if t not in STOPWORDS]


class BM25Lucene(BM25Okapi):
    """BM25 avec l'IDF de Lucene, log(1 + (N - n + 0.5) / (n + 0.5)), toujours positif.

    L'IDF d'Okapi vaut 0 pour un mot présent dans la moitié des documents : avec 2 tickets,
    la recherche ne trouverait jamais rien. Celle de Lucene (Elasticsearch) reste positive.
    """

    def _calc_idf(self, nd):
        self.idf = {w: math.log(1 + (self.corpus_size - n + 0.5) / (n + 0.5)) for w, n in nd.items()}


@dataclass
class Hit:
    receipt_id: int
    score: float
    text: str
    coverage: float = 0.0   # part des mots de la question présents dans ce ticket


def receipt_card(row: sqlite3.Row, items: list[sqlite3.Row]) -> str:
    """Fiche texte d'un ticket, celle que le LLM lira et citera."""
    fmt = lambda v: "inconnu" if v is None else f"{v:,.0f} IDR"
    lines = [f"[ticket {row['id']}] ({row['source_ref']}) total {fmt(row['total'])}, "
             f"statut {row['check_status']}"]
    for it in items:
        qty = f"{it['quantity']:g} x " if it["quantity"] else ""
        lines.append(f"- {qty}{it['name']} : {fmt(it['price'])} ({it['category']})")
    if row["ocr_text"]:
        lines.append("Texte lu : " + " | ".join(row["ocr_text"].splitlines())[:600])
    return "\n".join(lines)


class ReceiptIndex:
    def __init__(self, con: sqlite3.Connection):
        self.ids, self.cards, self.vocab = [], [], []
        for row in con.execute("SELECT * FROM receipts ORDER BY id"):
            items = con.execute("SELECT * FROM items WHERE receipt_id = ? ORDER BY position",
                                (row["id"],)).fetchall()
            self.ids.append(row["id"])
            self.cards.append(receipt_card(row, items))
            self.vocab.append(set(tokenize(self.cards[-1])))
        self.bm25 = BM25Lucene([tokenize(c) for c in self.cards]) if self.cards else None

    def search(self, question: str, k: int = 3) -> list[Hit]:
        query = tokenize(question)
        if not query or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(query)
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        terms = set(query)
        return [Hit(self.ids[i], float(scores[i]), self.cards[i],
                    len(terms & self.vocab[i]) / len(terms)) for i in best if scores[i] > 0]


ANSWER_PROMPT = """Tu es l'assistant de notes de frais DocFinance. Réponds en français, en 1 à 3 phrases,
UNIQUEMENT à partir des tickets ci-dessous. Cite chaque ticket utilisé sous la forme [ticket N].
Si les tickets ne permettent pas de répondre, réponds exactement : "{abstain}"

Tickets :
{context}

Question : {question}"""


def answer(question: str, index: ReceiptIndex, llm, k: int = 3) -> dict:
    hits = index.search(question, k)
    if not hits or hits[0].coverage < MIN_COVERAGE:
        return {"answer": ABSTAIN, "sources": [], "abstained": True,
                "top_score": hits[0].score if hits else 0.0}
    context = "\n\n".join(h.text for h in hits)
    text = llm.chat([{"role": "user", "content": ANSWER_PROMPT.format(
        abstain=ABSTAIN, context=context, question=question)}]).strip()
    retrieved = {h.receipt_id for h in hits}
    cited = {int(n) for n in re.findall(r"\[ticket (\d+)\]", text)}
    abstained = ABSTAIN.rstrip(".") in text
    # Une citation vers un ticket non retrouvé serait inventée : on la signale
    invented = sorted(cited - retrieved)
    if invented:
        text += f"\n(Attention : citation non vérifiable {invented}.)"
    if abstained:
        sources = []
    else:
        sources = sorted(cited & retrieved) or sorted(retrieved)
    return {"answer": text, "sources": sources, "abstained": abstained,
            "top_score": hits[0].score}
