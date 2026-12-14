"""Agent DocFinance (LangGraph) : chaque question va vers le bon outil.

        question
           |
        [route] --- calcul / liste ---> [sql]  : le LLM écrit un SELECT, la base calcule
           |  \\
           |   `---- contenu d'un ticket -> [rag] : recherche + réponse citée [ticket N]
           |
           `------- hors sujet ----------> [abstain]

Pourquoi : un LLM additionne mal ; les montants viennent donc toujours de la base (SQL),
jamais du LLM. Le LLM sert à comprendre la question et à rédiger la réponse.
"""

import re
import sqlite3
from typing import Literal, TypedDict

from langgraph.graph import END, StateGraph

from docfinance.agent.llm import parse_json
from docfinance.agent.rag import ABSTAIN, ReceiptIndex
from docfinance.agent.rag import answer as rag_answer
from docfinance.agent.sql_tool import UnsafeSQLError, run_sql, schema_prompt

Route = Literal["sql", "rag", "hors_sujet"]


class AgentState(TypedDict, total=False):
    question: str
    route: Route
    sql: str | None
    sql_result: dict | None
    error: str | None
    answer: str
    sources: list[int]


ROUTE_PROMPT = """Tu aiguilles les questions d'un assistant de notes de frais (tickets de caisse).
Réponds en JSON : {{"route": "sql"}}, {{"route": "rag"}} ou {{"route": "hors_sujet"}}.

- "sql" : calcul, total, somme, moyenne, nombre, classement, liste filtrée, catégorie de dépense,
  tickets à vérifier, le ticket le plus cher (tout ce qui se calcule sur la base).
- "rag" : question sur le contenu d'un ticket précis ou sur un article (où, quand, quel ticket
  contient tel produit, détail d'un achat).
- "hors_sujet" : sans rapport avec les dépenses ou les tickets.

Exemples :
"Combien ai-je dépensé au total ?" -> sql
"Quelle catégorie me coûte le plus ?" -> sql
"Quels tickets sont à vérifier ?" -> sql
"Quel ticket contient un Avocado Coffee ?" -> rag
"Qu'est-ce que j'ai acheté dans le ticket 12 ?" -> rag
"Quelle est la météo demain ?" -> hors_sujet

Question : {question}"""

SQL_PROMPT = """{schema}
Écris UNE requête SQLite qui répond à la question. Réponds en JSON : {{"sql": "SELECT ..."}}
{error}
Question : {question}"""

ANSWER_PROMPT = """Question : {question}
Résultat exact de la base (colonnes {columns}) :
{rows}

Rédige la réponse en français, en 1 à 3 phrases. Recopie les nombres EXACTEMENT, avec des
espaces pour les milliers et « IDR » pour les montants. Ne calcule rien toi-même.
Si le résultat est vide, dis que tu ne trouves aucun ticket correspondant.
Si une colonne id ou receipt_id est présente, cite les tickets sous la forme [ticket N]."""

SQL_HINTS = re.compile(r"\b(combien|total|somme|moyenne|nombre|plus cher|moins cher|catégorie|"
                       r"categorie|dépens|depens|à vérifier|a verifier|classement|top|liste)\b", re.I)


def heuristic_route(question: str) -> Route:
    """Secours si le LLM ne renvoie pas un JSON valide."""
    return "sql" if SQL_HINTS.search(question) else "rag"


def drop_invented_citations(text: str, allowed: list[int]) -> str:
    """Supprime les phrases qui citent un ticket absent du résultat SQL : le LLM l'a inventé.
    Le chiffre, lui, vient de la base et reste dans les autres phrases."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    kept = [s for s in sentences
            if all(int(n) in allowed for n in re.findall(r"\[tickets? (\d+)\]", s))]
    if kept:
        return " ".join(kept)
    return re.sub(r"\s*\[tickets? \d+\]", "", text).strip()  # toutes les phrases citaient à tort


def receipt_ids(result: dict) -> list[int]:
    cols = [i for i, c in enumerate(result["columns"]) if c.lower() in ("id", "receipt_id")]
    return sorted({int(r[i]) for r in result["rows"] for i in cols if r[i] is not None})


def build_agent(llm, con: sqlite3.Connection, index: ReceiptIndex | None = None):
    index = index or ReceiptIndex(con)
    schema = schema_prompt(con)

    def route(state: AgentState) -> AgentState:
        try:
            r = parse_json(llm.chat([{"role": "user", "content": ROUTE_PROMPT.format(
                question=state["question"])}], json_mode=True)).get("route")
        except (ValueError, KeyError):
            r = None
        return {"route": r if r in ("sql", "rag", "hors_sujet") else heuristic_route(state["question"])}

    def sql(state: AgentState) -> AgentState:
        error_note, result, query = "", None, None
        for _ in range(2):  # un essai, plus une correction si la requête échoue
            try:
                query = parse_json(llm.chat([{"role": "user", "content": SQL_PROMPT.format(
                    schema=schema, error=error_note, question=state["question"])}],
                    json_mode=True))["sql"]
                result = run_sql(query, con)
                break
            except (ValueError, KeyError, UnsafeSQLError, sqlite3.Error) as exc:
                error_note = f"La requête précédente a échoué ({exc}). Corrige-la."
        if result is None:
            return {"sql": query, "sql_result": None, "error": error_note,
                    "answer": "Je n'ai pas réussi à interroger la base pour cette question.",
                    "sources": []}
        rows = "\n".join(" | ".join(map(str, r)) for r in result["rows"][:20]) or "(aucune ligne)"
        text = llm.chat([{"role": "user", "content": ANSWER_PROMPT.format(
            question=state["question"], columns=", ".join(result["columns"]), rows=rows)}]).strip()
        sources = receipt_ids(result)
        return {"sql": result["sql"], "sql_result": result, "error": None,
                "answer": drop_invented_citations(text, sources), "sources": sources}

    def rag(state: AgentState) -> AgentState:
        out = rag_answer(state["question"], index, llm)
        return {"answer": out["answer"], "sources": out["sources"]}

    def abstain(state: AgentState) -> AgentState:
        return {"answer": ABSTAIN + " Je réponds aux questions sur vos tickets et vos dépenses.",
                "sources": []}

    graph = StateGraph(AgentState)
    graph.add_node("route", route)
    graph.add_node("sql", sql)
    graph.add_node("rag", rag)
    graph.add_node("abstain", abstain)
    graph.set_entry_point("route")
    graph.add_conditional_edges("route", lambda s: s["route"],
                                {"sql": "sql", "rag": "rag", "hors_sujet": "abstain"})
    for node in ("sql", "rag", "abstain"):
        graph.add_edge(node, END)
    return graph.compile()


def ask(agent, question: str) -> AgentState:
    return agent.invoke({"question": question})
