"""Poser une question à l'agent DocFinance depuis le terminal (LLM local Ollama).

Prérequis : application Ollama lancée, modèle présent (`ollama list`), base construite
(python scripts/build_db.py).

    python scripts/ask.py "Combien ai-je dépensé au total ?"
    python scripts/ask.py                       # mode conversation (quitter : Entrée vide)
"""

import sys
import time

from docfinance.agent.graph import ask, build_agent
from docfinance.agent.llm import OllamaLLM
from docfinance.agent.sql_tool import connect_readonly


def show(agent, question: str) -> None:
    start = time.perf_counter()
    out = ask(agent, question)
    print(f"\n[route : {out['route']}]  ({time.perf_counter() - start:.1f} s)")
    if out.get("sql"):
        print(f"SQL : {out['sql']}")
    print(f"\n{out['answer']}")
    if out.get("sources"):
        print(f"\nSources : tickets {out['sources']}")


def main() -> None:
    llm = OllamaLLM()
    agent = build_agent(llm, connect_readonly())
    print(f"Modèle : {llm.model}")
    if len(sys.argv) > 1:
        show(agent, " ".join(sys.argv[1:]))
        return
    while question := input("\nQuestion > ").strip():
        show(agent, question)


if __name__ == "__main__":
    main()
