"""Évaluation de l'agent sur data/eval/agent_questions.json (25 questions).

Métriques :
- routage    : la question part-elle vers le bon outil (sql / rag / hors_sujet) ?
- SQL        : le bon nombre figure-t-il dans la réponse rédigée ? (et dans le résultat brut)
- RAG        : recall@3 de la recherche (le bon ticket est-il dans les 3 premiers ?)
               et citation correcte (le bon ticket est-il cité comme source ?)
- abstention : l'agent refuse-t-il de répondre quand l'information n'existe pas ?

    python -m docfinance.eval.agent_eval                       # jeu de développement (25 questions)
    python -m docfinance.eval.agent_eval --set test            # jeu de test (11 questions, une seule fois)
    python -m docfinance.eval.agent_eval --fake                # vérification rapide sans LLM
"""

import argparse
import json
import re
import time

import pandas as pd

from docfinance.agent.graph import ask, build_agent, heuristic_route
from docfinance.agent.llm import FakeLLM, OllamaLLM
from docfinance.agent.rag import ABSTAIN, ReceiptIndex
from docfinance.agent.sql_tool import connect_readonly
from docfinance.db.store import parse_amount
from docfinance.paths import DATA, PROCESSED

QUESTIONS = DATA / "eval" / "agent_questions.json"
QUESTION_SETS = {"dev": QUESTIONS, "test": DATA / "eval" / "agent_questions_test.json"}
REFUSAL = re.compile(r"ne trouve|aucun|pas d'information|pas de donn|inconnu|ne dispose|"
                     r"ne peux pas|impossible|pas enregistr|n'est pas disponible", re.I)


def numbers_in(text: str) -> list[float]:
    found = []
    for m in re.findall(r"\d[\d\s  .,]*\d|\d", text):
        value = parse_amount(re.sub(r"[\s  ]", "", m))
        if value is not None:
            found.append(value)
    return found


def gold_for(q: dict, con) -> object:
    if "gold_sql" in q:
        return con.execute(q["gold_sql"]).fetchone()[0]
    if "item_name" in q:
        row = con.execute("SELECT receipt_id FROM items WHERE name = ?", (q["item_name"],)).fetchone()
        return row[0] if row else None
    return None


def fake_llm() -> FakeLLM:
    """Réponses minimales pour vérifier que l'évaluation tourne (pas une mesure de qualité)."""
    def respond(messages, json_mode):
        prompt = messages[-1]["content"]
        if "aiguilles" in prompt:
            return json.dumps({"route": heuristic_route(prompt.split("Question : ")[-1])})
        if "Écris UNE requête" in prompt:
            return json.dumps({"sql": "SELECT COUNT(*) FROM receipts"})
        return ABSTAIN
    return FakeLLM(respond)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fake", action="store_true", help="LLM factice (test du script)")
    parser.add_argument("--set", choices=QUESTION_SETS, default="dev", help="jeu de questions")
    args = parser.parse_args()

    con = connect_readonly()
    index = ReceiptIndex(con)
    llm = fake_llm() if args.fake else OllamaLLM()
    agent = build_agent(llm, con, index)
    questions = json.loads(QUESTION_SETS[args.set].read_text(encoding="utf-8"))["questions"]

    rows = []
    for i, q in enumerate(questions, 1):
        gold = gold_for(q, con)
        start = time.perf_counter()
        out = ask(agent, q["question"])
        seconds = time.perf_counter() - start
        answer, sources = out.get("answer", ""), out.get("sources", [])
        row = {"id": q["id"], "question": q["question"], "expected_route": q["route"],
               "route": out.get("route"), "gold": gold, "answer": answer, "sources": sources,
               "sql": out.get("sql"), "seconds": round(seconds, 1)}
        row["route_ok"] = q["route"] == "any" or out.get("route") == q["route"]

        if q["gold_kind"] == "number":
            tol = max(1.0, abs(gold) * 0.005) if gold is not None else 0
            row["answer_ok"] = gold is not None and any(abs(v - gold) <= tol for v in numbers_in(answer))
            result_rows = (out.get("sql_result") or {}).get("rows", [])
            row["sql_result_ok"] = gold is not None and any(
                isinstance(v, (int, float)) and abs(v - gold) <= tol for r in result_rows for v in r)
        elif q["gold_kind"] == "text":
            row["answer_ok"] = gold is not None and gold.lower() in answer.lower()
        elif q["gold_kind"] == "receipt_id":
            row["answer_ok"] = gold in sources or f"[ticket {gold}]" in answer
            if q["route"] == "rag":
                row["recall_at_3"] = gold in [h.receipt_id for h in index.search(q["question"], 3)]
        else:  # abstention attendue
            row["answer_ok"] = ABSTAIN.rstrip(".") in answer or bool(REFUSAL.search(answer))
        rows.append(row)
        status = "OK " if row["answer_ok"] else "RATÉ"
        print(f"[{i:2d}/{len(questions)}] {status} {q['id']} route={out.get('route')} ({seconds:.1f} s)")

    df = pd.DataFrame(rows)
    sql, rag, abst = (df[df["id"].str.startswith(p)] for p in ("sql", "rag", "abs"))
    summary = {
        "llm": llm.model,
        "jeu": args.set,
        "routage_exact": round(df["route_ok"].mean(), 3),
        "sql_reponse_exacte": round(sql["answer_ok"].mean(), 3),
        "sql_resultat_brut_exact": round(sql["sql_result_ok"].dropna().astype(float).mean(), 3),
        "rag_recall_at_3": round(rag["recall_at_3"].astype(float).mean(), 3),
        "rag_citation_correcte": round(rag["answer_ok"].mean(), 3),
        "abstention_correcte": round(abst["answer_ok"].mean(), 3),
        "secondes_par_question": round(df["seconds"].mean(), 1),
    }
    print("\n" + "\n".join(f"{k:26s} {v}" for k, v in summary.items()))

    PROCESSED.mkdir(parents=True, exist_ok=True)
    tag = ("fake" if args.fake else "ollama") + ("" if args.set == "dev" else f"_{args.set}")
    df.to_csv(PROCESSED / f"agent_eval_{tag}_details.csv", index=False)
    (PROCESSED / f"agent_eval_{tag}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDétail (à relire à la main) : {PROCESSED / f'agent_eval_{tag}_details.csv'}")


if __name__ == "__main__":
    main()
