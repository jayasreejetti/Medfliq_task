"""Interactive CLI for querying the ICMR Clinical Knowledge Graph Q&A Pipeline."""

from __future__ import annotations

import argparse
import json

from src.agent.qa_pipeline import ClinicalQAPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the ICMR Clinical Knowledge Graph Q&A Pipeline")
    parser.add_argument("-q", "--question", type=str, help="Single clinical question to answer")
    parser.add_argument("--json", action="store_true", help="Print full JSON response")
    args = parser.parse_args()

    pipe = ClinicalQAPipeline()
    stats = pipe.kg.stats()
    print(f"Loaded ICMR Knowledge Graph: {stats['total_nodes']:,} nodes, {stats['total_edges']:,} edges\n")

    if args.question:
        res = pipe.ask(args.question)
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(res["answer"])
        return

    print("Enter a clinical question (or 'exit' to quit):")
    while True:
        try:
            q = input("\nClinician> ").strip()
        except EOFError:
            break
        if not q or q.lower() in {"exit", "quit", "q"}:
            break
        res = pipe.ask(q, session_id="cli_session")
        print("\n" + res["answer"])
        print(f"\n[Intent: {res['intent']} | Verified: {res['grounding_verified']} | Tools: {', '.join(res['tools_used'])}]")


if __name__ == "__main__":
    main()
