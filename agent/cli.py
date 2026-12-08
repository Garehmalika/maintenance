"""Discuter avec l'agent dans le terminal.

    python -m agent.cli "Pourquoi la machine 15 a-t-elle alerté le 1er décembre ?"
    python -m agent.cli                       # mode conversation (quitter : vide ou Ctrl+C)
    python -m agent.cli --provider nvidia "..."
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import uuid
import warnings
from typing import get_args

from agent.llm import Provider
from agent.runtime import AgentResult, Copilot
from agent.settings import AgentSettings

GREY, RED, BOLD, RESET = "\033[90m", "\033[91m", "\033[1m", "\033[0m"


def show(result: AgentResult) -> None:
    for call in result.tool_calls:
        color = RED if call.is_error else GREY
        args = json.dumps(call.args, ensure_ascii=False)
        print(f"{color}  → {call.name}({args}){RESET}")
        if call.is_error:
            print(f"{RED}    {call.output_preview}{RESET}")
    print(f"\n{result.answer}\n")
    print(f"{GREY}[{result.model} · {len(result.tool_calls)} appel(s) d'outils · "
          f"{result.steps} étape(s) · {result.latency_seconds:.1f} s · "
          f"fin : {result.stopped_by}]{RESET}\n")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Copilote de maintenance")
    parser.add_argument("question", nargs="?", help="question (sinon : mode conversation)")
    parser.add_argument("--provider", choices=get_args(Provider), help="remplace LLM_PROVIDER")
    parser.add_argument("--model", help="remplace LLM_MODEL")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    # Terminal lisible : seulement les messages de l'agent (les traces complètes restent
    # disponibles dans les logs du serveur et, plus tard, dans Langfuse)
    logging.basicConfig(level=logging.ERROR, force=True)
    for noisy in ("mcp", "asyncio", "httpx", "langchain_google_genai"):
        logging.getLogger(noisy).setLevel(logging.CRITICAL)

    settings = AgentSettings()
    if args.provider:
        settings.llm_provider = args.provider
        settings.llm_model = args.model
    elif args.model:
        settings.llm_model = args.model

    async with Copilot(settings) as copilot:
        print(f"{GREY}Modèle : {copilot.model_name}{RESET}\n")
        if args.question:
            show(await copilot.ask(args.question))
            return
        thread = str(uuid.uuid4())
        while True:
            try:
                question = input(f"{BOLD}Vous > {RESET}").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question:
                break
            show(await copilot.ask(question, thread_id=thread))


if __name__ == "__main__":
    # Avertissement sans conséquence d'une bibliothèque HTTP à la fermeture
    warnings.filterwarnings("ignore", message="coroutine 'ClientResponse.json'")
    if sys.platform == "win32":
        # Évite les erreurs « Event loop is closed » à la fermeture sous Windows
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
