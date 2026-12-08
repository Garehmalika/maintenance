"""Assemblage de l'agent : connexions MCP + modèle + graphe, et une méthode `ask`.

    async with Copilot() as copilot:
        result = await copilot.ask("Pourquoi la machine 42 a-t-elle alerté cette nuit ?")
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from mcp import Client

from agent.graph import build_graph
from agent.llm import DEFAULT_MODELS, make_llm
from agent.mcp_tools import ERROR_PREFIX, load_mcp_tools
from agent.settings import AgentSettings

logger = logging.getLogger(__name__)


@dataclass
class ToolCallRecord:
    name: str
    args: dict[str, Any]
    is_error: bool
    output_preview: str


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    steps: int = 0
    latency_seconds: float = 0.0
    model: str = ""
    stopped_by: str = "answer"   # answer | step_limit | timeout


def message_text(message: BaseMessage) -> str:
    """Texte d'un message, quel que soit le format du fournisseur (chaîne ou blocs)."""
    content = message.content
    if isinstance(content, str):
        return content
    parts = [c.get("text", "") if isinstance(c, dict) else str(c) for c in content
             if not (isinstance(c, dict) and c.get("type") in ("thinking", "reasoning"))]
    return "".join(parts)


class Copilot:
    def __init__(self, settings: AgentSettings | None = None) -> None:
        self.settings = settings or AgentSettings()
        self.model_name = self.settings.llm_model or DEFAULT_MODELS[self.settings.llm_provider]
        self._stack = AsyncExitStack()
        self._graph: Any = None

    async def __aenter__(self) -> Copilot:
        server: Any = self.settings.plant_data_mcp_url
        if not server:
            from mcp_servers.plant_data.server import mcp as plant_data_server
            server = plant_data_server
        client = await self._stack.enter_async_context(Client(server))
        tools = await load_mcp_tools(client, self.settings.tool_timeout_seconds)
        llm = make_llm(self.settings.llm_provider, self.settings.llm_model,
                       api_key=self.settings.api_key())
        self._graph = build_graph(llm, tools, InMemorySaver(), self.settings.max_steps)
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._stack.aclose()

    async def ask(self, question: str, thread_id: str = "default") -> AgentResult:
        """Pose une question. Un même thread_id garde le fil de la conversation."""
        config = {"configurable": {"thread_id": thread_id},
                  "recursion_limit": 4 * self.settings.max_steps + 4}
        before = await self._graph.aget_state(config)
        n_before = len(before.values.get("messages", [])) if before.values else 0

        started = time.perf_counter()
        try:
            state = await asyncio.wait_for(
                self._graph.ainvoke(
                    {"messages": [HumanMessage(question)], "steps": 0}, config),
                self.settings.request_timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 — toute panne devient un message clair
            elapsed = time.perf_counter() - started
            limit = self.settings.request_timeout_seconds
            # Délai global dépassé, à distinguer d'un délai réseau du fournisseur
            if isinstance(exc, asyncio.TimeoutError) and elapsed >= limit - 1:
                return AgentResult(
                    answer=("Je n'ai pas pu terminer l'analyse dans le temps imparti "
                            f"({limit:.0f} s). Réessaie ou précise la question."),
                    latency_seconds=elapsed, model=self.model_name, stopped_by="timeout")
            logger.warning("Erreur du modèle %s : %r", self.model_name, exc)
            return AgentResult(
                answer=(f"Le modèle de langage ({self.model_name}) est indisponible pour le "
                        f"moment ({_short_error(exc)}). Réessaie dans quelques instants."),
                latency_seconds=elapsed, model=self.model_name, stopped_by="llm_error")

        new = state["messages"][n_before:]
        calls = _tool_calls(new)
        steps = state.get("steps", 0)
        return AgentResult(
            answer=message_text(new[-1]).strip(),
            tool_calls=calls,
            steps=steps,
            latency_seconds=time.perf_counter() - started,
            model=self.model_name,
            stopped_by="step_limit" if steps > self.settings.max_steps else "answer",
        )


def _tool_calls(messages: list[BaseMessage]) -> list[ToolCallRecord]:
    outputs = {m.tool_call_id: message_text(m) for m in messages if isinstance(m, ToolMessage)}
    records = []
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                out = outputs.get(tc["id"] or "", "")
                is_error = out.startswith(ERROR_PREFIX) or out.startswith("Error")
                records.append(ToolCallRecord(tc["name"], tc["args"], is_error,
                                              _preview(out)))
    return records


def _short_error(exc: Exception) -> str:
    text = str(exc)
    for marker, label in (("503", "serveurs saturés, erreur 503"), ("429", "quota dépassé, 429"),
                          ("401", "clé d'API refusée, 401"), ("402", "paiement requis, 402")):
        if marker in text:
            return label
    if isinstance(exc, asyncio.TimeoutError):
        return "pas de réponse du fournisseur dans le délai"
    return type(exc).__name__


def _preview(text: str, limit: int = 300) -> str:
    with contextlib.suppress(json.JSONDecodeError, TypeError):
        text = json.dumps(json.loads(text), ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "…"
