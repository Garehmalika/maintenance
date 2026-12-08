"""Logique du graphe avec un faux modèle scripté : aucun appel d'API, aucune base."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import InMemorySaver

from agent.graph import build_graph
from agent.prompts import STEP_LIMIT_PROMPT


class ScriptedLLM(BaseChatModel):
    """Renvoie les réponses prévues, dans l'ordre. Garde trace de ce qu'il a reçu."""

    script: list[AIMessage]
    received: list[list[BaseMessage]] = []
    tools_bound: bool = False

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedLLM:  # type: ignore[override]
        self.tools_bound = True
        return self

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: CallbackManagerForLLMRun | None = None,
                  **kwargs: Any) -> ChatResult:
        self.received.append(messages)
        reply = self.script.pop(0) if self.script else AIMessage("fin")
        return ChatResult(generations=[ChatGeneration(message=reply)])

    async def _agenerate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                         run_manager: AsyncCallbackManagerForLLMRun | None = None,
                         **kwargs: Any) -> ChatResult:
        return self._generate(messages, stop)


def call(name: str, args: dict[str, Any], i: int) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}])


@tool
def get_machine_info(machine_id: int) -> str:
    """Fiche machine."""
    if machine_id == 999:
        raise ValueError("Machine 999 inconnue")
    return f'{{"machine_id": {machine_id}, "model": "model3"}}'


TOOLS: list[BaseTool] = [get_machine_info]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


pytestmark = pytest.mark.anyio


async def run(llm: ScriptedLLM, max_steps: int = 8) -> dict[str, Any]:
    graph = build_graph(llm, TOOLS, InMemorySaver(), max_steps)
    return await graph.ainvoke({"messages": [("user", "Info machine 42 ?")], "steps": 0},
                               {"configurable": {"thread_id": "t"}})


async def test_tool_then_answer() -> None:
    llm = ScriptedLLM(script=[call("get_machine_info", {"machine_id": 42}, 1),
                              AIMessage("La machine 42 est un model3.")], received=[])
    state = await run(llm)

    tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1 and "model3" in tool_msgs[0].content
    assert state["messages"][-1].content == "La machine 42 est un model3."
    assert state["steps"] == 2
    # Le prompt système est envoyé à chaque appel au modèle
    assert all(isinstance(r[0], SystemMessage) for r in llm.received)


async def test_tool_error_is_returned_to_model() -> None:
    llm = ScriptedLLM(script=[call("get_machine_info", {"machine_id": 999}, 1),
                              AIMessage("Cette machine n'existe pas.")], received=[])
    state = await run(llm)
    tool_msg = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert "999" in tool_msg.content and tool_msg.status == "error"
    assert state["messages"][-1].content == "Cette machine n'existe pas."


async def test_step_limit_forces_final_answer() -> None:
    """Un modèle qui appelle des outils sans fin est arrêté après max_steps."""
    endless = [call("get_machine_info", {"machine_id": 42}, i) for i in range(20)]
    llm = ScriptedLLM(script=[*endless[:3], AIMessage("Réponse partielle.")], received=[])
    state = await run(llm, max_steps=3)

    tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 3                     # pas un appel de plus que la limite
    assert state["messages"][-1].content == "Réponse partielle."
    # Le dernier appel au modèle contient la consigne de limite d'étapes
    assert llm.received[-1][-1].content == STEP_LIMIT_PROMPT
