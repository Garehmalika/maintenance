"""Graphe LangGraph de l'agent : raisonnement <-> outils, avec limite d'étapes.

    START -> agent --(appels d'outils)--> tools -> agent -> ... -> END
                   \\--(réponse finale)--> END

Quand la limite d'étapes est atteinte, le modèle est rappelé SANS outils et doit répondre
avec ce qu'il a trouvé : l'agent ne boucle jamais indéfiniment.
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from agent.prompts import STEP_LIMIT_PROMPT, SYSTEM_PROMPT

DEFAULT_MAX_STEPS = 8


class AgentState(MessagesState):
    steps: int  # appels au modèle depuis la dernière question de l'utilisateur


def build_graph(
    llm: BaseChatModel,
    tools: list[BaseTool],
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    llm_with_tools = llm.bind_tools(tools)

    async def agent(state: AgentState) -> dict[str, Any]:
        steps = state.get("steps", 0)
        messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        if steps >= max_steps:
            response = await llm.ainvoke([*messages, SystemMessage(STEP_LIMIT_PROMPT)])
        else:
            response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response], "steps": steps + 1}

    def route(state: AgentState) -> Literal["tools", "__end__"]:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "__end__"  # = END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    # handle_tool_errors : une exception d'outil devient un message lisible par le modèle
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, ["tools", END])
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)
