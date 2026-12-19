"""LangGraph orchestration of consultations, drafting and human approval."""
import asyncio
import json
import os
import sys
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .maintenance import Draft


class State(TypedDict, total=False):
    equipment_id: str
    issue: str
    history: list
    open_tickets: list
    draft: dict
    approval_token: str
    ticket: dict


async def _call(actor: str, equipment: tuple[str, ...], requests: list[tuple[str, dict]]) -> list:
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "maintidoc.mcp_server"],
        env={**os.environ, "MAINTIDOC_ACTOR": actor, "MAINTIDOC_EQUIPMENT": ",".join(equipment)},
    )
    error = None
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            results = []
            for name, args in requests:
                response = await session.call_tool(name, args)
                if response.isError:
                    error = response.content[0].text
                    break
                if response.structuredContent is not None:
                    value = response.structuredContent
                    results.append(value.get("result", value))
                else:
                    results.append([json.loads(item.text) for item in response.content])
    if error is not None:
        raise PermissionError(error)
    return results


def build_workflow(actor: str, equipment: tuple[str, ...]):
    def consult(state: State) -> dict:
        args = {"equipment_id": state["equipment_id"]}
        history, tickets = asyncio.run(_call(actor, equipment, [
            ("get_equipment_history", args), ("get_open_tickets", args),
        ]))
        return {"history": history, "open_tickets": tickets}

    def draft(state: State) -> dict:
        proposal = Draft(
            equipment_id=state["equipment_id"],
            title=f"Contrôle de {state['equipment_id']}",
            description=state["issue"],
        )
        return {"draft": proposal.model_dump()}

    def review(state: State) -> dict:
        token = interrupt({key: state[key] for key in ("draft", "history", "open_tickets")})
        return {"approval_token": token or ""}

    def submit(state: State) -> dict:
        args = {**state["draft"], "approval_token": state["approval_token"]}
        ticket, = asyncio.run(_call(actor, equipment, [("create_ticket", args)]))
        return {"ticket": ticket, "approval_token": ""}

    graph = StateGraph(State)
    graph.add_node("consult", consult)
    graph.add_node("draft", draft)
    graph.add_node("review", review)
    graph.add_node("submit", submit)
    graph.add_edge(START, "consult")
    graph.add_edge("consult", "draft")
    graph.add_edge("draft", "review")
    graph.add_conditional_edges("review", lambda state: "submit" if state["approval_token"] else END)
    graph.add_edge("submit", END)
    return graph.compile(checkpointer=InMemorySaver())
