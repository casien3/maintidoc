"""Run with python -m maintidoc.mcp_server (stdio, local simulation)."""
import os

from mcp.server.fastmcp import FastMCP

from .maintenance import Draft, EQUIPMENT, Ticket, authorized, create, open_tickets

server = FastMCP("MaintiDoc Maintenance")
ACTOR = os.environ["MAINTIDOC_ACTOR"]
ALLOWED = set(os.environ["MAINTIDOC_EQUIPMENT"].split(","))


@server.tool()
def get_equipment_history(equipment_id: str) -> list[str]:
    authorized(equipment_id, ALLOWED)
    return EQUIPMENT[equipment_id]


@server.tool()
def get_open_tickets(equipment_id: str) -> list[dict]:
    authorized(equipment_id, ALLOWED)
    return open_tickets(equipment_id)


@server.tool()
def create_ticket(equipment_id: str, title: str, description: str, approval_token: str) -> Ticket:
    authorized(equipment_id, ALLOWED)
    return Ticket.model_validate(create(
        Draft(equipment_id=equipment_id, title=title, description=description),
        ACTOR, approval_token,
    ))


if __name__ == "__main__":
    server.run(transport="stdio")
