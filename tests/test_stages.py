import asyncio

import pytest
from langgraph.types import Command

from maintidoc.maintenance import Draft, approve, open_tickets
from maintidoc.workflow import _call, build_workflow


def test_mcp_human_gate_and_idempotence(tmp_path, monkeypatch):
    from maintidoc import maintenance
    from dataclasses import replace

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(maintenance, "settings", replace(maintenance.settings, data_dir=tmp_path))
    actor = "reviewer"
    allowed = ("P-101",)
    graph = build_workflow(actor, allowed)
    config = {"configurable": {"thread_id": "review-1"}}
    state = graph.invoke({"equipment_id": "P-101", "issue": "Vibration constatée"}, config)
    pending = state["__interrupt__"][0].value
    assert pending["history"]
    assert not pending["open_tickets"]
    assert not open_tickets("P-101")
    proposal = Draft.model_validate(pending["draft"])
    args = {**proposal.model_dump(), "approval_token": "fake"}
    with pytest.raises(PermissionError):
        asyncio.run(_call(actor, allowed, [("create_ticket", args)]))
    with pytest.raises(PermissionError):
        asyncio.run(_call(actor, allowed, [("get_equipment_history", {"equipment_id": "M-202"})]))
    assert not open_tickets("P-101")

    token = approve(proposal, actor)
    args["approval_token"] = token
    with pytest.raises(PermissionError):
        asyncio.run(_call("different-user", allowed, [("create_ticket", args)]))
    with pytest.raises(PermissionError):
        asyncio.run(_call(actor, allowed, [("create_ticket", {**args, "title": "Modifié"})]))
    output = graph.invoke(Command(resume=token), config)
    repeated, = asyncio.run(_call(actor, allowed, [("create_ticket", args)]))
    assert output["ticket"]["id"] == repeated["id"]
    assert len(open_tickets("P-101")) == 1

    rejected = {"configurable": {"thread_id": "review-2"}}
    graph.invoke({"equipment_id": "P-101", "issue": "Autre incident"}, rejected)
    graph.invoke(Command(resume=None), rejected)
    assert len(open_tickets("P-101")) == 1


def test_ambiguous_photo_requests_clarification(monkeypatch, tmp_path):
    from maintidoc import multimodal

    monkeypatch.setattr(multimodal, "_chat", lambda *args, **kwargs: multimodal.Observation(
        description="image floue", equipment_visible=False, clarification="Photo plus nette ?"
    ))
    result = multimodal.answer("Quel modèle ?", photo=tmp_path / "image.jpg")
    assert result.clarification == "Photo plus nette ?"
    assert not result.citations
