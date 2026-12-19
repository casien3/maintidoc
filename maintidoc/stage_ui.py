"""Streamlit views for the stage 2 and 3 demonstrations."""
import tempfile
from pathlib import Path
from uuid import uuid4

import streamlit as st

from . import db
from .config import settings


def multimodal_view():
    from .multimodal import answer

    st.header("Questions documentaires avec photographie")
    photo = st.file_uploader("Photographie de l’équipement", type=["png", "jpg", "jpeg"])
    if photo is not None:
        st.image(photo.getvalue(), caption="Photographie soumise à l’analyse", width=380)
        st.caption(f"Modèle d’analyse d’image via Ollama · {settings.vlm_model}")
    with st.form("multimodal_request"):
        question = st.text_input("Question sur les documents indexés")
        search = st.form_submit_button("Rechercher")
    if search and not (photo or question.strip()):
        st.warning("Saisissez une question ou ajoutez une photographie.")
    if search and (photo or question.strip()):
        try:
            db.init_db()
            with tempfile.TemporaryDirectory() as directory:
                path = None
                if photo is not None:
                    path = Path(directory) / ("photo" + Path(photo.name).suffix.lower())
                    path.write_bytes(photo.getvalue())
                with st.spinner("Analyse et recherche documentaire…"):
                    reply = answer(question.strip() or "Quel équipement et quelle documentation ?", photo=path)
            if reply.clarification:
                st.warning(reply.clarification)
            else:
                st.write(reply.answer)
                st.caption(f"Incertitude {reply.uncertainty}")
                for citation in reply.citations:
                    with st.expander(f"[{citation.id}] {citation.filename}, p. {citation.page}"):
                        st.text(citation.excerpt)
        except Exception as exc:
            st.error(f"Recherche indisponible. Vérifiez PostgreSQL et Ollama. {exc}")


def maintenance_view():
    from langgraph.types import Command

    from .maintenance import Draft, EQUIPMENT, approve
    from .workflow import build_workflow

    st.header("Maintenance simulée")
    st.caption("Session locale de démonstration. La création d’un ticket exige votre approbation.")
    issue = st.text_area("Problème constaté", max_chars=2000)
    equipment_id = st.selectbox("Équipement", list(EQUIPMENT))
    actor = st.session_state.setdefault("maintenance_actor", str(uuid4()))
    if st.button("Consulter et préparer un brouillon", disabled=not issue.strip()):
        st.session_state.pop("maintenance_run", None)
        graph = build_workflow(actor, tuple(EQUIPMENT))
        config = {"configurable": {"thread_id": str(uuid4())}}
        try:
            result = graph.invoke({"equipment_id": equipment_id, "issue": issue.strip()}, config)
            proposal = result["__interrupt__"][0].value
            st.session_state["maintenance_run"] = graph, config, proposal
        except Exception as exc:
            st.error(str(exc))
    run = st.session_state.get("maintenance_run")
    if run is None:
        return
    graph, config, proposal = run
    draft = Draft.model_validate(proposal["draft"])
    st.subheader("Brouillon à vérifier")
    st.write(draft.title)
    st.text(draft.description)
    with st.expander("Historique consulté et tickets ouverts"):
        st.write(proposal["history"])
        st.write(proposal["open_tickets"])
    approve_col, reject_col = st.columns(2)
    approved = approve_col.button("Approuver et créer le ticket", type="primary")
    rejected = reject_col.button("Refuser")
    if approved or rejected:
        try:
            token = approve(draft, actor) if approved else False
            result = graph.invoke(Command(resume=token), config)
            st.session_state.pop("maintenance_run", None)
            if approved:
                st.success(f"Ticket n°{result['ticket']['id']} créé.")
            else:
                st.info("Brouillon refusé.")
        except Exception as exc:
            st.error(str(exc))
