"""Streamlit front end. Talks to the API, so start that first.

Run (from the project root, in a second terminal):
    .\\.venv\\Scripts\\python.exe -m streamlit run app/ui.py
"""

from __future__ import annotations

import streamlit as st

from app.client import ApiError, DocuMindClient
from src.config import settings

st.set_page_config(page_title="DocuMind", page_icon=":page_facing_up:", layout="wide")


def get_client() -> DocuMindClient:
    # the URL can be replaced in session state (used by the UI test)
    url = st.session_state.setdefault("api_url", settings.api_url)
    if st.session_state.get("_client_url") != url:
        st.session_state["_client"] = DocuMindClient(url)
        st.session_state["_client_url"] = url
    return st.session_state["_client"]


def show_error(exc: ApiError) -> None:
    if exc.status_code == 0:
        st.error(f"{exc.detail}\n\nStart it with: `.\\.venv\\Scripts\\python.exe -m uvicorn app.api:app "
                 "--host 127.0.0.1 --port 8000`")
    elif exc.status_code == 503:
        st.error(f"A local model is not available: {exc.detail}")
    else:
        st.error(exc.detail)


def sidebar(client: DocuMindClient) -> list[dict]:
    """Status, document list, upload. Returns the indexed documents."""
    with st.sidebar:
        st.header("Documents")
        try:
            health = client.health()
            docs = client.documents()
        except ApiError as exc:
            show_error(exc)
            return []

        if health["status"] != "ok":
            st.warning("Ollama is not reachable. Questions will fail until it is running.")
        st.caption(f"{health['documents']} documents, {health['chunks']} chunks  \n"
                   f"Retrieval: {health['retrieval']}  \nLLM: {health['models'].get('llm', '?')}")

        for doc in docs:
            col1, col2 = st.columns([5, 1])
            col1.markdown(f"**{doc['filename']}**  \n{len(doc['pages'])} pages, {doc['chunks']} chunks")
            if col2.button("✕", key=f"del-{doc['filename']}", help=f"Remove {doc['filename']}"):
                try:
                    client.delete(doc["filename"])
                    st.rerun()
                except ApiError as exc:
                    show_error(exc)

        st.divider()
        files = st.file_uploader("Add PDFs", type=["pdf"], accept_multiple_files=True)
        if files and st.button("Index uploaded files", type="primary"):
            for f in files:
                with st.spinner(f"Indexing {f.name}..."):
                    try:
                        result = client.upload(f.name, f.getvalue())
                    except ApiError as exc:
                        st.error(f"{f.name}: {exc.detail}")
                        continue
                note = f", replaced {result['replaced_chunks']} old chunks" if result["replaced_chunks"] else ""
                st.success(f"{result['filename']}: {result['chunks']} chunks{note}")
                if result["empty_pages"]:
                    st.warning(f"No text on pages {result['empty_pages']} (scanned pages are not supported)")
            docs = client.documents()
        return docs


def show_answer(result: dict) -> None:
    if result["abstained"]:
        st.info(result["answer"])
        st.caption(f"Why: {result['abstain_reason']}")
    else:
        st.markdown(result["answer"])

    if result["citations"]:
        st.markdown("**Sources**")
        for c in result["citations"]:
            st.markdown(f"[{c['number']}] {c['filename']}, page {c['page']}")
    for w in result["warnings"]:
        st.warning(w)

    t = result["timings_ms"]
    retrieval = sum(v for k, v in t.items() if not k.startswith("llm"))
    llm = t.get("llm_ms")
    st.caption(f"Retrieval {retrieval:.0f} ms" + (f", answer {llm / 1000:.1f} s" if llm else "")
               + f", {result['tokens']['prompt']} prompt tokens")

    with st.expander(f"Passages shown to the model ({len(result['sources'])})"):
        for s in result["sources"]:
            scores = s["scores"]
            parts = [f"{name} {scores[key]:.2f}" for key, name in
                     (("semantic", "similarity"), ("keyword", "bm25"), ("rerank", "rerank")) if scores[key] is not None]
            st.markdown(f"**[{s['number']}] {s['filename']}, page {s['page']}**  ·  {', '.join(parts)}")
            st.text(s["text"])


def main() -> None:
    client = get_client()
    st.title("DocuMind")
    st.caption("Answers come only from the indexed documents, with document and page citations. "
               "Everything runs locally.")
    docs = sidebar(client)

    with st.form("ask"):
        question = st.text_area("Question", placeholder="e.g. How many days can I work remotely per week?",
                                max_chars=1000)
        names = [d["filename"] for d in docs]
        selected = st.multiselect("Only search these documents (optional)", names)
        submitted = st.form_submit_button("Ask", type="primary", disabled=not docs)

    if submitted:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Searching and writing the answer (about 30 s on CPU)..."):
                try:
                    st.session_state["last"] = client.ask(question, selected)
                except ApiError as exc:
                    show_error(exc)
                    st.session_state.pop("last", None)

    if "last" in st.session_state:
        st.subheader(st.session_state["last"]["question"])
        show_answer(st.session_state["last"])


main()
