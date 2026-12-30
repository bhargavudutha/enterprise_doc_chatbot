"""Chat UI. Run: streamlit run ui/streamlit_app.py"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
HEADERS = {"X-API-Key": os.getenv("API_KEY", "")} if os.getenv("API_KEY") else {}

st.set_page_config(page_title="Enterprise Document Chatbot", page_icon="📄")
st.title("📄 Enterprise Document Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []


def api(method: str, path: str, **kw):
    r = requests.request(method, f"{API_URL}{path}", headers=HEADERS, timeout=120, **kw)
    r.raise_for_status()
    return r.json()


with st.sidebar:
    st.header("Documents")
    dept = st.text_input("Department", value="general")
    files = st.file_uploader("Upload", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True)
    if files and st.button("Ingest"):
        for f in files:
            try:
                r = api("POST", "/documents", files={"file": (f.name, f.getvalue())}, data={"department": dept})
                st.success(f"{r['filename']}: {r['chunks']} chunks")
            except Exception as e:
                st.error(f"{f.name}: {e}")

    st.divider()
    try:
        for d in api("GET", "/documents"):
            c1, c2 = st.columns([4, 1])
            c1.caption(f"{d['filename']} · {d['department']} · {d['chunks']} chunks")
            if c2.button("🗑", key=d["doc_id"]):
                api("DELETE", f"/documents/{d['doc_id']}")
                st.rerun()
    except Exception as e:
        st.warning(f"API unreachable: {e}")

    filter_dept = st.text_input("Search only department (optional)")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        for s in m.get("sources", []):
            with st.expander(f"{s['filename']}" + (f" · p.{s['page']}" if s["page"] else "") + f" · {s['score']}"):
                st.write(s["snippet"])

if q := st.chat_input("Ask about your documents..."):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        try:
            res = api("POST", "/chat", json={"question": q, "department": filter_dept or None, "history": history})
            st.markdown(res["answer"])
            for s in res["sources"]:
                with st.expander(f"{s['filename']}" + (f" · p.{s['page']}" if s["page"] else "") + f" · {s['score']}"):
                    st.write(s["snippet"])
            st.session_state.messages.append({"role": "assistant", "content": res["answer"], "sources": res["sources"]})
        except Exception as e:
            st.error(f"Request failed: {e}")
