"""Streamlit UI.  Run: streamlit run app.py"""
import os
import re
import streamlit as st
import rag

st.set_page_config(page_title="BigBasket Product Assistant", page_icon="🛒")
st.title("🛒 BigBasket Product Assistant")
st.caption("Ask about products, brands, prices, discounts and ratings in the BigBasket catalogue "
           "(26K products, 2022 snapshot). Hinglish works too: *sabse sasta chawal*.")

EXAMPLES = ["Suggest a sulphate-free shampoo with a good rating",
            "Which olive oil has the biggest discount?",
            "Compare Maggi and Yippee noodles",
            "snacks under 40 rupees",
            "pyaaz ka rate kya hai"]


@st.cache_resource(show_spinner="Loading vector store...")
def load():
    return rag.get_collection()


try:
    col = load()
except Exception:
    st.error("Vector store not found. Build it first with `python ingest.py`.")
    st.stop()

if not os.environ.get("GROQ_API_KEY"):
    try:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]  # Streamlit Cloud stores the key in st.secrets
    except Exception:
        pass  # no key at all: the app still runs in search-only mode

with st.sidebar:
    st.subheader("Pipeline")
    st.markdown(f"- Embeddings: all-MiniLM-L6-v2\n- Vector store: Chroma ({col.count():,} chunks)\n"
                f"- Retrieval: top-{rag.TOP_K}, cosine, decline if distance > {rag.MAX_DISTANCE}\n"
                f"- Ranking questions: sorted over the whole catalogue\n"
                f"- LLM: {' → '.join(rag.MODELS)} (fallback on quota)")
    if not os.environ.get("GROQ_API_KEY"):
        st.warning("No GROQ_API_KEY: search-only mode (products are shown without an AI answer).")
    if st.button("Clear chat"):
        st.session_state.history = []

if "history" not in st.session_state:
    st.session_state.history = []


def source_card(s: dict):
    rating = s["rating"] if s["rating"] >= 0 else "n/a"
    st.markdown(f"**[{s['n']}] {s['product']}** · {s['brand']}  \n"
                f"Rs {s['price']:g} (MRP Rs {s['mrp']:g}) · ⭐ {rating} · {s['category']} > {s['sub_category']} · "
                f"distance {s['distance']}")
    st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))


def show(res: dict):
    if res.get("notes"):
        st.caption("🔎 " + " · ".join(res["notes"]))
    if res["declined"]:
        st.warning(res["answer"])
        st.caption(f"Why: {res['reason']}")
        return
    if res["answer"] is None:  # no LLM available: still useful, show what retrieval found
        st.warning(f"{res['llm_error']} Here are the matching products from the catalogue:")
        for s in res["sources"]:
            source_card(s)
        return
    st.markdown(res["answer"])
    st.caption(f"Answered by {res.get('model', '')}")
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", res["answer"])}
    with st.expander(f"Cited sources ({len(cited)})", expanded=True):
        for s in res["sources"]:
            if s["n"] in cited:
                source_card(s)
    others = [s for s in res["sources"] if s["n"] not in cited]
    if others:
        with st.expander(f"Other retrieved records ({len(others)}, not used in the answer)"):
            for s in others:
                source_card(s)


if not st.session_state.history:
    st.info("No questions yet. Type one below, or try an example:")
    for i, e in enumerate(EXAMPLES):
        if st.button(e, key=f"ex{i}"):
            st.session_state.pending = e

for q, res in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        show(res)

q = st.chat_input("Ask about a product...") or st.session_state.pop("pending", None)
if q:
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        if not q.strip():
            st.warning("Please type a question.")
            st.stop()
        try:
            with st.spinner("Searching the catalogue..."):
                res = rag.answer(col, q)
        except Exception as e:
            st.error(f"Something went wrong while answering: {e}")
            st.stop()
        show(res)
    st.session_state.history.append((q, res))
