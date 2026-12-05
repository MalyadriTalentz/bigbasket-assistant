"""Streamlit UI.  Run: streamlit run app.py"""
import os
import streamlit as st
from groq import RateLimitError
import rag

st.set_page_config(page_title="BigBasket Product Assistant", page_icon="🛒")
st.title("🛒 BigBasket Product Assistant")
st.caption("Ask about products, brands, prices, discounts and ratings in the BigBasket catalogue (27K products, 2022 snapshot).")

EXAMPLES = ["Which green tea brands are available and what do they cost?",
            "Suggest a sulphate-free shampoo with a good rating",
            "What is in Tata Sampann Toor Dal and how much is it?",
            "Show diapers for newborn babies under Rs 500"]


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
        pass  # no secrets file (local run without export): the error below explains what to do
if not os.environ.get("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is not set. Run `export GROQ_API_KEY=...` and restart the app.")
    st.stop()

with st.sidebar:
    st.subheader("Pipeline")
    st.markdown(f"- Embeddings: all-MiniLM-L6-v2\n- Vector store: Chroma ({col.count():,} chunks)\n"
                f"- Retrieval: top-{rag.TOP_K}, cosine, decline if distance > {rag.MAX_DISTANCE}\n- LLM: {' → '.join(rag.MODELS)} (fallback on quota)")
    if st.button("Clear chat"):
        st.session_state.history = []

if "history" not in st.session_state:
    st.session_state.history = []


def show(res: dict):
    if res["declined"]:
        st.warning(res["answer"])
        st.caption(f"Why: {res['reason']}")
        return
    st.markdown(res["answer"])
    st.caption(f"Answered by {res.get('model', '')}")
    with st.expander(f"Sources ({len(res['sources'])} retrieved records)"):
        for s in res["sources"]:
            rating = s["rating"] if s["rating"] >= 0 else "n/a"
            st.markdown(f"**[{s['n']}] {s['product']}** · {s['brand']}  \n"
                        f"Rs {s['price']:g} (MRP Rs {s['mrp']:g}) · ⭐ {rating} · {s['category']} > {s['sub_category']} · "
                        f"distance {s['distance']}")
            st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))


if not st.session_state.history:
    st.info("No questions yet. Try one of these:\n\n" + "\n".join(f"- {e}" for e in EXAMPLES))

for q, res in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        show(res)

if q := st.chat_input("Ask about a product..."):
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        if not q.strip():
            st.warning("Please type a question.")
            st.stop()
        try:
            with st.spinner("Searching the catalogue..."):
                res = rag.answer(col, q)
        except RateLimitError:
            st.error("The free AI quota for today is used up on every model. Please try again in a few hours.")
            st.stop()
        except Exception as e:
            st.error(f"Something went wrong while answering: {e}")
            st.stop()
        show(res)
    st.session_state.history.append((q, res))
