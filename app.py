"""Streamlit UI.  Run: streamlit run app.py   (colours and fonts: .streamlit/config.toml)"""
import html
import os
import re
import streamlit as st
import rag

st.set_page_config(page_title="BigBasket Intelligence", page_icon="🛒")

# Same look as the presentation (bigbasket-intelligence-website.html): deep green, lime accent, pill chips, soft glow
st.markdown("""<style>
:root{--forest:#173D27;--deep:#0E2A1A;--green:#A6CE39;--red:#ED1C24;--char:#231F20;--muted:#B9CDB0;
      --line:rgba(166,206,57,.30);--card:rgba(255,255,255,.07)}
[data-testid="stAppViewContainer"]{background:
  radial-gradient(40vw 40vw at 0% 0%,rgba(62,125,42,.45),transparent 70%),
  radial-gradient(34vw 34vw at 100% 15%,rgba(166,206,57,.16),transparent 70%),
  radial-gradient(34vw 34vw at 50% 110%,rgba(46,125,50,.35),transparent 70%),
  var(--deep)}
[data-testid="stHeader"],[data-testid="stBottom"]>div{background:transparent}
h1,h2,h3{letter-spacing:-.02em}
.logo{display:inline-flex;align-items:center;gap:8px;background:#fff;color:var(--char);border-radius:999px;padding:6px 16px;
      font-family:"Bricolage Grotesque",sans-serif;font-weight:800;font-size:1.05rem;box-shadow:0 2px 10px rgba(0,0,0,.18)}
.logo::before{content:"";width:9px;height:9px;border-radius:50%;background:var(--green)}
.hero h1{font-size:clamp(2rem,5vw,3rem);font-weight:800;line-height:1.05;margin:.6rem 0 .3rem}
.hero p{color:var(--muted);margin:0}
.plain{padding:12px 16px;border-radius:14px;background:rgba(166,206,57,.14);border:1px dashed var(--line);margin:.6rem 0}
.plain b{color:var(--green)}
.chips{display:flex;gap:6px;flex-wrap:wrap;margin:4px 0 8px}
.chips span{padding:3px 10px;border-radius:99px;font-size:.78rem;font-weight:700}
.chips.note span{background:var(--forest);color:var(--green);border:1px solid var(--line)}
.chips.src span{background:#DCEBB0;color:var(--forest)}
.tag{display:inline-block;font-size:.72rem;font-weight:700;padding:2px 9px;border-radius:99px;background:var(--red);color:#fff}
.tag.ok{background:var(--green);color:var(--char)}
.card{background:var(--card);border:1px solid var(--line);border-radius:20px;padding:14px 18px;margin:8px 0;
      box-shadow:0 10px 40px rgba(0,0,0,.25)}
.card h4{font-family:"Bricolage Grotesque",sans-serif;font-size:1.02rem;margin:0 0 2px;padding:0}
.card .n{color:var(--green);margin-right:6px}
.card .brand,.card .txt,.meta{color:var(--muted);font-size:.85rem}
.card .txt{margin-top:6px;line-height:1.45}
/* chat bubbles: user = lime, assistant = glass */
[data-testid="stChatMessage"]{background:var(--card);border:1px solid var(--line);border-radius:16px 16px 16px 4px}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){background:var(--green);border-color:var(--green);
      border-radius:16px 16px 4px 16px;width:88%;margin-left:auto}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) *{color:var(--char)!important;font-weight:700}
/* example questions and buttons as pill chips */
.stButton button{border-radius:999px;border:1px solid var(--line);background:var(--card);transition:transform .2s,border-color .2s}
.stButton button:hover{transform:translateY(-1px);border-color:var(--green);color:var(--green)}
[data-testid="stChatMessageAvatarAssistant"]{background:var(--green);color:var(--char)}
[data-testid="stChatMessageAvatarUser"]{background:var(--forest);color:var(--green)}
[data-testid="stChatInput"]{border:1px solid var(--line);border-radius:999px}
@media (prefers-reduced-motion:reduce){.stButton button{transition:none}}
</style>""", unsafe_allow_html=True)

st.markdown('<div class="hero"><span class="logo">BigBasket Intelligence</span>'
            "<h1>Meet your grocery intelligence assistant.</h1>"
            "<p>Ask about products, brands, prices, discounts and ratings in the BigBasket catalogue (26K products, "
            "2022 snapshot). Hinglish works too: <i>sabse sasta chawal</i>.</p></div>", unsafe_allow_html=True)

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
    st.markdown('<span class="logo">BigBasket Intelligence</span>', unsafe_allow_html=True)
    st.subheader("Pipeline")
    st.markdown(f"- Embeddings: all-MiniLM-L6-v2\n- Vector store: Chroma ({col.count():,} chunks)\n"
                f"- Retrieval: top-{rag.TOP_K}, cosine, decline if distance > {rag.MAX_DISTANCE}\n"
                f"- Ranking questions: sorted over the whole catalogue\n"
                f"- LLM: {' → '.join(rag.MODELS)} (fallback on quota)")
    if not os.environ.get("GROQ_API_KEY"):
        st.warning("No GROQ_API_KEY: search-only mode (products are shown without an AI answer).")
    if st.button("Clear chat"):
        st.session_state.history = []
    st.caption("Academic prototype on a public Kaggle dataset; not an official BigBasket product.")

if "history" not in st.session_state:
    st.session_state.history = []


def chips(items: list[str], kind: str) -> str:
    return f'<div class="chips {kind}">' + "".join(f"<span>{html.escape(i)}</span>" for i in items) + "</div>"


def source_card(s: dict):
    off = round((1 - s["price"] / s["mrp"]) * 100) if s["mrp"] else 0
    facts = [f"Rs {s['price']:g}", f"MRP Rs {s['mrp']:g}"] + ([f"{off}% off"] if off > 0 else [])
    facts += [f"⭐ {s['rating']:g}" if s["rating"] >= 0 else "not rated", f"{s['category']} › {s['sub_category']}",
              f"distance {s['distance']}"]
    text = s["text"][:400] + ("..." if len(s["text"]) > 400 else "")
    st.markdown(f'<div class="card"><h4><span class="n">[{s["n"]}]</span>{html.escape(s["product"])}</h4>'
                f'<div class="brand">{html.escape(s["brand"])}</div>{chips(facts, "src")}'
                f'<div class="txt">{html.escape(text)}</div></div>', unsafe_allow_html=True)


def show(res: dict):
    if res.get("notes"):
        st.markdown(chips(["🔎 " + n for n in res["notes"]], "note"), unsafe_allow_html=True)
    if res["declined"]:
        st.markdown(f'<span class="tag">Outside the catalogue</span>\n\n{html.escape(res["answer"])}', unsafe_allow_html=True)
        st.markdown(chips([f"No sources: {res['reason']}"], "src"), unsafe_allow_html=True)
        return
    if res["answer"] is None:  # no LLM available: still useful, show what retrieval found
        st.warning(f"{res['llm_error']} Here are the matching products from the catalogue:")
        for s in res["sources"]:
            source_card(s)
        return
    st.markdown(res["answer"])
    st.markdown(f'<span class="tag ok">Answered by {html.escape(res.get("model") or "")}</span>', unsafe_allow_html=True)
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
    st.markdown('<div class="plain"><b>Ask about BigBasket products.</b> Try a product search, a price question, '
                "a comparison or a ranking. Every answer shows the catalogue records it used.</div>",
                unsafe_allow_html=True)
    for i, e in enumerate(EXAMPLES):
        if st.button(e, key=f"ex{i}"):
            st.session_state.pending = e

for q, res in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        show(res)

q = st.chat_input("Ask about products, prices, ratings...") or st.session_state.pop("pending", None)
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
