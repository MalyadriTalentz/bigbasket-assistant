"""Retrieval + grounded generation over the BigBasket vector store."""
import gzip
import os
import re
import shutil
import chromadb
from groq import Groq, RateLimitError

DB_DIR = "chroma_db"
COLLECTION = "bigbasket"
TOP_K = 5
MAX_DISTANCE = 0.60  # cosine distance; best hit worse than this = nothing relevant. Price-filtered in-scope queries reach ~0.58; the LLM declines whatever off-topic slips through
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]  # 20b has its own Groq daily quota: fallback when 120b hits it
DECLINE = "That's outside what I can help with. I only answer questions about products in the BigBasket catalogue: prices, brands, ratings and descriptions."

SYSTEM_PROMPT = f"""You are a shopping assistant for BigBasket, an Indian online grocery store.
Answer ONLY using the numbered product records in the context. Rules:
1. Every fact (price, MRP, discount, rating, brand, ingredient, use) must come from the context.
   Cite with plain ASCII square brackets after each fact, exactly like this example line:
   - **Unsalted Butter** by Amul – Rs 48, rating 4.2/5 [2]
   Never use 【】 brackets, † marks or line ranges.
2. If no record is relevant to the question, reply with exactly: "{DECLINE}" and nothing else.
3. If the records answer only part of the question, answer that part and say clearly what you could not find.
4. You usually see only the few best-matching records, not the whole catalogue. Never say a product is the cheapest,
   best, only or biggest "in the catalogue"; say "among the matching products" instead. Exception: if the context
   starts with a "Sorted:" note, the records were ranked across every matching catalogue product, so [1] really is first.
5. Only list products that fit what was asked (e.g. no pet products for a question about human shampoo).
6. Do not use outside knowledge, do not guess, and do not give medical or health advice beyond what a record states.
7. Prices are in Indian Rupees (Rs) from the catalogue snapshot; say so if the user asks about current prices or stock.
8. Keep answers short: a direct answer, then up to 5 bullet points of matching products with price and rating."""


def get_collection():
    db = os.path.join(DB_DIR, "chroma.sqlite3")
    if not os.path.exists(db) and os.path.exists(db + ".gz"):
        # the raw file (166 MB) is over GitHub's 100 MB limit, so the repo ships it gzipped
        with gzip.open(db + ".gz") as src, open(db, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION)


PRICE = re.compile(r"\b(?:rs\.?|inr)\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:rs\b|rupees?\b)", re.I)
AT_LEAST = re.compile(r"\b(above|over|more than|at least|minimum)\b", re.I)


def price_filter(query: str) -> dict | None:
    """'under Rs 100' -> {"price": {"$lte": 100}}; 'above 500 rupees' -> $gte. None if the question names no price."""
    m = PRICE.search(query)
    if not m:
        return None
    return {"price": {"$gte" if AT_LEAST.search(query) else "$lte": float(m.group(1) or m.group(2))}}


COMPARE = re.compile(r"\b(?:compare|difference between)\s+(.+?)\s+(?:and|with|vs\.?|versus)\s+(.+)"
                     r"|(.+?)\s+(?:vs\.?|versus)\s+(.+)", re.I)
PER_ITEM_K = 3


def split_comparison(query: str) -> list[str]:
    """'Compare Maggi and Yippee noodles' -> ['Maggi noodles', 'Yippee noodles']; anything else -> [query]."""
    m = COMPARE.search(query)
    if not m:
        return [query]
    parts = [p.strip(" ?.,") for p in m.groups() if p]
    noun = parts[-1].split()[-1] if len(parts[-1].split()) > 1 else ""
    # "Maggi" alone matches Maggi soup and stock too, so lend it the product word from the last item
    return [p if len(p.split()) > 1 or not noun else f"{p} {noun}" for p in parts]


# (pattern, metadata field, highest first?, label). Ranking needs the whole catalogue, not the 5 nearest records.
RANKINGS = [
    (r"\b(cheapest|least expensive|lowest[- ]priced?|lowest price)\b", "price", False, "price, lowest first"),
    (r"\b(most expensive|costliest|highest[- ]priced?|highest price)\b", "price", True, "price, highest first"),
    (r"\b(biggest|highest|best|largest|maximum|max|most)\s+discounts?\b", "discount", True, "discount, highest first"),
    (r"\b(best|highest|top)[- ]rated\b|\b(best|highest|top) ratings?\b", "rating", True, "rating, highest first"),
]
RANK_POOL = 1000    # nearest candidates fetched before filtering and sorting (olive oil alone has 148 products)
RANK_MARGIN = 0.15  # fallback filter when no product names the subject: keep candidates this close to the best match
RANK_K = 8          # sorted records sent to the LLM; a few extra so it can skip misfits (e.g. "Shampoo Colour Shade")
STOP = set("""which what who is are the a an of for in on to with has have do does you i me my can could buy get
find show tell give list any some there available product products item items brand brands bigbasket catalogue
store under below above over less more than within at least rs inr rupees price priced""".split())


def rank_spec(query: str):
    """'Which olive oil has the biggest discount?' -> ('discount', True, label, 'Which olive oil has the ?'), else None."""
    if len(split_comparison(query)) > 1:
        return None
    for pat, field, desc, label in RANKINGS:
        if re.search(pat, query, re.I):
            return field, desc, label, re.sub(pat, " ", query, flags=re.I)
    return None


def sort_value(meta: dict, field: str) -> float:
    if field == "discount":
        return 1 - meta["price"] / meta["mrp"] if meta["mrp"] else 0.0
    return meta[field]  # unrated products have rating -1, so they sort last


def search(col, text: str, n: int, where, **kw) -> list[tuple]:
    res = col.query(query_texts=[text], n_results=n, where=where, **kw)
    return list(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]))


def retrieve(col, query: str, k: int = TOP_K) -> list[dict]:
    query = re.sub(r"₹\s*", "Rs ", query)  # catalogue text says "Rs"; MiniLM doesn't know the ₹ glyph
    where = price_filter(query)  # semantic search ignores numbers, so a price becomes a metadata filter
    parts = split_comparison(query)
    # one search per compared item, else one brand fills all top-k slots (Maggi crowded out Yippee)
    spec = rank_spec(query)
    named = False
    per_part = RANK_K if spec else k if len(parts) == 1 else PER_ITEM_K
    seen, out = set(), []
    for part in parts:
        hits = []
        if spec:
            field, desc, _, subject = spec
            pool = search(col, subject, RANK_POOL, where)
            # keep products whose name/category line names the subject ("olive oil", "shampoo"); plural-insensitive
            words = [w[:-1] if w.endswith("s") and len(w) > 3 else w
                     for w in re.findall(r"[a-z]+", re.sub(PRICE, " ", subject).lower()) if w not in STOP]
            # name + brand + product type first: "pasta" in the broad sub-category "Noodle, Pasta, Vermicelli" let noodles
            # win "cheapest pasta"; type is the last "A > B > type" step of the header line
            for line in (lambda h: f"{h[1]['product']} {h[1]['brand']} {h[0].split(' > ')[-1].split('. Price:')[0]}",
                         lambda h: h[0].split(" Description:")[0]):
                hits = [h for h in pool if words and all(w in line(h).lower() for w in words)]
                if hits:
                    named = True  # relevance comes from the name match, so answer() skips the distance gate
                    break
            if not hits and pool:  # subject words appear nowhere: fall back to "close to the best match"
                hits = [h for h in pool if h[2] <= pool[0][2] + RANK_MARGIN]
            hits.sort(key=lambda h: sort_value(h[1], field), reverse=desc)
        elif len(parts) > 1:
            # a bare brand embeds badly ("Yippee" alone matches deodorants), so first require the brand word in the text
            w = part.split()[0]
            variants = [{"$contains": v} for v in {w, w.lower(), w.title(), w.upper()}]
            hits = search(col, part, per_part * 2, where,
                          where_document=variants[0] if len(variants) == 1 else {"$or": variants})
        if not hits:
            hits = search(col, part, per_part * 2, where)  # fetch double so dedupe still leaves per_part
        kept = 0
        for doc, meta, dist in hits:
            key = (meta["product"], meta["brand"], meta["price"])  # catalogue repeats some products under new ids
            if key in seen or kept == per_part:
                continue
            seen.add(key)
            kept += 1
            out.append({"text": doc, "distance": round(dist, 3), "named": named, **meta})
    return [{"n": i + 1, **s} for i, s in enumerate(out)]


def answer(col, query: str, client: Groq | None = None) -> dict:
    """Returns {answer, sources, declined, reason}."""
    query = query.strip()
    if not query:
        return {"answer": "", "sources": [], "declined": True, "reason": "empty question"}
    sources = retrieve(col, query)
    best = min((s["distance"] for s in sources), default=None)  # min, not [0]: comparisons merge several searches
    # a sorted list of cheap/expensive items can sit far from the query in embedding space ("cheapest pasta" -> 0.61),
    # so ranked records that name the subject skip the gate
    if best is None or (best > MAX_DISTANCE and not sources[0]["named"]):
        return {"answer": DECLINE, "sources": [], "declined": True,
                "reason": f"no relevant product found (best distance {best if best is not None else '-'} > {MAX_DISTANCE})"}

    context = "\n\n".join(f"[{s['n']}] {s['text']}" for s in sources)
    if spec := rank_spec(query):
        context = (f"Sorted: every matching catalogue product was ranked by {spec[2]}; these are the top {len(sources)}. "
                   "Some may be a different kind of product (check each record's Category line, e.g. a hair colour is not "
                   f"a shampoo). Skip those; the first record that really fits the question is the answer.\n\n{context}")
    client = client or Groq(api_key=os.environ["GROQ_API_KEY"])
    for i, model in enumerate(MODELS):
        try:
            resp = client.chat.completions.create(
                model=model, temperature=0,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}])
            break
        except RateLimitError:
            if i == len(MODELS) - 1:
                raise
    text = resp.choices[0].message.content.strip()
    text = re.sub(r"【(\d+)[^】]*】", r"[\1]", text)  # gpt-oss sometimes ignores the prompt and uses its native 【1†L1】 cites
    if text.strip(' "') == DECLINE:  # exact match: a partial answer may mention what it couldn't find
        return {"answer": DECLINE, "sources": [], "declined": True, "reason": "model found no answer in the retrieved records"}
    return {"answer": text, "sources": sources, "declined": False, "reason": "", "model": model}
