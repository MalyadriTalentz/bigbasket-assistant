"""Build the vector store: clean CSV -> chunk -> embed -> Chroma.  Run once: python ingest.py"""
import gzip
import os
import re
import shutil
import pandas as pd
import chromadb
from tokenizers import Tokenizer

CSV = "data/bigbasket_products.csv"
DB_DIR = "chroma_db"
COLLECTION = "bigbasket"
MAX_TOKENS = 256      # Chroma's MiniLM embedder truncates at 256 tokens ([CLS]/[SEP] included): a chunk must fit whole
OVERLAP_TOKENS = 40   # ~20% of the description budget, so a sentence cut at a chunk boundary appears whole in one chunk
# the exact tokenizer Chroma embeds with (downloaded on first use of its default embedding function)
TOKENIZER = os.path.expanduser("~/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx/tokenizer.json")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["product"]).copy()
    for c in ["product", "brand", "category", "sub_category", "type", "description"]:
        df[c] = df[c].fillna("").astype(str).str.strip()
    d = df["description"]
    d = d.str.replace(r"(For Beauty tips|Click here)[^.]*?https?://\S+", " ", regex=True)  # store promo boilerplate
    d = d.str.replace(r"https?://\S+", " ", regex=True)
    d = d.str.replace(r"Ã‚|Â", " ", regex=True)  # mojibake from a bad encoding in the source
    df["description"] = d.str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.drop_duplicates(subset=["product", "brand", "sale_price", "description"])
    df["discount"] = ((1 - df["sale_price"] / df["market_price"]) * 100).round().clip(lower=0).astype(int)
    return df


def header(r) -> str:
    rating = f"{r.rating}/5" if pd.notna(r.rating) else "not rated"
    return (f"{r['product']} by {r.brand}. Category: {r.category} > {r.sub_category} > {r['type']}. "
            f"Price: Rs {r.sale_price:g} (MRP Rs {r.market_price:g}, {r.discount}% off). Rating: {rating}.")


def load_tokenizer() -> Tokenizer:
    tok = Tokenizer.from_file(TOKENIZER)
    tok.no_truncation()  # we need true lengths; the file's own setting would cut at 128 and hide overflow
    tok.no_padding()
    return tok


def chunk(prefix: str, desc: str, tok: Tokenizer, max_tokens=MAX_TOKENS, overlap=OVERLAP_TOKENS) -> list[str]:
    """Split desc so every "prefix + part" is at most max_tokens; consecutive parts share ~overlap tokens."""
    whole = f"{prefix} {desc}".strip()
    if len(tok.encode(whole).ids) <= max_tokens:
        return [whole]
    budget = max_tokens - len(tok.encode(prefix).ids)  # prefix count already includes [CLS]/[SEP]
    words = desc.split()
    cost = [len(e.ids) for e in tok.encode_batch(words, add_special_tokens=False)]  # WordPiece splits per word
    parts, i = [], 0
    while i < len(words):
        j, used = i, 0
        while j < len(words) and used + cost[j] <= budget:
            used += cost[j]
            j += 1
        j = max(j, i + 1)  # a single word longer than the budget still moves forward
        parts.append(" ".join(words[i:j]))
        if j == len(words):
            break
        k, back = j, 0  # step back ~overlap tokens for the next part
        while k > i + 1 and back + cost[k - 1] <= overlap:
            back += cost[k - 1]
            k -= 1
        i = k
    return [f"{prefix} {p}" for p in parts]


def main():
    df = clean(pd.read_csv(CSV))
    tok = load_tokenizer()
    ids, docs, metas = [], [], []
    for _, r in df.iterrows():
        # every chunk repeats the product header so a retrieved chunk is self-contained
        for j, doc in enumerate(chunk(f"{header(r)} Description:", r.description, tok)):
            ids.append(f"{r['index']}-{j}")
            docs.append(doc)
            metas.append({"product_id": int(r["index"]), "product": r["product"], "brand": r.brand,
                          "category": r.category, "sub_category": r.sub_category, "type": r["type"],
                          "price": float(r.sale_price), "mrp": float(r.market_price),
                          "rating": float(r.rating) if pd.notna(r.rating) else -1.0, "chunk": j})
    longest = max(len(e.ids) for e in tok.encode_batch(docs))
    assert longest <= MAX_TOKENS, f"a chunk has {longest} tokens and would be truncated"
    print(f"longest chunk: {longest} tokens (limit {MAX_TOKENS}), {len(docs)} chunks")

    # start from an empty folder: delete_collection leaves the old HNSW folder and a bloated full-text index behind
    shutil.rmtree(DB_DIR, ignore_errors=True)
    client = chromadb.PersistentClient(path=DB_DIR)
    # default embedding function = all-MiniLM-L6-v2 (384-dim) via ONNX; cosine distance for sentence embeddings
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    B = 2000
    for i in range(0, len(ids), B):
        col.add(ids=ids[i:i + B], documents=docs[i:i + B], metadatas=metas[i:i + B])
        print(f"indexed {min(i + B, len(ids))}/{len(ids)}")
    print(f"{len(df)} products -> {len(ids)} chunks in {DB_DIR}/")
    # gzipped copy for GitHub (raw file is over its 100 MB limit); rag.get_collection unpacks it
    with open(f"{DB_DIR}/chroma.sqlite3", "rb") as src, gzip.open(f"{DB_DIR}/chroma.sqlite3.gz", "wb") as dst:
        shutil.copyfileobj(src, dst)


if __name__ == "__main__":
    t = load_tokenizer()
    assert chunk("Head.", "short text", t) == ["Head. short text"]
    long = " ".join(f"word{i}" for i in range(400))
    ps = chunk("Head.", long, t, max_tokens=60, overlap=10)
    assert all(len(t.encode(p).ids) <= 60 for p in ps), "a part exceeds the limit"
    assert ps[0].split()[1] == "word0" and ps[-1].split()[-1] == "word399", "start or end lost"
    assert ps[1].split()[1] in ps[0].split(), "no overlap between consecutive parts"
    main()
