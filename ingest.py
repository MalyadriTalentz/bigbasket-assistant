"""Build the vector store: clean CSV -> chunk -> embed -> Chroma.  Run once: python ingest.py"""
import gzip
import re
import shutil
import pandas as pd
import chromadb

CSV = "data/bigbasket_products.csv"
DB_DIR = "chroma_db"
COLLECTION = "bigbasket"
CHUNK_WORDS = 150   # header (~35 tokens) + 150 words (~200 tokens) stays under MiniLM's 256-token limit
OVERLAP_WORDS = 30  # 20% overlap so a sentence cut at a boundary still appears whole in one chunk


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


def chunk_words(text: str, size=CHUNK_WORDS, overlap=OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - overlap, step)]


def main():
    df = clean(pd.read_csv(CSV))
    ids, docs, metas = [], [], []
    for _, r in df.iterrows():
        h = header(r)
        # every chunk repeats the product header so a retrieved chunk is self-contained
        for j, part in enumerate(chunk_words(r.description) if r.description else [""]):
            ids.append(f"{r['index']}-{j}")
            docs.append(f"{h} Description: {part}".strip())
            metas.append({"product_id": int(r["index"]), "product": r["product"], "brand": r.brand,
                          "category": r.category, "sub_category": r.sub_category,
                          "price": float(r.sale_price), "mrp": float(r.market_price),
                          "rating": float(r.rating) if pd.notna(r.rating) else -1.0, "chunk": j})

    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass  # first run: nothing to delete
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
    assert chunk_words("a " * 10) == ["a " * 10]
    parts = chunk_words(" ".join(map(str, range(300))))
    assert len(parts[0].split()) == CHUNK_WORDS and parts[1].split()[0] == str(CHUNK_WORDS - OVERLAP_WORDS)
    assert parts[-1].split()[-1] == "299"
    main()
