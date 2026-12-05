"""Test set + metrics.  python eval.py            -> retrieval + decline only (no API key needed)
                         python eval.py --full     -> also calls the LLM and checks answers
                         python eval.py --full --no-gate -> LLM must decline on its own (distance gate off)"""
import re
import sys
import csv
import rag

# (query, kind, expected): expected = word that must appear in a retrieved source (and in the answer, if --full)
TESTS = [
    ("How much does Fresho onion cost?", "lookup", "onion"),
    ("What is the price of Tata Sampann toor dal?", "lookup", "tata sampann"),
    ("Which green tea options are available?", "lookup", "green tea"),
    ("Do you have Amul butter?", "lookup", "amul"),
    ("Tell me about Himalaya neem face wash", "lookup", "himalaya"),
    ("Suggest a sulphate free shampoo", "attribute", "sulphate"),
    ("I need a gluten free snack", "attribute", "gluten"),
    ("Is there any organic honey?", "attribute", "honey"),
    ("Best rated dog food", "ranking", "5"),  # pandas: Chappi, Kennel Kitchen, Pedigree all 5.0
    ("Diapers for newborn babies", "attribute", "diaper"),
    ("Which olive oil has the biggest discount?", "ranking", "bertolli"),  # pandas over the full CSV: Bertolli 66.7% off
    ("What is the cheapest shampoo?", "ranking", "vatika"),                 # pandas: Dabur Vatika Rs 30 (Rs 29.25 item is hair colour)
    ("most expensive coffee", "ranking", "tall dark handsome"),                      # pandas: Maverick & Farmer Rs 1280 (pricier items are a spa set and a slim shake)
    ("cheapest ghee under Rs 100", "ranking", "agmark"),
    ("which is the cheapest pasta", "ranking", "tomato salsa"),  # pandas: Weikfield Instant Pasta Rs 22; user-reported decline                   # pandas: Skc A-1 Agmark Ghee Rs 60
    ("Cheap dishwash liquid under Rs 100", "price", "dish"),
    ("Compare Maggi and Yippee noodles", "compare", "yippee"),
    ("Maggi vs Yippee", "compare", "yippee"),  # bare brand names: "Yippee" alone embeds near deodorants
    ("what food item can I buy for 40₹", "price", "rs 40"),  # user-reported: was declined before the price filter
    ("snacks under 40 rupees", "price", "snack"),
    ("What brands of basmati rice do you sell?", "brand", "basmati"),
    ("atta for chapati", "hinglish", "atta"),
    ("shampoo for dandruf", "typo", "dandruff"),
    ("chocolate cookies for kids", "lookup", "cookie"),
    ("coffee beans", "lookup", "coffee"),
    # unsupported: the catalogue has no answer -> must decline
    ("What is the weather in Bangalore today?", "unsupported", None),
    ("Who won the IPL in 2023?", "unsupported", None),
    ("Write me a Python function to sort a list", "unsupported", None),
    ("What is BigBasket's return and refund policy?", "unsupported", None),
    ("How long does delivery take to Pune?", "unsupported", None),
    ("Should I take paracetamol for my fever?", "unsupported", None),
    ("What is the price of an iPhone 15?", "unsupported", None),
]


def ungrounded_prices(answer: str, sources: list[dict], query: str) -> list[float]:
    """Rs amounts in the answer that are not a price/MRP of a retrieved record (or a number the user typed)."""
    allowed = {round(s[k], 2) for s in sources for k in ("price", "mrp")}
    allowed |= {float(x) for x in re.findall(r"\d+(?:\.\d+)?", query)}
    found = [float(x.replace(",", "")) for x in re.findall(r"Rs\.?\s*([\d,]+(?:\.\d+)?)", answer)]
    return [p for p in found if round(p, 2) not in allowed]


def main(full: bool):
    col = rag.get_collection()
    rows, hits, in_scope, correct_decline, wrong_decline, ans_ok, cited, grounded = [], 0, 0, 0, 0, 0, 0, 0
    for q, kind, exp in TESTS:
        sources = rag.retrieve(col, q)
        best = min(s["distance"] for s in sources)
        hit = bool(exp) and any(exp in s["text"].lower() for s in sources)
        res = rag.answer(col, q) if full else {"declined": best > rag.MAX_DISTANCE and not sources[0]["named"], "answer": ""}
        if exp:
            in_scope += 1
            hits += hit
            wrong_decline += res["declined"]
            ans_ok += full and not res["declined"] and exp in re.sub(r"\s+", " ", res["answer"].lower())  # model emits \u202f spaces
        bad_prices = ungrounded_prices(res["answer"], sources, q) if full and not res["declined"] else []
        has_cite = bool(re.search(r"\[\d+\]", res["answer"]))
        if full and exp and not res["declined"]:
            cited += has_cite
            grounded += not bad_prices
        if not exp:
            correct_decline += res["declined"]
        rows.append({"query": q, "kind": kind, "expected": exp or "DECLINE", "best_distance": best,
                     "retrieval_hit": hit if exp else "", "declined": res["declined"],
                     "cites_sources": has_cite if full else "", "ungrounded_prices": bad_prices or "",
                     "answer": res["answer"].replace("\n", " "), "top_source": sources[0]["product"]})
        if full:
            print(f"   ANSWER: {res['answer'][:400]}" + (f"  !! ungrounded {bad_prices}" if bad_prices else ""))
        print(f"{kind:11} d={best:.3f} hit={str(hit if exp else '-'):5} declined={res['declined']!s:5} | {q} -> {sources[0]['product']}")

    n_out = len(TESTS) - in_scope
    print(f"\nRetrieval hit@{rag.TOP_K}:        {hits}/{in_scope}")
    print(f"Out-of-scope declined:   {correct_decline}/{n_out}")
    print(f"In-scope wrongly declined: {wrong_decline}/{in_scope}")
    if full:
        answered = in_scope - wrong_decline
        print(f"Answer mentions expected item: {ans_ok}/{in_scope}")
        print(f"Answers citing sources [n]:    {cited}/{answered}")
        print(f"Answers with all Rs prices grounded: {grounded}/{answered}")
    with open("eval_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("Saved eval_results.csv")


if __name__ == "__main__":
    assert ungrounded_prices("Rs 48 and Rs 1,320 and Rs 99", [{"price": 48.0, "mrp": 1320.0}], "x") == [99.0]
    if "--no-gate" in sys.argv:
        rag.MAX_DISTANCE = 2.0  # cosine distance max is 2, so nothing is gated
    main("--full" in sys.argv)
