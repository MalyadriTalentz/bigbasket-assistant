# BigBasket Product Assistant: a RAG chatbot

## 1. Problem and users
Online grocery shoppers in India (BigBasket users) can't easily ask questions in plain language like *"a sulphate-free shampoo with a good rating"* or *"what Tata Sampann dals are there and what do they cost?"*. Keyword search needs exact product names and doesn't explain anything.
**Target users:** BigBasket shoppers comparing products by need, brand, price, discount and rating.
**Scope:** only what is in the catalogue (product, brand, category, price, MRP, discount, rating, description). Live stock, delivery, return policy, medical advice and general knowledge are **out of scope** and get declined.

## 2. Dataset
- **Source:** [BigBasket Entire Product List (~28K datapoints), Kaggle, surajjha101](https://www.kaggle.com/datasets/surajjha101/bigbasket-entire-product-list-28k-datapoints), scraped from bigbasket.com (2022 snapshot). This is the dataset used in the [EDA notebook](https://www.kaggle.com/code/ridamahmood005/indian-grocery-supermarket-big-basket-eda) we were given.
- **Rejected:** [chinmayshanbhag/big-basket-products](https://www.kaggle.com/datasets/chinmayshanbhag/big-basket-products). It has 8,208 rows with only name, brand, price and category: no descriptions or ratings, so there is nothing for RAG to chunk or ground an explanation in.
- **Size:** 27,555 rows, 10 columns (`product, category, sub_category, brand, sale_price, market_price, type, rating, description`), 11 categories and 90 sub-categories. 68% of rows have ratings. Descriptions have a median of 62 words and a maximum of 734.

**Preprocessing (`ingest.py → clean`)**
| Step | Why | Effect |
|---|---|---|
| Drop rows with no product name | unusable | -1 |
| Remove promo boilerplate + URLs ("For Beauty tips… visit https://bigbasket.blog/", "Click here for recipes…") | 1,579 descriptions had them; noise for embeddings | |
| Fix mojibake (`Â`, `Ã‚`) | bad encoding in source | |
| Drop exact duplicates (product + brand + price + description) | repeated rows waste top-k slots | -1,375 |
| Compute `discount %` = 1 − sale/MRP | users ask about discounts | |
| Missing rating → "not rated" | 8,626 rows have no rating | |

Result: **26,179 products → 29,520 chunks**.

## 3. Pipeline and design choices
```
CSV → clean → chunk (header + description) → MiniLM embeddings → Chroma (cosine)
question → (price in question? → metadata filter) → embed → top-5 retrieval → distance gate (>0.60 → decline) → gpt-oss-120b with grounded prompt → answer + [n] citations + sources
```
| Stage | Choice | Reason |
|---|---|---|
| Chunking | One chunk per product; descriptions over **150 words** split with a **30-word (20%) overlap**. **Every chunk repeats the product header** (name, brand, category, price, MRP, discount, rating) | 89.5% of products fit in one chunk, so products are never mixed. 150 words + header ≈ 230 tokens, under MiniLM's 256-token limit, so nothing is silently truncated. The repeated header keeps every chunk self-contained, so a description fragment still carries its price. |
| Embeddings | `all-MiniLM-L6-v2` (384-dim), Chroma's built-in ONNX version | Free, runs locally on CPU (indexing took ~7 min on a laptop), and strong for short English product text. No API key or GPU needed. |
| Vector store | ChromaDB `PersistentClient`, HNSW index, cosine distance | Persists to disk (`chroma_db/`), so it is built once and the app starts instantly. Stores metadata (price, rating, brand) for the source cards. |
| Retrieval | top-k = 5 | Enough to list or compare a few options while keeping the prompt small. Recall was 24/24 at k=5 (§5). Results are de-duplicated on product + brand + price (fetch 2k, keep k), because the catalogue repeats some products under new ids. |
| Price filter | If the question names a price ("under Rs 100", "for 40₹", "above 500 rupees"), a regex turns it into a Chroma `where={"price": {"$lte"/"$gte": N}}` filter; `₹` is rewritten to "Rs" | Embeddings ignore numbers: before this, only 1 of 5 results for "dishwash under Rs 100" was under Rs 100, and a user's "what food item can I buy for 40₹" was declined. Now 5/5 results are in range. |
| Comparison split | "Compare X and Y", "difference between X and Y" and "X vs Y" run one search per item (top 3 each), and a one-word item borrows the product word from the other ("Maggi" → "Maggi noodles"). Each search first keeps only records containing the item's brand word (Chroma `where_document` `$contains`, case variants), and falls back to plain semantic search if none do | With one search, "Compare Maggi and Yippee noodles" returned 5 Maggi records, and the model then falsely said the catalogue had no Yippee (see §5). Now 3 Maggi + 3 Yippee records are retrieved. The keyword step exists because the bare word "Yippee" embeds near deodorants and diapers (d ≈ 0.78), so "Maggi vs Yippee" still found no Yippee with embeddings alone. |
| Decline layer 1 | Decline **before** calling the LLM if the best cosine distance is > 0.60 | Clearly off-topic questions (IPL 0.80, coding 0.81, iPhone 0.63) never reach the LLM, which saves a call and removes the chance to hallucinate. It started at 0.50 (§4) but blocked real price questions: a filtered search only looks at products in the price range, so its best match scores ~0.56. Borderline off-topic questions (weather 0.53, paracetamol 0.555) now pass the gate and are declined by layer 2. |
| Ranking route | "cheapest", "most expensive", "biggest discount", "best/top rated" → fetch the 1,000 nearest records, keep those whose **name, brand or product type** contains the subject words ("olive oil", "shampoo"), falling back to the category line, then sort by price / discount / rating and send the top 8 with a `Sorted:` note. Records that match by name **skip the distance gate** | Top-5 similarity can't rank a category: "biggest olive-oil discount" answered Voila 50% when the true answer is Bertolli 67% (148 olive oils in the catalogue). The note lets the model say "biggest" truthfully (prompt rule 4 exception) and tells it to skip misfits such as a hair colour named "Shampoo Colour Shade". Name before category because "pasta" also appears in the sub-category "Noodle, Pasta, Vermicelli", which let Rs 10 noodles win "cheapest pasta". The gate skip is needed because a sorted list of cheap items can sit far from the query in embedding space (0.61 for pasta), which declined a valid question. |
| Generation | Groq `openai/gpt-oss-120b`, temperature 0; **falls back to `openai/gpt-oss-20b`** if 120b's daily quota is used up | Strongest model available on Groq's free tier (~1–2 s per answer). Temperature 0 for repeatable answers. Each Groq model has its own free daily token quota (200K for 120b); our eval runs used up 120b's, which would have broken the live app, hence the fallback. The UI shows which model answered and a clear message if every quota is used. *We planned Llama-3.3-70B, but Groq no longer serves it.* |
| Decline layer 2 | The prompt makes the model output an exact decline sentence when no record is relevant; the app detects it | Catches questions that pass the gate. With the gate switched off, the LLM alone still declined 7/7 out-of-scope questions, so the two layers are independent safety nets. |
| Citation clean-up | Regex converts `【1†L1-L9】` → `[1]` | gpt-oss's trained citation habit survives prompting (see §4, v3). |

**Alternatives considered:** a no-code RAG platform (Dify). We rejected it because the brief requires a Streamlit interface, and we wanted chunking, retrieval and testing in code we can explain and measure. We also considered `sentence-transformers` + FAISS; Chroma gives the same MiniLM model plus persistence and metadata with fewer dependencies.

## 4. Prompt iteration: initial → refinement → final
Every version was run on the full test set (`python eval.py --full`). Logs and prompt texts are in `results/`.

| Version | What we changed | Why (observed in the previous run) | In-scope wrongly declined | Cites `[n]` | Rs prices grounded |
|---|---|---|---|---|---|
| **v1** (initial) | 5 rules: context only, cite [n], exact decline sentence, no outside knowledge, short answers | | 1/18 | 4/17 | 17/17 |
| **v2** | + answer partial questions and say what's missing; + "you only see a few records, never claim *cheapest/best/only in the catalogue*"; + only list products that fit; + "never use 【】" | v1 declined "Compare Maggi and Yippee" entirely. v1 claimed "*the highest-rated dog food **in the catalogue***" and "*the **only** dish-wash under Rs 100*" after seeing only 5 records. v1 cited as `【1】` / `【1†L1-L9】` | 0/18 | 3/18 | 18/18 |
| **v3** | Citation rule rewritten with an exact example line | v2's "never use 【】" had no effect | 0/18 | 17/18 | 18/18 |
| v3 + fix | v3 + regex post-processing of leftover `【n】` | v3 still left 5 `【】` marks inside answers; the prompt alone can't remove the model's habit | 0/18 | 18/18 | 18/18 |
| v4 | + price filter, `₹`→Rs, gate 0.50 → 0.60, friendlier decline message; 2 price tests added (20 in-scope) | Testing the live app, "what food item can I buy for 40₹" was declined (best distance 0.501) | 0/20 | 20/20 | 20/20 |
| v5 | + one search per item for comparisons, with a brand-keyword filter; dedupe on product + brand + price; "Maggi vs Yippee" test added (21 in-scope) | Maggi/Yippee hallucination (retrieval returned no Yippee); Tata Sampann product shown twice | 0/21 | 21/21 | 20/21\* |
| **final** | + ranking route (sort the whole matching category) with a `Sorted:` note; prompt rule 4 exception; model fallback; 4 ranking tests with pandas-verified answers (24 in-scope) | Olive-oil answer wrong catalogue-wide | **0/24** | **24/24** | **24/24** |

Lesson: prompt changes fixed *behaviour* (partial answers, overclaiming). A *formatting* habit trained into the model needed a deterministic code fix.

Final system prompt (`rag.py`):
```
You are a shopping assistant for BigBasket, an Indian online grocery store.
Answer ONLY using the numbered product records in the context. Rules:
1. Every fact (price, MRP, discount, rating, brand, ingredient, use) must come from the context.
   Cite with plain ASCII square brackets after each fact, exactly like this example line:
   - **Unsalted Butter** by Amul – Rs 48, rating 4.2/5 [2]
   Never use 【】 brackets, † marks or line ranges.
2. If no record is relevant to the question, reply with exactly: "<DECLINE>" and nothing else.
3. If the records answer only part of the question, answer that part and say clearly what you could not find.
4. You only see the few best-matching records, not the whole catalogue. Never say a product is the cheapest,
   best, only or biggest "in the catalogue"; say "among the matching products" instead.
5. Only list products that fit what was asked (e.g. no pet products for a question about human shampoo).
6. Do not use outside knowledge, do not guess, and do not give medical or health advice beyond what a record states.
7. Prices are in Indian Rupees (Rs) from the catalogue snapshot; say so if the user asks about current prices or stock.
8. Keep answers short: a direct answer, then up to 5 bullet points of matching products with price and rating.
```

## 5. Testing and results
`eval.py` has 32 queries (the metrics below are from the last full run, before the pasta test was added): 24 in-scope (lookup, attribute, price, comparison, ranking, brand, Hinglish, typo) and 7 unsupported (weather, IPL, coding, return policy, delivery, medical, iPhone). Per-query answers are in `eval_results.csv`.

**Metrics (automatic):**
- **Retrieval hit@5:** an expected keyword or brand (e.g. "yippee", "tata sampann") appears in the top 5 retrieved records.
- **Decline accuracy:** whether each question is declined or answered as expected.
- **Citations:** the answer contains `[n]`.
- **Price groundedness:** every "Rs X" in the answer equals a price or MRP of a retrieved record, or a number the user typed.

| Metric (final pipeline) | Result |
|---|---|
| Retrieval hit@5 | **24/24** |
| Out-of-scope declined (gate + LLM) | **7/7** |
| Out-of-scope declined by the LLM alone (`--no-gate`) | **7/7** |
| In-scope wrongly declined | **0/24** |
| Answers citing sources | **24/24** |
| Answers with every Rs price grounded in a source | **24/24**\* |
| Answer correctness, automatic (expected item mentioned) | 23/24 |
| **Answer correctness, after manual review** | **23/24** (cheapest shampoo picked a hair colour, see below) |

The ranking tests' expected answers come from a pandas sort over the full CSV, not from the chatbot. These numbers are from the last full run (`results/v7_ranking_full.log`, gpt-oss-120b). After it we strengthened the `Sorted:` note to fix the shampoo miss. That fix is so far verified only by one spot check, answered by the gpt-oss-20b fallback, because the run used up 120b's daily quota. **Rerun `python eval.py --full` once the quota resets.**

\* In the previous run (v5), one answer was flagged: it said Yippee's options "stay below **Rs 62**". That's a correct bound (they cost Rs 40.5 and Rs 61.2), not an invented price: a false positive of our strict check, which we keep strict on purpose. We also checked the non-price claims in the "Maggi vs Yippee" answer ("15% of daily iron", "25% less salt", "2 masala sachets") against the source text; all are there.

### AI errors and failure analysis
| Query | What happened | Root cause | Actionable fix |
|---|---|---|---|
| "Compare Maggi and Yippee noodles" | **Hallucination.** The final answer says "*the catalogue does not contain any Yippee noodle products*", which is false: the dataset has 15 Yippee products. Our automatic metric counted it as correct because it mentions "Yippee". | Retrieval returned 5 Maggi records (one embedding for a two-brand question). The model then made a catalogue-wide claim despite rule 4. | **Fixed:** one search per compared item, plus a brand-keyword filter for short forms like "Maggi vs Yippee". The answer now compares 3 Maggi and 3 Yippee products, and the ratings it quotes (4.2–4.4 for Maggi) match the data. |
| "Which olive oil has the biggest discount?" | **Wrong answer in every run up to v5.** Said Voila "has the biggest discount" (50% off). Our first manual review missed this, treating it as a wording issue. **We then made our own error:** a pandas check limited to the "Oil" category said Oleev (66%) was the answer. Re-checking all 148 olive oils across every category, the true answer is **Bertolli Extra Light Olive Oil, 66.7% off** (it's filed under "Gourmet & World Food"). Lesson: verify the verifier. | RAG retrieves 5 records and can't rank the whole catalogue; the model also ignored rule 4 | **Fixed:** ranking route. The answer is now Bertolli 67%, which matches the full-CSV ground truth |
| "What is the cheapest shampoo?" (v7) | Answered with **Garnier "Shampoo Colour Shade"** (Rs 29.25), which is a hair colour; the true cheapest shampoo is Dabur Vatika at Rs 30. In another run the same question was answered correctly, so the model is not fully deterministic even at temperature 0 | The subject filter matches "shampoo" in the product name; the model ignored rule 5 (only list products that fit) | `Sorted:` note now tells the model to check each record's Category line and skip misfits. Spot-checked once (correct, Vatika) |
| "which is the cheapest pasta" (found testing the live app) | Declined as out of scope | The subject filter matched "pasta" in the category "Noodle, Pasta, Vermicelli", so Rs 10–20 noodles sorted first; they sit at distance 0.61, over the 0.60 gate | **Fixed:** match name/brand/type before category; name-matched ranked records skip the gate. Now answers Weikfield Instant Pasta – Tomato Salsa, Rs 22, which matches pandas over all 203 pasta products (spot check) |
| (all questions, live app) | After our eval runs, gpt-oss-120b returned *429: rate limit reached, tokens per day 200,000* | Each eval run costs ~70K tokens, and the live app shares the same key | Fallback to gpt-oss-20b (own quota) + a clear quota message in the UI. Don't run evals on the demo day |
| "Cheap dishwash liquid under Rs 100" | Only 1 of 5 retrieved records was under Rs 100, so the answer listed just one product | Semantic search ignores numbers | **Fixed:** price filter. Now 5/5 results are under Rs 100 |
| "what food item can I buy for 40₹" (found testing the live app) | Declined as out of scope | MiniLM doesn't know `₹` (the catalogue says "Rs"), and the best distance 0.501 was just over the 0.50 gate | **Fixed:** `₹`→Rs, price filter, gate 0.60. Now answers with four Rs 40 items |
| "Suggest a sulphate free shampoo" | 3 of 5 answers are dog shampoos, despite rule 5 | The question doesn't say "for humans"; retrieval ranks pet shampoos that mention "sulphate free" highly | Ask a clarifying question, or filter by category when the intent is clear |
| "Tata Sampann toor dal" | The same product appears twice in the top 5 | Near-duplicate rows (different id, slightly different text) survive exact dedup | **Fixed:** retrieval dedupes on product + brand + price. The freed slot surfaced Tata Sampann Organic Toor Dal |
| "Weather in Bangalore" | Not declined at threshold 0.55 | "Bangalore" matched the grape variety "Bangalore Blue" (d = 0.528) | Threshold lowered to 0.50, later raised to 0.60 for price questions; the LLM layer declines it either way |
| (all v1 answers) | Citations as `【1†L1-L9】` | gpt-oss's trained citation format | Prompt example + regex (v3 / final) |
| (eval itself) | v1 scored "Tata Sampann" as missed although the answer named it | The model writes `Tata Sampann` (narrow no-break space) | Normalise whitespace before matching |

## 6. Recommendation
For need, brand and attribute questions, plain RAG over self-contained product chunks plus two decline layers works well: 24/24 retrieval, 7/7 declines, 24/24 citations and grounded prices. Pure similarity search fails on three question types, and each now has a targeted retrieval step: numeric limits (metadata filter), comparisons (one search per item) and rankings (sort the whole matching category). The remaining risks are the model occasionally picking a misfit record from a sorted list (shampoo vs hair colour), and Groq's free daily quota. For a production version: a paid LLM tier, and a category/type metadata filter so misfits never reach the model.

## 7. Run it
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python ingest.py                  # one-time, ~7 min: builds chroma_db/
export GROQ_API_KEY=your_key      # free at console.groq.com
streamlit run app.py
python eval.py                    # retrieval + decline metrics (no key needed)
python eval.py --full             # also checks the LLM answers
python eval.py --full --no-gate   # tests the LLM's own declining
```
