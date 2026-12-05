# implementation.md — Book-Grounded PYQ Answering RAG (Verbatim, Diagram-Aware)

> Goal: Given a Previous Year Question (PYQ), return **only exact lines from 3–4 designated books**, with book + page citations, the **page numbers of relevant diagrams**, and the **actual extracted diagram images**. No hallucination, no paraphrase, no self-written filler lines.

---

## 0. The Core Design Idea (read this first)

A normal RAG pipeline is: *retrieve chunks → LLM writes an answer*. That is exactly where hallucination and paraphrasing come from. So this system is deliberately **extractive, not generative**:

1. The LLM **never writes answer text**.
2. Every sentence in every book is stored with a unique ID (`book_id:page:sentence_no`).
3. Retrieval + reranking + (optionally) an LLM only **choose sentence IDs**.
4. The final answer is **assembled by plain code** by looking up those IDs in the database and copying the stored text.
5. A **verifier** re-checks that every output string is a substring of the original book page text. If not, it is dropped.
6. If nothing scores above a threshold → the system says **"Not found in the designated books"** instead of guessing.

This one decision solves Problems 1, 2 and most of 3 by construction. The LLM becomes a *selector/ranker*, not a *writer*.

### Problem → Module map

| Problem | Requirement | Solved by |
|---|---|---|
| 1 | Only 3–4 designated books | Closed corpus + `book_id` allow-list filter in every query (§6, §9) |
| 2 | Verbatim lines, no hallucination, no extra lines | ID-only selection + code-assembled output + substring verifier + abstention (§10, §11) |
| 3 | PYQ → book alignment | Hybrid retrieval (dense + BM25) + cross-encoder rerank + sentence selector (§7, §8, §9) |
| 4 | Diagram page numbers | Figure index (caption + bbox + page) linked to selected sentences (§5, §12) |
| 5 | Extract real images | PyMuPDF embedded-image extraction + vector-drawing rendering + layout-model cropping (§5, §13) |

---

## 1. High-Level Architecture

```
                        ┌───────────────────────────── OFFLINE (run once per book) ─────────────────────────────┐
 Book PDFs (3–4) ──►  [A] Inspect (digital/scanned) ──► [B] Text+layout extraction (OCR if needed)
                                                           │                      │
                                                           ▼                      ▼
                                              [C] Clean + sentence split     [E] Figure detection + crop
                                                           │                      │
                                                           ▼                      ▼
                                              [D] Passage chunking          Figure table + PNGs
                                                           │                      │
                                                           └────► [F] Indexing (dense + BM25 + SQLite) ◄──┘
                        └─────────────────────────────────────────────────────────────────────────────────────┘

                        ┌──────────────────────────────── ONLINE (per PYQ) ────────────────────────────────────┐
 PYQ (text/PDF/img) ─► [G] Question parsing ─► [H] Query build/expand ─► [I] Hybrid retrieve (book-filtered)
                                                                                │
                                                                                ▼
                                                                  [J] Cross-encoder rerank
                                                                                │
                                                                                ▼
                                                          [K] Sentence selector (IDs only) ─► abstain?
                                                                                │
                                                                                ▼
                                                   [L] Verbatim assembler + verifier (pure code)
                                                                                │
                                                     ┌──────────────────────────┴───────────────┐
                                                     ▼                                          ▼
                                          [M] Diagram page finder                      [N] Image fetcher
                                                     └──────────────────► Final JSON / Markdown / PDF
                        └─────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Tech Stack (what to use where)

| Stage | Primary choice | Alternatives / notes |
|---|---|---|
| Language | Python 3.11 | |
| PDF text + images + page labels | **PyMuPDF** (`pymupdf`) | `pdfplumber` for tables; `pypdf` is weaker for layout |
| OCR (scanned books) | **OCRmyPDF + Tesseract 5** (adds a text layer, keeps page numbers) | **PaddleOCR** / **Surya** for better accuracy on messy scans; `easyocr` |
| Layout / figure detection | **Docling** (IBM) or **DocLayout-YOLO** | `layoutparser` (PubLayNet / PrimaLayout), `unstructured`, `marker-pdf` |
| Image handling | `Pillow`, `opencv-python` | |
| Sentence segmentation | **pysbd** (rule-based, gives char offsets) | spaCy `sentencizer` |
| Text normalisation | `ftfy`, `regex`, `unicodedata` | |
| Dense embeddings | **BAAI/bge-large-en-v1.5** or **bge-m3** via `sentence-transformers` | `intfloat/e5-large-v2`, `nomic-embed-text` |
| Sparse / keyword | **bm25s** (fast) or `rank_bm25` | Elasticsearch/OpenSearch if corpus gets big |
| Vector DB | **Qdrant** (local mode, payload filtering) | FAISS + own metadata, Chroma, LanceDB |
| Reranker | **BAAI/bge-reranker-v2-m3** (cross-encoder) | `cross-encoder/ms-marco-MiniLM-L-12-v2` (lighter) |
| Metadata store | **SQLite** (`sqlite3` / `SQLModel`) | Postgres later |
| LLM (selector / query expansion only) | **Qwen2.5-7B/14B-Instruct** or **Llama-3.1-8B-Instruct** via **Ollama** or **vLLM** | Claude / GPT via API |
| Constrained output | **Ollama JSON schema `format`**, `outlines`, or `instructor` + Pydantic | Guarantees only IDs come out |
| Fuzzy verification | `rapidfuzz` | |
| API | **FastAPI** + `pydantic` | |
| UI | **Streamlit** (fast) or Gradio; React later | |
| PYQ paper parsing | PyMuPDF / OCR + regex; optional VLM for messy scans | |
| Evaluation | `pytest`, `pandas`, custom metrics (+ `ragas` optional for retrieval metrics only) | |
| Config / orchestration | `pydantic-settings`, `typer` (CLI), `loguru` | |

### `requirements.txt`

```txt
pymupdf>=1.24
ocrmypdf>=16
pytesseract
pillow
opencv-python
docling            # or: doclayout-yolo, layoutparser
pysbd
ftfy
regex
sentence-transformers>=3.0
torch
bm25s
qdrant-client
rapidfuzz
pydantic>=2
pydantic-settings
fastapi
uvicorn
streamlit
typer
loguru
pandas
pytest
ollama             # or openai / anthropic SDK if using an API LLM
instructor         # optional (schema-validated LLM output)
```

System packages: `tesseract-ocr`, `tesseract-ocr-eng` (+ your language packs, e.g. `hin`), `ghostscript`, `poppler-utils`, `unpaper` (optional, for OCRmyPDF).

---

## 3. Project Structure

```
pyq-rag/
├── data/
│   ├── books/                 # raw PDFs: book1.pdf … book4.pdf
│   ├── pyqs/                  # PYQ papers (pdf/png/txt)
│   ├── processed/
│   │   ├── pages/             # per-book rendered pages (optional, for OCR/debug)
│   │   ├── figures/           # extracted diagram PNGs: {book_id}_p{page}_f{n}.png
│   │   └── ocr/               # OCR'd PDFs
│   └── db/
│       ├── corpus.sqlite      # books, pages, sentences, chunks, figures
│       └── qdrant/            # local vector store
├── src/
│   ├── config.py              # paths, model names, thresholds, ALLOWED_BOOKS
│   ├── ingest/
│   │   ├── inspect_pdf.py     # digital vs scanned detection
│   │   ├── extract_text.py    # blocks → pages → clean text
│   │   ├── ocr.py
│   │   ├── sentences.py       # segmentation + IDs + offsets
│   │   ├── chunker.py
│   │   └── figures.py         # figure detection, captions, cropping
│   ├── index/
│   │   ├── embed.py
│   │   ├── build_index.py     # qdrant + bm25 + sqlite
│   ├── query/
│   │   ├── pyq_parser.py
│   │   ├── query_builder.py
│   │   ├── retrieve.py        # hybrid + RRF
│   │   ├── rerank.py
│   │   ├── select.py          # sentence selector (ID-only)
│   │   ├── assemble.py        # verbatim assembly
│   │   ├── verify.py          # substring/fuzzy verifier
│   │   └── diagrams.py        # diagram page finder + image fetch
│   ├── api.py                 # FastAPI
│   └── cli.py                 # typer CLI
├── app/streamlit_app.py
├── eval/
│   ├── gold_pyqs.jsonl        # hand-labelled gold set
│   └── run_eval.py
├── tests/
├── requirements.txt
└── implementation.md
```

---

## 4. Phase 1 — Book Ingestion (offline)

### Step 4.1 — Register books (Problem 1 starts here)

- Put exactly the 3–4 designated PDFs in `data/books/`.
- Assign a stable `book_id` (`B1`..`B4`), title, author, edition, and a **SHA-256** of the file (so the index is tied to a specific file version).
- Put the allow-list in `config.py`:

```python
ALLOWED_BOOKS = {"B1", "B2", "B3", "B4"}
```

- SQLite table:

```sql
CREATE TABLE books (
  book_id TEXT PRIMARY KEY, title TEXT, author TEXT, edition TEXT,
  sha256 TEXT, n_pages INTEGER, is_scanned INTEGER
);
```

### Step 4.2 — Detect digital vs scanned PDF

For each book, sample pages and count characters from the text layer.

```python
import pymupdf  # PyMuPDF

def is_scanned(pdf_path, sample=15, min_chars=200):
    doc = pymupdf.open(pdf_path)
    idx = range(0, len(doc), max(1, len(doc)//sample))
    low = sum(1 for i in idx if len(doc[i].get_text().strip()) < min_chars)
    return low / max(1, len(list(idx))) > 0.5
```

- **Digital** → go straight to 4.3.
- **Scanned** → run OCR first (4.2b).

### Step 4.2b — OCR for scanned books

```bash
ocrmypdf --deskew --rotate-pages --clean --optimize 1 --force-ocr \
         -l eng --output-type pdf book3.pdf data/processed/ocr/book3_ocr.pdf
```

- OCRmyPDF keeps page order/count identical, so **page numbers stay correct**.
- If accuracy is poor (math, tables, Indic scripts): run **PaddleOCR/Surya** page-by-page at 300 DPI and store results as `(page, block, bbox, text, confidence)`.
- Log OCR confidence; flag pages < 85% for manual review. **Verbatim guarantee is only as good as the OCR**, so this stage deserves a manual spot-check of ~20 pages per book.

### Step 4.3 — Extract text with layout (blocks, not raw strings)

Use `page.get_text("dict")` to get blocks with bounding boxes, so you can remove headers/footers, handle columns and keep reading order.

```python
def extract_page_blocks(page):
    d = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
    blocks = []
    for b in d["blocks"]:
        if b["type"] != 0:       # 0 = text, 1 = image
            continue
        text = "\n".join(
            "".join(span["text"] for span in line["spans"]) for line in b["lines"]
        )
        blocks.append({"bbox": b["bbox"], "text": text})
    # reading order: sort by column then y (detect columns by x-histogram if 2-column layout)
    return sorted(blocks, key=lambda b: (round(b["bbox"][0] / 300), b["bbox"][1]))
```

**Page numbering — keep two numbers for every page** (students cite the *printed* number, PDFs use the *physical* index):

```python
physical = page.number + 1           # 1-based index in PDF
printed  = page.get_label() or None  # PDF page label if the book defines them
```

If labels are missing, detect the printed number from header/footer blocks via regex (`^\d{1,4}$` in the top/bottom 8% of the page) and compute an offset (`printed = physical - front_matter_pages`). Store both.

### Step 4.4 — Clean text (without destroying verbatim-ness)

Golden rule: **store the raw text AND a normalised copy, with a character-offset map between them.** The user sees the raw (original-wording) text; only search/embedding uses the normalised text.

| Issue | Handling |
|---|---|
| Running headers/footers/page numbers | Drop blocks in the top/bottom margin that repeat across ≥30% of pages (compare normalised text) |
| Hyphenated line breaks (`informa-\ntion`) | Join in the display text (`information`) — it is the book's intended word. Keep a flag `dehyphenated=1` |
| Hard line wraps | Replace single `\n` with space; keep paragraph breaks |
| Ligatures (`ﬁ`, `ﬂ`) / odd Unicode | `ftfy.fix_text` + `unicodedata.normalize("NFKC")` for the *search* copy only; for display normalise only ligatures |
| Footnotes / marginal notes | Detect by font size (span `size` smaller than body median) and tag `block_type="footnote"`; exclude from answers by default |
| Tables | Extract with `page.find_tables()` and tag `block_type="table"`; treat rows as separate units (don't sentence-split them) |
| Equations | Keep as-is; do not try to "fix" them |
| Headings | Detect by larger/bold font size → build a **section path** (`Chapter 4 > 4.2 > Deadlock`) stored per sentence; improves retrieval and citation |

### Step 4.5 — Sentence segmentation with stable IDs

The atomic unit of the whole system is the **sentence**.

```python
import pysbd
seg = pysbd.Segmenter(language="en", clean=False, char_span=True)

def split_sentences(page_text):
    return [(s.sent.strip(), s.start, s.end) for s in seg.segment(page_text) if s.sent.strip()]
```

SQLite:

```sql
CREATE TABLE sentences (
  sid        TEXT PRIMARY KEY,         -- 'B2:p143:s07'
  book_id    TEXT, page_phys INTEGER, page_printed TEXT,
  sent_no    INTEGER,
  text_raw   TEXT NOT NULL,            -- what the user will see (verbatim)
  text_norm  TEXT NOT NULL,            -- for embedding/BM25
  section    TEXT,                     -- 'Ch 4 > 4.2 Deadlock'
  block_type TEXT,                     -- body|heading|list|table|footnote|caption
  char_start INTEGER, char_end INTEGER,
  prev_sid TEXT, next_sid TEXT         -- doubly linked for context expansion
);
CREATE INDEX idx_sent_book_page ON sentences(book_id, page_phys);
```

Edge cases:
- **Sentences crossing page breaks:** merge the last sentence of page *n* with the first of page *n+1* when page *n* doesn't end with `.?!:` and the next starts lowercase. Assign it to the page where it starts; store `spans_pages=1`.
- **Bullet lists and definitions:** treat each bullet as its own unit; also store the list's lead-in sentence id so it can be pulled together.
- Abbreviations (`e.g.`, `Fig.`, `Dr.`) are handled by pysbd; add custom exceptions if you see bad splits.

### Step 4.6 — Passage chunking (for retrieval only)

Retrieval works better on passages than on single sentences, but the answer is always built from sentences.

- Chunk = **3–6 consecutive sentences** (≈120–220 tokens), within the same section, sliding window stride 2 (overlap).
- Never cross a chapter/heading boundary.
- Each chunk stores `sentence_ids: [..]` — so a retrieved chunk maps back to sentence IDs exactly.

```sql
CREATE TABLE chunks (
  cid TEXT PRIMARY KEY, book_id TEXT, page_start INTEGER, page_end INTEGER,
  section TEXT, text_norm TEXT, sentence_ids TEXT   -- JSON list
);
```

Also index **sentences individually** in a second collection (used by the selector for fine-grained scoring). Two-level retrieval = *chunk to find the neighbourhood, sentence to pick the exact lines*.

---

## 5. Phase 1b — Diagram / Image Extraction (Problems 4 & 5)

**Answer to Problem 5 — "can a RAG pipeline extract actual images?"** Yes. RAG itself retrieves *text*, but the ingestion pipeline can extract images and store them in a **figure index** that retrieval then points to. How you extract depends on how the figure is stored in the PDF:

| Case | How the figure exists in the PDF | Extraction method |
|---|---|---|
| A. **Embedded raster** (PNG/JPEG) | Image XObject | `page.get_images()` → `doc.extract_image(xref)` (lossless original bytes) |
| B. **Vector graphics** (lines/curves/text drawn with paths — typical for LaTeX/Word diagrams) | No image object exists | Detect cluster with `page.get_drawings()` → render that rectangle: `page.get_pixmap(dpi=250, clip=rect)` |
| C. **Scanned book** | Whole page is one image | Layout model detects figure bbox on the page image → crop |
| D. **Composite figures** (a, b, c sub-panels, labels as text) | Mix of A/B + text | Crop the union box including caption; render clip, not raw image |

Because of cases B–D, the most robust universal approach is **"detect figure bbox → render page clip to PNG"**, using raw-image extraction (A) only as a bonus for original resolution.

### Step 5.1 — Detect figure regions

Order of strategies (use all, merge overlapping boxes):

1. **Embedded images:** `page.get_image_info(xrefs=True)` → bboxes. Ignore tiny ones (< 80×80 px or < 1% page area: logos, bullets, rules).
2. **Vector clusters:** `page.get_drawings()` → union nearby path rects (distance < 15pt) → keep clusters larger than e.g. 100×60pt with ≥ 8 paths (filters out table borders/underlines).
3. **Layout model (best for scans and composites):** Docling or DocLayout-YOLO → class `Figure/Picture` bboxes + `Caption` boxes.
4. **Caption anchoring:** regex on text blocks:

```python
FIG_CAP = re.compile(r'^\s*(Fig(?:ure)?\.?)\s*([0-9]+(?:[.\-][0-9]+)*[a-z]?)\s*[:.\-–—]?\s*(.*)', re.I)
```

   A figure = region **directly above (or below) a caption block**. If a caption exists with no detected region, take the empty area between the caption and the previous text block.

### Step 5.2 — Crop and save

```python
def save_figure(page, rect, out_path, dpi=250, pad=6):
    r = pymupdf.Rect(rect) + (-pad, -pad, pad, pad)
    r &= page.rect
    pix = page.get_pixmap(dpi=dpi, clip=r)
    pix.save(out_path)             # PNG
```

Raw embedded original (case A):

```python
for img in page.get_images(full=True):
    xref = img[0]
    data = doc.extract_image(xref)          # {'image': bytes, 'ext': 'png', ...}
```

### Step 5.3 — Figure table

```sql
CREATE TABLE figures (
  fid TEXT PRIMARY KEY,            -- 'B2:p143:f1'
  book_id TEXT, page_phys INTEGER, page_printed TEXT,
  bbox TEXT,                       -- [x0,y0,x1,y1] in PDF points
  fig_label TEXT,                  -- 'Fig 4.7'
  caption TEXT,                    -- verbatim caption (from book)
  image_path TEXT,                 -- data/processed/figures/B2_p143_f1.png
  section TEXT,
  kind TEXT,                       -- raster|vector|scanned
  vlm_desc TEXT                    -- OPTIONAL, search-only, never shown as answer
);
```

### Step 5.4 — Link text ↔ figures (this is what makes diagram pages accurate)

1. **Explicit references:** scan every sentence for `Fig(ure)? X.Y` (and "the diagram below", "as shown above") → create `sentence_figure_links(sid, fid, link_type='explicit')`.
2. **Same section proximity:** figure ↔ sentences within ±1 page and same section → `link_type='proximity'` (lower weight).
3. **Caption embedding:** embed `caption + section title` into a **figure collection** in Qdrant for direct question→figure retrieval.
4. **Optional VLM description** (Qwen2-VL / LLaVA / a hosted vision model) generating a short description used **only as extra search text** for the figure collection (helps with unlabeled diagrams). It is never displayed as an answer. Flag it `search_only`.

---

## 6. Phase 2 — Indexing

### Step 6.1 — Embeddings

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cuda")   # or cpu
# bge: add instruction prefix ONLY to queries
Q_PREFIX = "Represent this sentence for searching relevant passages: "
doc_vecs = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
```

### Step 6.2 — Qdrant collections (all with `book_id` payload)

```python
from qdrant_client import QdrantClient, models
qc = QdrantClient(path="data/db/qdrant")

for name in ["chunks", "sentences", "figures"]:
    qc.recreate_collection(name,
        vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE))

qc.create_payload_index("chunks", "book_id", models.PayloadSchemaType.KEYWORD)
```

Payload: `{cid/sid/fid, book_id, page_phys, page_printed, section}`.

### Step 6.3 — BM25 (keyword) index

Exact terms ("Banker's algorithm", "Kirchhoff", "Fick's law", section numbers) are often missed by dense search. Use `bm25s` over `text_norm` for chunks and sentences; persist to disk. Tokenise with lowercase + stopword removal + light stemming (but keep a no-stem variant for named terms).

### Step 6.4 — Domain glossary / synonym map (cheap, high value)

Build `glossary.json` from each book's index/glossary pages and bold terms: `{"RAM": "random access memory", ...}`. Used for query expansion (§8) — this is *retrieval-side* only.

### Step 6.5 — Sanity checks after indexing

- Count of sentences per book/page is plausible (no empty pages except blanks/plates).
- 20 random sentences: compare `text_raw` against a screenshot of the page.
- Query "table of contents" style strings return correct books/pages.
- Every `sid` in Qdrant exists in SQLite and vice-versa.

---

## 7. Phase 3 — PYQ Processing

### Step 7.1 — Input handling

| Input | Handling |
|---|---|
| Plain text question | Use directly |
| PYQ paper PDF (digital) | PyMuPDF text → split questions |
| PYQ paper scan/photo | OCR (Tesseract/PaddleOCR) or a VLM; show the parsed questions to the user for confirmation |

### Step 7.2 — Split into questions

Regex for common numbering: `^\s*(Q\.?\s*)?(\d+|[IVX]+)[.)]\s`, sub-parts `(a) (b) (i) (ii)`, and marks `\[(\d+)\s*marks?\]|\((\d+)\)`. Output:

```json
{"qid": "2023-Q3b", "text": "Explain deadlock with a neat diagram.", "marks": 5, "type": "explain+diagram"}
```

### Step 7.3 — Classify the question (rule-based first, small LLM optional)

| Type | Trigger words | Effect on answer |
|---|---|---|
| define | define, what is, state | 1–2 sentences |
| explain / describe | explain, discuss, describe | 5–10 sentences |
| differentiate | differentiate, compare, distinguish | Pull from both concepts' passages |
| derive / prove | derive, prove, show that | Keep contiguous block, preserve order |
| list / enumerate | list, enumerate, name the types | List items |
| diagram-needed | diagram, draw, sketch, illustrate, label, with a neat figure | **Force diagram lookup** (§12) |
| numerical | calculate, find, solve | Retrieve formula + worked example; flag if no matching solved example |
| MCQ | options (A)–(D) | Select the single supporting sentence + answer option match |

**Marks → line budget** (configurable): 1–2 marks → 1–3 sentences, 5 marks → 6–10, 10 marks → 12–20.

---

## 8. Phase 3b — Retrieval (Problem 3: PYQ ↔ Book alignment)

### Step 8.1 — Build queries (LLM allowed here, text is never shown to the user)

1. **Cleaned question** (drop "Explain", "Write short note on", marks).
2. **Key-term extraction** (noun phrases via spaCy or LLM) → `"deadlock"`, `"necessary conditions"`.
3. **Multi-query expansion** (LLM or glossary): 2–3 paraphrases and synonyms. Used only for retrieval.
4. Optional **HyDE**: LLM writes a hypothetical answer, embed it for search. Allowed **only as a search vector**; the text is discarded. Keep it off by default (can pull in off-book wording); enable if recall is low in eval.

### Step 8.2 — Hybrid retrieval, **always book-filtered**

```python
flt = models.Filter(must=[models.FieldCondition(
        key="book_id", match=models.MatchAny(any=list(ALLOWED_BOOKS)))])

dense_hits  = qc.search("chunks", query_vector=qv, query_filter=flt, limit=50)
sparse_hits = bm25_search(query_terms, top_k=50)       # bm25s
fused       = rrf([dense_hits, sparse_hits], k=60)     # Reciprocal Rank Fusion
```

RRF: `score(d) = Σ 1 / (k + rank_i(d))`. Do this for each query variant, then fuse again. Also guarantee **per-book coverage**: take top-N from each book separately, so one large book doesn't drown the others (the PYQ answer may legitimately appear in several books).

### Step 8.3 — Rerank with a cross-encoder

```python
from sentence_transformers import CrossEncoder
rr = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda")
scores = rr.predict([(question, c.text_norm) for c in fused[:50]])
top_chunks = sorted(zip(fused, scores), key=lambda x: -x[1])[:8]
```

### Step 8.4 — Expand to sentence candidates

For each top chunk, take its sentences ± 2 neighbours via `prev_sid/next_sid`. Score each candidate sentence with the cross-encoder `(question, sentence)`. This gives a ranked **candidate sentence pool** (~30–60 sentences).

### Step 8.5 — Abstention gate

If the best sentence score < `MIN_SCORE` (tune on gold set) **or** top-3 average is below `MIN_AVG`, return:

```json
{"status": "not_found", "message": "No sufficiently relevant lines found in the designated books."}
```

Silence is correct; guessing is a bug.

---

## 9. Phase 4 — Verbatim Answer Selection (Problem 2: the heart of the system)

Two selectors. Ship Mode A first (zero generation risk), add Mode B for quality.

### Mode A — Pure extractive (no LLM at all)

1. Take the candidate sentence pool with cross-encoder scores.
2. Keep sentences with `score ≥ SENT_THRESHOLD`.
3. Apply **MMR** (Maximal Marginal Relevance) to remove redundancy: pick sentences maximising `λ·rel − (1−λ)·max_sim_to_selected`.
4. Cap at the line budget from the marks table (§7.3).
5. **Contiguity repair:** if two selected sentences are separated by exactly one unselected sentence that starts with "This/It/These/However/Thus…" (a dependent reference), pull it in so the text reads correctly. Also, if a selected sentence begins a list ("The following are…:"), pull in its list items.
6. **Order** by `(book priority, page, sent_no)` — original reading order, not score order.

### Mode B — LLM as *selector only* (better judgement on "does this line really answer the question?")

Feed the LLM the question and a **numbered list of candidate sentences**. It returns **only IDs** via a constrained JSON schema. It is physically unable to emit new text.

```python
from pydantic import BaseModel, Field
from typing import List

class Selection(BaseModel):
    selected_ids: List[str] = Field(description="IDs of sentences that directly answer the question, in reading order")
    insufficient: bool = Field(description="true if the provided sentences do not answer the question")

SYSTEM = """You are a line selector. You receive a question and numbered sentences copied from textbooks.
Choose ONLY the sentences that directly answer the question.
Rules: output sentence IDs only. Never write, rewrite, summarise or add any text.
If none answer the question, set insufficient=true. Do not use outside knowledge."""

user = f"Question: {q}\nMarks: {marks}\nSentences:\n" + "\n".join(f"[{c.sid}] {c.text_raw}" for c in cands)

resp = ollama.chat(model="qwen2.5:14b-instruct",
                   messages=[{"role":"system","content":SYSTEM},{"role":"user","content":user}],
                   format=Selection.model_json_schema(), options={"temperature": 0})
sel = Selection.model_validate_json(resp.message.content)
```

Hard guards after the LLM:
- Drop any `sid` not in the candidate pool (LLM invented an ID).
- If `insufficient` → abstain.
- Cross-check: every selected sentence must also be above a *lower* cross-encoder threshold (prevents LLM picking irrelevant lines).
- Temperature 0, fixed seed.

### What the LLM must never do (enforce in code, not just prompts)

- Never produce the user-visible answer string.
- Never get a "write the answer" instruction anywhere in the codebase.
- Never receive knowledge outside the candidate sentences in the selector call.

---

## 10. Phase 5 — Assembly and the Verbatim Guarantee

### Step 10.1 — Assemble by code

```python
def assemble(selected_sids, db):
    rows = db.fetch_sentences(selected_sids)          # ordered
    lines = []
    for r in rows:
        lines.append({
            "text": r.text_raw,                        # EXACT stored text
            "book": r.book_title, "book_id": r.book_id,
            "page_physical": r.page_phys, "page_printed": r.page_printed,
            "section": r.section, "sid": r.sid,
        })
    return lines
```

Rendering template (written by code, not the LLM):

```
Q. <question text>

Answer (verbatim from the designated books):
 “<line 1>”   — [Book 2, p. 143]
 “<line 2>”   — [Book 2, p. 143]
 “<line 3>”   — [Book 1, p. 88]

Diagram(s): Book 2, p. 144 (Fig. 4.7) → <image>
```

No connective words, no intro sentences, no summary line (that would be "unrequested generated lines"). Optional header text above like "Answer (verbatim…)" is a UI label, not part of the answer.

### Step 10.2 — Automatic verifier (build it, then trust it)

```python
from rapidfuzz import fuzz
import re

def squash(s): return re.sub(r"\s+", " ", s).strip()

def verify_line(line_text, page_raw_text):
    if squash(line_text) in squash(page_raw_text):
        return True                                    # exact substring
    # fallback for cross-page sentences: check against page n + n+1
    return False

def verify_all(lines, db):
    ok = []
    for ln in lines:
        page = db.get_page_text(ln["book_id"], ln["page_physical"])
        nxt  = db.get_page_text(ln["book_id"], ln["page_physical"] + 1)
        if verify_line(ln["text"], page) or verify_line(ln["text"], page + " " + nxt):
            ok.append(ln)
        else:
            log.error("VERBATIM FAIL %s", ln["sid"])
    return ok
```

Because text is copied from storage, this should pass 100% — the verifier exists to catch **pipeline bugs** (bad offsets, stray normalisation) and to make the guarantee testable. A CI test asserts `verbatim_rate == 1.0` on the gold set.

### Step 10.3 — Provenance in the output

Every line carries `book`, `page`, `sid`, so a student can open the book and confirm. Optionally generate a highlighted page image: render the page and draw a rectangle over the sentence's bbox (store span bboxes via `page.search_for(text)`).

---

## 11. Phase 6 — Diagram Page Finder (Problem 4)

A diagram is "relevant" if any of the following hold (score them, then threshold):

| Signal | Weight | How |
|---|---|---|
| Selected sentence explicitly cites a figure (`Fig 4.7`) | **1.0** | `sentence_figure_links` explicit |
| Figure caption/section semantically matches the question | 0.7 | Query the `figures` Qdrant collection (+ BM25 on captions) |
| Figure sits on the same page as ≥1 selected sentence | 0.5 | page match |
| Figure is within ±1 page, same section | 0.3 | proximity link |
| Question contains "diagram/draw/sketch/label/figure/neat" | boost ×1.3 | question type |

```python
def find_diagrams(question, selected_sentences, db, qc):
    cand = {}
    for s in selected_sentences:
        for link in db.fig_links(s.sid):
            cand[link.fid] = max(cand.get(link.fid, 0), 1.0 if link.type == "explicit" else 0.3)
        for f in db.figures_on_page(s.book_id, s.page_phys):
            cand[f.fid] = max(cand.get(f.fid, 0), 0.5)
    for hit in qc.search("figures", query_vector=embed_query(question), limit=5):
        cand[hit.payload["fid"]] = max(cand.get(hit.payload["fid"], 0), 0.7 * hit.score)
    if is_diagram_question(question):
        cand = {k: v * 1.3 for k, v in cand.items()}
    return [db.figure(fid) for fid, sc in sorted(cand.items(), key=lambda x: -x[1]) if sc >= DIAG_MIN][:3]
```

Output:

```json
"diagrams": [
  {"book": "Book 2", "page_physical": 144, "page_printed": "132", "fig_label": "Fig 4.7",
   "caption": "Resource allocation graph with deadlock", "confidence": 0.93,
   "image_path": "data/processed/figures/B2_p144_f1.png"}
]
```

If none passes the threshold: `"diagrams": []` with note `"No diagram found in the designated books for this question."` — consistent with the "where possible" wording in the problem.

---

## 12. Phase 7 — Image Fetcher (Problem 5)

- Image is served **from the pre-extracted PNG** (`image_path`), generated at ingest time — nothing is generated or redrawn at query time (no AI-generated diagrams; they would be fabrication).
- API returns file URL or base64; UI shows it next to the answer.
- Provide fallback **"page render"**: if figure detection failed or the crop looks wrong, return the full page image (`page.get_pixmap(dpi=150)`) of the diagram page.
- Provide a **manual-correction tool**: Streamlit page showing detected boxes on each page; the user can drag/adjust and re-crop. Detection is never perfect, especially on scanned books — a 10-minute review pass per book is worth it.

### Honest feasibility notes (include in your report/answer to Problem 5)

| Question | Answer |
|---|---|
| Can the pipeline extract real images from the books? | **Yes**, for digital and scanned PDFs, via embedded-image extraction, vector clipping or layout-model cropping |
| Does the RAG *retrieve* images semantically? | Only through their **captions, nearby text, and optional VLM descriptions** — the image itself is not "searched" unless you add CLIP/ColPali-style visual embeddings |
| Limits | Unlabelled figures, multi-panel figures cut wrongly, diagrams split across pages, low-res scans, text inside images not searchable without OCR |
| Optional upgrade | **ColPali / ColQwen2** (late-interaction page-image embeddings) or **CLIP/SigLIP** over figure crops for visual retrieval of diagram pages |
| Legal | Textbooks are copyrighted: keep the corpus private/personal-use; don't redistribute extracted pages or images |

---

## 13. API and UI

### FastAPI

```
POST /ingest/book           {file, book_id, title}            (admin/offline CLI preferred)
POST /answer                {question, marks?}                -> AnswerResponse
POST /answer/paper          {pdf}                             -> [AnswerResponse per question]
GET  /figure/{fid}                                           -> PNG
GET  /page/{book_id}/{n}?highlight={sid}                      -> rendered page PNG
```

```python
class AnswerLine(BaseModel):
    text: str; book: str; page_physical: int; page_printed: str | None; section: str | None; sid: str

class Diagram(BaseModel):
    book: str; page_physical: int; page_printed: str | None
    fig_label: str | None; caption: str | None; confidence: float; image_url: str

class AnswerResponse(BaseModel):
    qid: str; question: str
    status: Literal["ok", "not_found"]
    lines: list[AnswerLine]
    diagrams: list[Diagram]
    verbatim_verified: bool
```

### UI (Streamlit)

- Left: paste question or upload PYQ paper. Middle: verbatim lines with `[Book, p.]` badges and **"view page"** buttons (opens highlighted page). Right: diagram gallery.
- Download button: export the whole paper's answers as **PDF/DOCX** (assembled from stored text and images).

---

## 14. Evaluation (how you prove each success criterion)

### 14.1 Build a gold set (the most important thing you'll do)

Take 50–100 PYQs. For each, a human marks: (a) the correct sentence IDs / page ranges in the books, (b) the diagram pages (if any), (c) which questions are *not answerable* from the books. Store in `eval/gold_pyqs.jsonl`.

### 14.2 Metrics

| Criterion | Metric | Target |
|---|---|---|
| Closed corpus (P1) | % of returned lines whose `book_id ∈ ALLOWED_BOOKS` | **100%** (unit test) |
| Verbatim (P2) | `verbatim_rate` = lines that are exact substrings of book text | **100%** |
| Hallucination (P2) | Lines not traceable to a `sid` | **0** |
| Extra lines (P2) | Precision at sentence level (`selected ∩ gold / selected`) | ≥ 0.75 |
| Alignment (P3) | Recall@k of gold sentences/pages in retrieval; MRR; sentence-level recall/F1 | Recall@20 ≥ 0.9; F1 ≥ 0.7 |
| Abstention | Accuracy on not-answerable PYQs | ≥ 0.85 |
| Diagram pages (P4) | Page-level precision/recall of reported diagram pages | P ≥ 0.8, R ≥ 0.7 |
| Image extraction (P5) | % of gold figures whose crop IoU with human bbox ≥ 0.7; manual visual check | ≥ 85% |
| Latency | seconds per question | < 5 s (GPU) / < 20 s (CPU) |

### 14.3 Tests (pytest)

- `test_verbatim_invariant`: for 100 random queries, every returned line ∈ DB and passes `verify_line`.
- `test_no_llm_text_leak`: patch the LLM to return garbage text/IDs → system outputs nothing invented.
- `test_closed_corpus`: seed a poisoned sentence in a non-designated "book" → never appears.
- `test_abstain`: queries about unrelated topics (e.g., "capital of Peru") → `not_found`.
- `test_page_labels`: printed vs physical page mapping on 20 known pages.

### 14.4 Error analysis loop

Log per-question: candidates, scores, selected IDs, diagrams. Review failures by category (OCR error, bad segmentation, retrieval miss, selector over/under-selection, figure missed), fix the *stage*, re-run the gold set.

---

## 15. Tuning Knobs (put in `config.py`)

```python
EMBED_MODEL      = "BAAI/bge-large-en-v1.5"
RERANK_MODEL     = "BAAI/bge-reranker-v2-m3"
TOPK_DENSE       = 50
TOPK_BM25        = 50
TOPK_AFTER_RRF   = 50
TOPK_RERANK_KEEP = 8      # chunks
NEIGHBOUR_WINDOW = 2      # sentences each side
MIN_SCORE        = 0.35   # abstention (tune!)
SENT_THRESHOLD   = 0.30
MMR_LAMBDA       = 0.7
LINE_BUDGET      = {1: 2, 2: 3, 3: 5, 5: 8, 8: 12, 10: 16, 15: 22}
DIAG_MIN         = 0.45
SELECTOR_MODE    = "llm"  # "extractive" | "llm"
LLM_TEMPERATURE  = 0
```

Thresholds depend on the reranker's score scale; calibrate on the gold set (plot score distributions of relevant vs irrelevant sentences, pick the threshold maximising F1).

---

## 16. Hardware / Cost Notes

| Setup | Works for |
|---|---|
| CPU-only laptop (16 GB RAM) | Everything except large LLMs. Use `bge-base`, MiniLM reranker, Mode A selector. Indexing 4 books (~1,500 pages) takes tens of minutes |
| Single GPU (8–12 GB) | bge-large + bge-reranker + Qwen2.5-7B (4-bit) via Ollama comfortably |
| Hosted LLM API | Only for selector/query-expansion; each question needs ~1–2 calls of ~2–4k tokens |

Index build is one-time; queries are cheap. Cache embeddings on disk keyed by `sha256(text)`.

---

## 17. Implementation Roadmap (step-by-step checklist)

**Milestone 1 — Corpus foundation (Problem 1)**
- [ ] Set up repo, venv, `requirements.txt`, config
- [ ] Register 3–4 books, compute hashes, `is_scanned` check
- [ ] OCR scanned books and spot-check
- [ ] Extract blocks, clean, drop headers/footers, capture printed page numbers
- [ ] Sentence segmentation + IDs → SQLite
- [ ] Visual spot-check 20 pages/book

**Milestone 2 — Retrieval (Problem 3)**
- [ ] Chunking, embeddings, Qdrant collections, BM25
- [ ] Hybrid retrieval with RRF + per-book coverage
- [ ] Cross-encoder rerank + sentence scoring
- [ ] Build the gold set (start with 30 PYQs); measure Recall@k

**Milestone 3 — Verbatim answering (Problem 2)**
- [ ] Mode A extractive selector + MMR + line budget
- [ ] Assembler + verifier + abstention gate
- [ ] Mode B LLM ID-only selector with JSON-schema constraint
- [ ] CI tests for verbatim invariant and closed corpus

**Milestone 4 — Diagrams (Problems 4 & 5)**
- [ ] Figure detection (embedded + vector + layout model) and cropping
- [ ] Caption extraction + figure table + explicit-reference links
- [ ] Figure embedding collection, diagram finder, scoring
- [ ] Manual box-correction tool; page-render fallback

**Milestone 5 — Product**
- [ ] PYQ paper parser (PDF/scan → questions, marks, type)
- [ ] FastAPI + Streamlit UI, highlighted-page viewer
- [ ] Export answers to PDF/DOCX
- [ ] Full evaluation report on the gold set; tune thresholds

**Milestone 6 — Hardening (optional)**
- [ ] ColPali/CLIP visual retrieval for unlabeled diagrams
- [ ] Hindi/other-language support (multilingual embeddings `bge-m3`, Tesseract `hin`)
- [ ] Multi-hop questions (answers spanning several sections/books)
- [ ] Caching, logging, monitoring

---

## 18. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| OCR errors in scanned books | "Verbatim" text isn't truly verbatim | Better OCR (Paddle/Surya), 300 DPI, manual spot-checks, show the page image next to the line |
| Bad sentence splitting (abbreviations, equations) | Cut-off lines | Custom pysbd rules; show neighbours on demand; unit tests on tricky pages |
| Multi-column / two-page spread layout | Scrambled reading order | Column detection by x-histogram; use Docling layout reading order |
| Relevant answer spans many pages | Incomplete answer | Neighbour expansion, contiguity repair, multi-chunk selection |
| Synonyms / different terminology in PYQ vs book | Retrieval miss | Glossary expansion, multi-query, hybrid search, HyDE (search-only) |
| Question not covered by the books | Temptation to hallucinate | Abstention gate + `insufficient` flag; tested |
| LLM picks wrong lines | Over/under-selection | Cross-encoder lower-bound check; eval vs Mode A; temperature 0 |
| Missed/mis-cropped figures | Wrong or missing diagrams | Multi-strategy detection, caption anchoring, review tool, full-page fallback |
| Numerical/derivation PYQs need computation | Book alone may not contain the worked solution | Return formula + nearest solved example; mark `partial`; never compute outside the books |
| Copyright | Legal exposure if shared | Private use only; do not distribute books, pages or crops |

---

## 19. Summary — Why This Meets Every Success Criterion

1. **RAG over 3–4 designated books:** closed corpus, `book_id` allow-list on every query, indexed only from those PDFs.
2. **Only verbatim lines, no hallucination, no unrequested lines:** the LLM only emits sentence IDs; text is copied from storage by code; a substring verifier and tests enforce it; abstains when unsure; no intro/summary text generated.
3. **PYQ ↔ book alignment:** question parsing → hybrid retrieval → cross-encoder rerank → sentence-level selection with marks-aware budget.
4. **Diagram page numbers:** figure index (caption, page, bbox) linked to sentences via explicit "Fig X.Y" references, proximity and caption-semantic search, reported as physical + printed page numbers.
5. **Real image extraction:** yes — at ingest time via embedded-image extraction, vector-region rendering, or layout-model cropping; images are served from the pre-extracted files, never generated.