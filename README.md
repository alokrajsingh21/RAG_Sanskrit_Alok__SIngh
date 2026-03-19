# Sanskrit RAG System

A fully CPU-based Retrieval-Augmented Generation (RAG) system for querying Sanskrit documents.

---

## How It Works — Step by Step

### Step 1: Document Loading

We load Sanskrit text from `data/sanskrit_corpus.txt`. Plain `.txt` format was chosen for simplicity and universal compatibility across systems.

### Step 2: Chunking

The loaded text is split into **300-word overlapping chunks** with a **50-word overlap**.

- Why 300 words? Large enough to preserve sentence context, small enough for accurate retrieval.
- Why overlap? Prevents losing meaning at chunk boundaries.

### Step 3: Embedding

Each chunk is converted into a vector using:

> **`paraphrase-multilingual-MiniLM-L12-v2`**

- Supports **Devanagari script** natively — critical for Sanskrit text.
- Multilingual — handles transliterated queries too (e.g. `kAlIdAsa bhoja raja`).
- Lightweight enough to run fully on CPU with no GPU required.

### Step 4: Indexing (FAISS)

All chunk embeddings are stored in a **FAISS `IndexFlatIP`** vector index saved at `code/index_store/`.

- Why FAISS? Sub-millisecond retrieval even on CPU.
- `IndexFlatIP` uses **cosine similarity** (inner product on normalized vectors).
- Index is saved to disk after first run — no re-embedding needed on restart.

### Step 5: Retrieval

On receiving a query, it is embedded using the same MiniLM model. The **top-k=4** most similar chunks are retrieved from the FAISS index.

- Why top-4? Slightly more context than before — improves answer completeness for longer Sanskrit passages.

### Step 6: Generation (LLM)

Retrieved chunks are passed as context to:

> **`TinyLlama-1.1B-Chat-v1.0` (GGUF, Q4_K_M quantized)**

- Why TinyLlama? Only **1.1B parameters** — runs comfortably on CPU with low RAM usage.
- **GGUF format + Q4_K_M quantization** — 4-bit quantized, drastically reduces model size while preserving quality.
- `temperature=0.2` — keeps answers factual and grounded, reduces hallucination.
- `context_length=2048` — enough to fit retrieved chunks + question comfortably.
- Auto-downloaded from HuggingFace on first run if not found locally.
- No GPU, no API key, fully offline after download.

---

## Models Used

| Component    | Model                                   | Why                                                         |
| ------------ | --------------------------------------- | ----------------------------------------------------------- |
| Embedding    | `paraphrase-multilingual-MiniLM-L12-v2` | Devanagari support, lightweight, multilingual, CPU-friendly |
| Generator    | `TinyLlama-1.1B-Chat-v1.0.Q4_K_M.gguf`  | 1.1B params, 4-bit quantized, fast CPU inference, low RAM   |
| Vector Index | FAISS `IndexFlatIP`                     | Sub-ms retrieval, exact cosine similarity, disk-cached      |

---

## Project Structure

```
RAG_Sanskrit/
├── code/
│   ├── config.py           # Central config (paths, models, params)
│   ├── rag_pipeline.py     # Core RAG pipeline
│   ├── evaluate.py         # Evaluation script
│   ├── app.py              # Streamlit web UI
│   ├── index_store/        # Auto-generated FAISS index + chunks.json
│   └── models/             # TinyLlama GGUF downloaded here
├── data/
│   └── sanskrit_corpus.txt
└── README.md
```

---

## Setup & Usage

```bash
# 1. Create virtual environment
python3 -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run interactive mode (downloads TinyLlama on first run)
cd code
python rag_pipeline.py --interactive

# 4. Single query
python rag_pipeline.py --query "Who is Shankhanaad?"

# 5. Force re-ingest documents
python rag_pipeline.py --ingest --interactive

# 6. Web UI
streamlit run code/app.py
```

> **Note:** On first run, TinyLlama GGUF (~670MB) will be auto-downloaded from HuggingFace.

---

## Configuration (`config.py`)

| Parameter            | Value                 | Description                    |
| -------------------- | --------------------- | ------------------------------ |
| `CHUNK_SIZE`         | `300`                 | Words per chunk                |
| `CHUNK_OVERLAP`      | `50`                  | Overlap between chunks         |
| `TOP_K`              | `4`                   | Retrieved chunks per query     |
| `LLM_MODEL_NAME`     | `TinyLlama-1.1B-Chat` | Generator LLM                  |
| `LLM_MAX_NEW_TOKENS` | `300`                 | Max tokens in generated answer |
| `LLM_TEMPERATURE`    | `0.2`                 | Lower = more factual           |
| `LLM_CONTEXT_LENGTH` | `2048`                | Max context window             |

---

## CPU Optimization Notes

- All models run entirely on CPU — no CUDA or GPU required
- TinyLlama Q4_K_M quantization reduces model to ~670MB with minimal quality loss
- `temperature=0.2` reduces sampling randomness, making inference faster and answers more stable
- Embeddings and FAISS index cached to disk — fast startup after first run
- FAISS provides near-instant retrieval regardless of corpus size
