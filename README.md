# Motorcycle Specs RAG Chatbot

A fully local retrieval-augmented generation (RAG) chatbot that answers questions about
motorcycles. It scrapes Wikipedia articles for 15 sport, naked, and cruiser bikes, indexes the
text with FAISS, and answers questions with a local LLM served by [Ollama](https://ollama.com) —
no API keys and no data leaves the machine.

Everything lives in a single notebook, [proj.ipynb](proj.ipynb), organised into phases you run
top to bottom.

## Pipeline

| Phase | Step | Output |
| --- | --- | --- |
| 1 | Scrape Wikipedia articles into paragraph-level rows | `all_sites_tables.csv`, `urls.txt`, `phase1/phase1_report.txt` |
| 2 | Group rows into one document per source URL | `phase2/documents.jsonl` |
| 2.5 | Split documents into overlapping character chunks | `phase2/chunks.jsonl` |
| 3 | Embed chunks and build a FAISS index | `phase3/index.faiss`, `phase3/metadata.jsonl` |
| 4 | Retrieve context, prompt the LLM, log the exchange | `long_term_memory.txt` |
| 5 | Serve a Gradio chat UI | http://localhost:7860 |

Each phase writes a plain-text report alongside its output so a run can be audited or reproduced.

## How it works

**Scraping.** Only `<h2>` headings and `<p>` paragraphs inside Wikipedia's `mw-content-text`
container are kept, giving clean prose with no navigation boxes or tables. Reference markers such
as `[1]` are stripped, and every paragraph is tagged with the bike name and the section it came
from.

**Chunking.** Each document is split into 1000-character windows with a 150-character overlap,
so a fact that straddles a boundary still appears intact in at least one chunk.

**Retrieval.** Chunks are embedded with `sentence-transformers/all-MiniLM-L6-v2` (384-dim,
L2-normalised) and stored in a `faiss.IndexFlatIP` index. Because the vectors are normalised,
inner-product search is exactly cosine similarity — exhaustive and exact at this corpus size.

**Generation.** The top-k chunks are formatted into a numbered context block with their source
URLs, and the model is instructed to answer only from that context and cite `[1]`, `[2]`, etc.

**Long-term memory.** Every question and answer is appended to `long_term_memory.txt`. The most
recent ~3000 characters are injected into later prompts as *unverified notes* — the prompt
explicitly tells the model to prefer retrieved context whenever the two disagree.

## Setup

```bash
pip install -r requirements.txt

# Install Ollama, then pull the generation model
ollama pull qwen2.5:3b
```

Requires Python 3.10+ (the code uses `list[dict]` annotations) and a running Ollama daemon.

## Usage

Open the notebook and run the cells in order:

```bash
jupyter notebook proj.ipynb
```

Phases 1–3 build the corpus and index; they only need to be re-run when the source pages or
chunking parameters change. Phase 4 reloads the saved index from disk, so on later sessions you
can skip straight from the imports to Phase 4.

The final cell launches the Gradio UI on http://localhost:7860.

You can also query the pipeline directly:

```python
answer_with_rag("How much power does the BMW S1000RR make?")
search("Yamaha MT-07 engine", top_k=5)
```

### Chat commands

| Command | Effect |
| --- | --- |
| `/memory` | Print the tail of the long-term memory log |
| `/exit` | Reminds you to interrupt the kernel to stop the server |

## Configuration

| Setting | Location | Default |
| --- | --- | --- |
| `WIKI_PAGES` | Phase 1 | 15 Wikipedia articles |
| `CHUNK_SIZE` / `OVERLAP` | Phase 2.5 | `1000` / `150` characters |
| `EMBED_MODEL_NAME` | Phase 3 | `sentence-transformers/all-MiniLM-L6-v2` |
| `LLM_MODEL` | Phase 4 | `qwen2.5:3b` |
| `top_k` | `answer_with_rag` | `2` |
| `num_predict` | `answer_with_rag` | `140` tokens |

To cover more bikes, add entries to `WIKI_PAGES` and re-run phases 1–3.

## Project layout

```
.
├── proj.ipynb              # The full pipeline
├── requirements.txt
├── all_sites_tables.csv    # Phase 1: scraped paragraphs
├── urls.txt                # Phase 1: attempted URLs
├── long_term_memory.txt    # Phase 4: conversation log
├── phase1/                 # Scraping report
├── phase2/                 # documents.jsonl, chunks.jsonl, reports
└── phase3/                 # index.faiss, metadata.jsonl, report
```

Generated artefacts are created on the first run; only the notebook and `requirements.txt` are
needed to reproduce them.

## Notes and limitations

- Answers are only as good as the scraped Wikipedia prose. Specs absent from article text will
  not be found, since infobox tables are deliberately excluded.
- The default `top_k=2` with a 350-character cap keeps prompts small for a 3B model. Raise both
  if you switch to a larger model.
- Long-term memory is a flat append-only log with no summarisation, so it grows without bound.
- Scraping runs sequentially with no rate limiting; be considerate if you expand the page list.
