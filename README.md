# Agentic AI News Aggregator & Research Assistant

Collect public news by topic, generate article summaries and multi-article digests, and ask research questions with numbered source citations. The Streamlit dashboard talks to FastAPI over REST. The index and embeddings run locally, and Groq generates summaries, tool calls, and answers.

## Setup

Use Python 3.11 or newer. Native arm64 Python 3.12 was used for verification on macOS. MiniLM runs on the CPU and downloads its weights from Hugging Face on first use.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Replace `python3.12` with your installed Python 3.11+ executable as needed. Create a file named `.env` in the repository root and add your [Groq API key](https://console.groq.com/keys) for research and summarization.

```dotenv
GROQ_API_KEY=your_groq_api_key_here
```

The default model, `qwen/qwen3.8-27b`, is listed in the [Groq Free Plan limits](https://console.groq.com/docs/rate-limits). Set `GROQ_MODEL` to a tool-capable Groq model available to your account if needed. News collection, local indexing, and analytics can run without a Groq key.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | Empty | Groq credentials for AI endpoints |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Tool-capable model used by LangChain |
| `CHROMA_PATH` | `.chroma` | Directory for the local persistent index |
| `NEWS_API_URL` | `http://127.0.0.1:8000` | Backend base URL used by Streamlit |

Run both commands from the repository root in separate terminals with the virtual environment active.

```bash
python -m uvicorn news_assistant.api:app --host 127.0.0.1 --port 8000
```

```bash
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Open [Streamlit](http://127.0.0.1:8501) or [Swagger UI](http://127.0.0.1:8000/docs). Keep the backend on a single worker with one local Chroma data directory.

## Using the application

1. In **News dashboard**, fetch a topic such as **semiconductor manufacturing**. Expand your reading by following the publisher links.
2. Select one article for a summary or several articles for a digest. The result includes key points and links for the cited sources.
3. In **Research assistant**, ask a question such as “What are the latest developments in semiconductor manufacturing?” Use **Fetch fresh news** to force a refresh. The topic and publisher filters restrict retrieval.
4. Open **Analytics** to see publication activity and publisher counts for up to 100 indexed articles.

The collector queries Google News and scans BBC Technology, TechCrunch, The Verge, and Hacker News RSS. Publisher access varies. When extraction fails or a Google News link stays an opaque Google News redirect, the title and available RSS description are used. The interface labels the evidence type. Research excerpts and summary inputs are sent to Groq. Source numbers resolve to stored links, and readers can follow those links to verify individual claims.

## REST API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Check API availability |
| POST | `/news/fetch` | Fetch and index news using `topic` and optional `limit` |
| GET | `/news` | Browse indexed articles with optional `topic`, `source`, `since`, and `limit` |
| GET | `/news/trending` | Rank indexed articles by `topic` and `limit` |
| POST | `/news/summarize` | Summarize one to eight `article_ids` with optional topic focus |
| POST | `/chat` | Research a `question` with optional `topic`, `source`, `since`, and `fresh` |

The `since` filter accepts a timezone-aware ISO 8601 timestamp. Topic filters match the topic under which an article was indexed, case-insensitively. Publisher filters match the stored publisher name, also case-insensitively.

```bash
curl -fsS http://127.0.0.1:8000/news/fetch \
  -H 'Content-Type: application/json' \
  -d '{"topic":"semiconductor manufacturing","limit":5}'

curl -fsS http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"question":"What are the latest developments in semiconductor manufacturing?"}'
```

## Tests and verification

```bash
python -m pytest -q
```

The suite exercises RSS parsing, article extraction and fallback, ranking, persistent Chroma indexing, metadata filters, REST validation, graph routing, citation checks, and the Streamlit pages. Tests supply fixture RSS and model responses, so they run without API credentials or model downloads.

Live verification on Apple Silicon used semiconductor manufacturing and SpaceX launch queries. It checked RSS ranking and repeat fetches, Groq summaries and tool calls, cited answers on both research routes, and Chroma retrieval after a backend restart. A separate check exercised Groq summarization on extracted BBC full text. Streamlit's testing interface drove the dashboard and research forms over HTTP against the live FastAPI server and checked both rendered analytics charts.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the ranking formula, research workflow, and module responsibilities.
