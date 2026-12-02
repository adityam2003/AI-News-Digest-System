# Architecture

```mermaid
flowchart LR
    UI[Streamlit] -->|REST| API[FastAPI]
    API --> Collect[RSS collector]
    API --> Research[LangGraph research]
    API --> Summary[Groq summarization]
    Collect --> Index[Chunking and MiniLM]
    Index --> DB[(Persistent Chroma)]
    Research --> DB
    Research --> Collect
    Research --> Summary
    Research --> Groq[Groq answer generation]
```

## Ingestion and ranking

A fetch queries Google News for the requested topic and scans four general technology feeds. Feedparser normalizes RSS and Atom entries. The collector strips HTML from feed text, normalizes URLs and publication timestamps, and drops known tracking parameters. Network requests use public IPs, validate each redirect, preserve hostname verification for HTTPS, and cap response size. Trafilatura extracts the main text from selected pages. When the page is unavailable or thin, the record carries the cleaned headline and RSS description.

Pandas organizes candidates, parses UTC dates, sorts ranked results, and removes duplicate URLs and normalized titles. It screens general-feed results for topic word overlap. NumPy combines two signals.

- **Relevance** is the fraction of unique topic words found in the title and description, weighted 80% toward title matches.
- **Recency** is `exp(-age_hours / 72)`. Missing dates contribute zero and future timestamps are clamped to age zero.

With a topic, the score is 70% relevance and 30% recency. A topicless browse uses recency alone. URLs break score ties consistently. After enrichment, the index checks the canonical URL hash and normalized title across prior fetches and attaches additional topic labels to known records. Fetch responses rank the saved articles again so that previously indexed articles receive current scores.

## Local RAG index

Chroma persists the article catalog and the semantic chunk collection to the same directory. The catalog holds article bodies, publisher metadata, topic labels, and chunk IDs. A fixed vector is used to store each catalog record, which is accessed by ID or metadata. Each chunk in the semantic collection has a MiniLM vector. Embeddings use CPU batches of 16 and normalized output. The LangChain recursive splitter produces up to 800 characters per chunk with up to 140 characters of overlap.

The retriever embeds the question, asks Chroma for cosine nearest neighbors, and applies optional topic, publisher, and timestamp filters. It rejects cosine distances greater than 0.72, keeps at most two chunks per article and eight chunks overall, and verifies that each hit has a committed catalog entry. The date and distance thresholds are heuristics for the MVP.

## Research graph and tools

```mermaid
flowchart TD
    Start([Start]) --> Retrieve[Retrieve existing evidence]
    Retrieve -->|Enough evidence| Answer[Generate cited answer]
    Retrieve -->|Freshness requested or evidence sparse| Refresh[Fetch, index and search using Groq tools]
    Refresh --> Answer
    Answer --> End([End])
```

The first graph node performs semantic retrieval. A conditional edge checks explicit freshness, freshness language in the question, and whether the index has sufficient qualifying evidence. Comparison requests require at least two distinct articles to take the direct answer route. Fresh requests use a publication cutoff unless the caller supplies one.

In the refresh node, Groq binds to the LangChain `fetch_news` tool and supplies a search phrase. The callback indexes the returned articles. The service runs a baseline search and offers two additional tools to Groq in a single follow-up.

- `retrieve_news` accepts a focused semantic query and adds matching excerpts while preserving the caller’s filters.
- `summarize_news` uses the retrieved excerpts for up to three article IDs and passes its notes to the final response prompt. The final answer has its own citation numbering. Search notes omit intermediate citation numbers, and the prompt directs the model to ground each detail in the numbered excerpts.

The graph is acyclic. A refresh can fetch once and execute up to two follow-up tool calls, and the graph sets a recursion limit. Tool outputs may contain untrusted publisher text. The final prompt distinguishes evidence from instructions and requires numbered citations. The server numbers sources, rejects missing or out-of-range citations on factual answers, and returns source metadata from Chroma. Citation validation verifies references and does not establish that every claim follows from its excerpt. When matching evidence is absent, the answer explicitly reports that gap.

## Module responsibilities

| Module | Responsibility |
| --- | --- |
| `news_assistant/ingestion.py` | Feed discovery, network retrieval, HTML extraction, cleaning, deduplication, and ranking |
| `news_assistant/store.py` | Recursive chunking, local embeddings, persistence, metadata filtering, and retrieval |
| `news_assistant/service.py` | Groq integration, tool execution, graph routing, summaries, and verified source references |
| `news_assistant/models.py` | Environment configuration and API data contracts |
| `news_assistant/api.py` | Validation, HTTP error mapping, routes, and Swagger |
| `streamlit_app.py` | REST client, news and research forms, source links, and Pandas/Matplotlib analytics |
| `tests/test_pipeline.py` | Fixture-driven application tests backed by real temporary Chroma storage |
