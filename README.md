# Agentic AI News Aggregator & Research Assistant

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Database-orange?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-success?style=flat-square)

## Overview

An Agentic AI-powered news aggregation and research assistant designed to automate news discovery, summarization, relevance-based ranking, and context-grounded question answering.

The application combines Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), and multi-step agentic workflows to help users discover, understand, and research news across multiple sources.

## Key Features

### News Aggregation

- Dynamic news retrieval from multiple RSS feeds.
- Topic-based article discovery.
- Article processing, cleaning, and deduplication.
- Relevance and recency-based article ranking.

### AI-Powered Summarization

- Automated news summarization using LLMs.
- Extraction of key information from article content.
- Concise and context-aware news digests.

### Agentic AI

- LLM-powered agents using LangChain.
- Tool calling for dynamic information retrieval.
- Multi-step workflow orchestration using LangGraph.
- Conditional routing between fresh news retrieval and existing knowledge.

### Retrieval-Augmented Generation (RAG)

- Document processing and text chunking.
- Vector embedding generation.
- Persistent vector storage using ChromaDB.
- Semantic search and metadata-based retrieval.
- Context-grounded responses with source citations.

### Research Assistant

- Natural language question answering.
- Information retrieval across multiple articles.
- Context-aware responses supported by original news sources.

### Backend Services

- RESTful API development using FastAPI.
- Request and response validation using Pydantic.
- Modular architecture for ingestion, retrieval, and AI workflows.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Generative AI | LangChain, LangGraph, Groq API |
| AI Techniques | Agentic AI, RAG, Prompt Engineering, Tool Calling |
| Embeddings | Sentence Transformers (all-MiniLM-L6-v2) |
| Vector Database | ChromaDB |
| Backend | FastAPI, Pydantic |
| News Retrieval | Feedparser, RSS Feeds |
| Frontend | Streamlit |

## Application Workflow

1. The user provides a news topic or research query.
2. The agent determines whether fresh information is required.
3. Relevant articles are fetched from RSS feeds or retrieved from ChromaDB.
4. Newly collected articles are cleaned, processed, and chunked.
5. Embeddings are generated and stored in the vector database.
6. Relevant documents are retrieved through semantic search.
7. The LLM generates a context-grounded response with source references.

For a detailed explanation of the system architecture, ranking mechanism, and agentic workflows, refer to [ARCHITECTURE.md](ARCHITECTURE.md).

## News Sources

The application retrieves news from publicly accessible RSS feeds, including:

- Google News
- BBC News
- TechCrunch
- The Verge
- Hacker News

Article content availability depends on the respective publisher and its access policies.

## Example Queries

- What are the latest developments in Generative AI?
- Summarize today's major technology news.
- What are the recent developments in the semiconductor industry?
- Compare recent AI announcements from major technology companies.
- Provide a summary of recent cybersecurity developments.

## REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API availability |
| POST | `/news/fetch` | Fetch and index news by topic |
| GET | `/news` | Retrieve collected articles |
| GET | `/news/trending` | Retrieve ranked articles |
| POST | `/news/summarize` | Generate article summaries and digests |
| POST | `/chat` | Query the research assistant |

## Installation

### Prerequisites

- Python 3.11+
- Git
- Groq API Key

### Clone the Repository

```bash
git clone https://github.com/adityam2003/Agentic-AI-News-Aggregator.git

cd Agentic-AI-News-Aggregator
```

### Create a Virtual Environment

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

You can obtain a Groq API key from the [Groq Console](https://console.groq.com/keys).

Never commit API keys or environment files to version control.

### Run the Backend

```bash
python -m uvicorn news_assistant.api:app --host 127.0.0.1 --port 8000
```

### Run the Frontend

Open a separate terminal, activate the virtual environment, and run:

```bash
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

### Access the Application

| Service | URL |
|---|---|
| Streamlit Dashboard | http://127.0.0.1:8501 |
| FastAPI Backend | http://127.0.0.1:8000 |
| Swagger API Documentation | http://127.0.0.1:8000/docs |

## Future Enhancements

- Automated periodic news ingestion.
- Personalized news recommendations.
- Hybrid semantic and keyword search.
- News sentiment analysis.
- Historical news trend visualization.
- RAG evaluation and retrieval optimization.
- Docker-based deployment.

## Limitations

- News availability depends on external RSS feeds.
- Some publishers provide limited article content.
- LLM-generated responses may contain inaccuracies.
- Generated information should be verified against original sources.

## Project Objectives

This project explores the practical application of:

- Generative AI and Large Language Models
- Agentic AI and intelligent tool calling
- Retrieval-Augmented Generation
- Semantic search and vector databases
- Multi-step AI workflow orchestration
- Backend API development

## Note

Developed as an independent project exploring Agentic AI, Retrieval-Augmented Generation, and intelligent information retrieval systems.