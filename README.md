# Agentic AI News Aggregator & Research Assistant

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-121212?logo=langchain)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-FF6F61)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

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
| --- | --- |
| Programming Language | Python |
| Generative AI | LangChain, LangGraph, Groq API |
| AI Techniques | Agentic AI, RAG, Prompt Engineering, Tool Calling |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| Backend | FastAPI, Pydantic |
| Data Processing | NumPy, Pandas |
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

## News Sources

The application is designed to retrieve news from publicly accessible RSS feeds, including:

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

## Planned API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| POST | `/news/fetch` | Fetch news by topic |
| GET | `/news` | Retrieve collected articles |
| GET | `/news/trending` | Retrieve ranked articles |
| POST | `/news/summarize` | Generate article summaries |
| POST | `/chat` | Query the research assistant |

## Installation

### Prerequisites

- Python 3.11+
- Git
- Groq API Key

### Clone the Repository

```bash
git clone https://github.com/adityam2003/AI-News-Digest-System.git

cd AI-News-Digest-System
```

### Create a Virtual Environment

```bash
python3 -m venv venv

source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_api_key
```

Never commit API keys or environment files to version control.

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
