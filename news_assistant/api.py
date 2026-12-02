import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from groq import APIConnectionError, APIStatusError, RateLimitError
from langchain_core.exceptions import OutputParserException
from pydantic import AwareDatetime, ValidationError

from .models import Answer, ChatRequest, FetchRequest, NewsResult, Settings, Summary, SummaryRequest, Topic
from .service import InvalidCitations, MissingArticles, MissingCredentials, NewsService

logger = logging.getLogger(__name__)


def create_app(service=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.service = service if service is not None else NewsService(Settings())
        yield

    app = FastAPI(
        title="Agentic AI News Aggregator & Research Assistant", version="1.0.0",
        description="Collect public news, summarize articles, and research questions against the local index.",
        lifespan=lifespan,
    )

    @app.exception_handler(MissingCredentials)
    async def missing_key(request, exc):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(MissingArticles)
    async def missing_articles(request, exc):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(RateLimitError)
    async def rate_limited(request, exc):
        return JSONResponse(status_code=429, content={"detail": "Groq rate limit reached. Try again shortly."})

    @app.exception_handler(APIStatusError)
    @app.exception_handler(APIConnectionError)
    async def provider_error(request, exc):
        return JSONResponse(status_code=502, content={"detail": "Groq request failed. Check the API key and model configuration."})

    @app.exception_handler(InvalidCitations)
    @app.exception_handler(OutputParserException)
    @app.exception_handler(ValidationError)
    async def invalid_output(request, exc):
        return JSONResponse(status_code=502, content={"detail": "The response could not be validated against the available evidence."})

    @app.exception_handler(Exception)
    async def internal_error(request, exc):
        logger.error("Request failed for %s (%s)", request.url.path, type(exc).__name__)
        return JSONResponse(status_code=500, content={"detail": "The request failed. Check backend configuration and logs."})

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/news/fetch", response_model=NewsResult, tags=["News"])
    def fetch(payload: FetchRequest, request: Request):
        return request.app.state.service.fetch(payload.topic, payload.limit)

    @app.get("/news", response_model=NewsResult, tags=["News"])
    def news(
        request: Request,
        limit: Annotated[int, Query(ge=1, le=100)] = 30,
        topic: Topic | None = None,
        source: Topic | None = None,
        since: AwareDatetime | None = None,
    ):
        return NewsResult(articles=request.app.state.service.index.list(limit, topic, source, since))

    @app.get("/news/trending", response_model=NewsResult, tags=["News"])
    def trending(
        request: Request,
        limit: Annotated[int, Query(ge=1, le=100)] = 15,
        topic: Topic | None = None,
    ):
        return NewsResult(articles=request.app.state.service.index.list(limit, topic))

    @app.post("/news/summarize", response_model=Summary, tags=["News"])
    def summarize(payload: SummaryRequest, request: Request):
        return request.app.state.service.summarize(payload.article_ids, payload.topic)

    @app.post("/chat", response_model=Answer, tags=["Research"])
    def chat(payload: ChatRequest, request: Request):
        return request.app.state.service.chat(payload)

    return app


app = create_app()
