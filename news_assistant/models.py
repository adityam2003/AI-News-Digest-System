from datetime import datetime
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, Field, StringConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict

Topic = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=160)]
ArticleId = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{32}$")]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    chroma_path: str = ".chroma"


class Article(BaseModel):
    id: ArticleId
    title: str
    url: str
    source: str
    published_at: AwareDatetime | None = None
    description: str
    content_kind: Literal["article", "rss"]
    score: float = 0


class CollectedArticle(Article):
    text: str


class FetchRequest(BaseModel):
    topic: Topic
    limit: int = Field(default=8, ge=1, le=15)


class NewsResult(BaseModel):
    articles: list[Article]
    warnings: list[str] = Field(default_factory=list)


class SummaryRequest(BaseModel):
    article_ids: list[ArticleId] = Field(min_length=1, max_length=8)
    topic: Topic | None = None


class Citation(BaseModel):
    number: int
    title: str
    url: str
    source: str
    published_at: datetime | None = None
    content_kind: Literal["article", "rss"]


class Summary(BaseModel):
    summary: str
    key_points: list[str]
    sources: list[Citation]


class ChatRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1000)]
    topic: Topic | None = None
    source: Topic | None = None
    since: AwareDatetime | None = None
    fresh: bool = False


class Answer(BaseModel):
    answer: str
    sources: list[Citation]
    fetched_news: bool
    warnings: list[str] = Field(default_factory=list)
