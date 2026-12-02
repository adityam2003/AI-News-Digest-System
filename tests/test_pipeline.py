import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from news_assistant import ingestion
from news_assistant.api import create_app
from news_assistant.models import CollectedArticle, Settings
from news_assistant.service import NewsService, SummaryText
from news_assistant.store import NewsIndex


def embed(texts):
    return [[1.0, 0.0] if "chip" in text.lower() else [0.0, 1.0] for text in texts]


def article(title="Chip maker opens factory", url="https://example.org/story"):
    return CollectedArticle(
        id=hashlib.sha256(url.encode()).hexdigest()[:32], title=title, url=url,
        source="Example News", published_at=datetime.now(timezone.utc), description="A chip factory.",
        content_kind="article", text=("The chip maker opened a factory in Osaka. " * 25).strip(),
    )


class FixtureCollector:
    def __init__(self):
        self.topics = []

    def fetch(self, topic, limit):
        self.topics.append(topic)
        return [article()], []


def tool_call(name, args):
    return {"name": name, "args": args, "id": f"call_{name}", "type": "tool_call"}


class FixtureLLM:
    def __init__(self):
        self.article_id = article().id
        self.answer = "The chip maker opened a factory in Osaka [1]."
        self.summary_calls = 0
        self.last_prompt = None

    def invoke(self, messages):
        self.last_prompt = messages[-1].content
        return AIMessage(content=self.answer)

    def bind_tools(self, tools, **kwargs):
        if kwargs.get("tool_choice"):
            return lambda_model([tool_call("fetch_news", {"topic": "chip factory"})])
        return lambda_model([
            tool_call("retrieve_news", {"query": "chip factory"}),
            tool_call("summarize_news", {"article_ids": [self.article_id]}),
        ])

    def with_structured_output(self, schema):
        assert schema is SummaryText
        return type("SummaryFixture", (), {"invoke": lambda _, messages: self.summarize()})()

    def summarize(self):
        self.summary_calls += 1
        return SummaryText(summary="A factory opened [1].", key_points=["The location is Osaka [1]."])


def lambda_model(calls):
    return type("ToolFixture", (), {"invoke": lambda _, messages: AIMessage(content="", tool_calls=calls)})()


@pytest.fixture
def setup(tmp_path):
    settings = Settings(chroma_path=str(tmp_path), groq_api_key="")
    collector = FixtureCollector()
    llm = FixtureLLM()
    return NewsService(settings, index=NewsIndex(settings.chroma_path, embed), collector=collector, model=llm)


def test_rss_description_and_extraction(monkeypatch):
    feed = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>Test</title>
    <item><title>Chip &amp; fabrication</title><link>https://example.org/story?utm_source=test</link>
    <description><![CDATA[<p>RSS evidence</p><script>ignore</script>]]></description></item>
    </channel></rss>"""
    monkeypatch.setattr(ingestion, "public_address", lambda url: "93.184.216.34")

    def transport(request):
        assert request.headers["host"] == "example.org"
        if request.url.path == "/rss":
            return httpx.Response(200, content=feed)
        if request.url.path == "/open":
            html = "<html><body><article><h1>A semiconductor report</h1><p>" + (
                "The semiconductor producer reported new chip fabrication capacity for the region. " * 12
            ) + "</p></article></body></html>"
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        return httpx.Response(403)

    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        row = ingestion.feed_rows(client, "Example News", "https://example.org/rss")[0]
        assert row["title"] == "Chip & fabrication"
        assert row["url"] == "https://example.org/story"
        fallback = ingestion.enrich(client, row)
        assert fallback.content_kind == "rss"
        assert fallback.text == "Chip & fabrication\nRSS evidence"
        open_article = ingestion.enrich(client, {**row, "url": "https://example.org/open"})
        assert open_article.content_kind == "article"
        assert "fabrication capacity" in open_article.text


def test_redirect_rechecks_destination(monkeypatch):
    monkeypatch.setattr(ingestion, "public_address", lambda url: "93.184.216.34" if "example.org" in url else None)

    def transport(request):
        return httpx.Response(302, headers={"Location": "http://127.0.0.1/private"})

    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(ValueError, match="public host"):
            ingestion.download(client, "https://example.org/story")


def test_rank_deduplicates_and_uses_recency():
    now = datetime.now(timezone.utc)
    base = {"description": "", "published_at": now, "google": False}
    rows = [
        {**base, "title": "Other topic", "url": "https://example.org/other"},
        {**base, "title": "Chip report", "url": "https://example.org/old", "published_at": now - timedelta(days=5)},
        {**base, "title": "Chip report!", "url": "https://example.org/new"},
    ]
    assert [item["url"] for item in ingestion.rank(rows, "chip", 4, filter_topic=True)] == [
        "https://example.org/new"
    ]


def test_persistence_dedup_and_filters(tmp_path):
    index = NewsIndex(str(tmp_path), embed)
    stored = article()
    assert index.put([stored], "Chip")[0].id == stored.id
    duplicate = article(stored.title, "https://other.example/duplicate")
    assert index.put([duplicate], "Manufacturing")[0].id == stored.id
    reopened = NewsIndex(str(tmp_path), embed)
    assert len(reopened.list(10)) == 1
    assert reopened.chunks.count() >= 2
    assert reopened.retrieve("chip", "manufacturing", "example news", datetime.now(timezone.utc) - timedelta(days=1))
    assert not reopened.retrieve("chip", source="Other News")
    assert not reopened.retrieve("chip", since=datetime.now(timezone.utc) + timedelta(days=1))
    assert reopened.articles([stored.id])[0].text == stored.text


def test_api_news_summary_and_validation(setup):
    with TestClient(create_app(setup)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/docs").status_code == 200
        assert client.post("/news/fetch", json={"topic": " ", "limit": 99}).status_code == 422
        assert client.get("/news", params={"since": "2026-01-01T00:00:00"}).status_code == 422
        response = client.post("/news/fetch", json={"topic": "chip factory"})
        assert response.status_code == 200
        item = response.json()["articles"][0]
        assert "text" not in item
        repeated = client.post("/news/fetch", json={"topic": "chip factory"}).json()["articles"][0]
        assert repeated["id"] == item["id"]
        assert repeated["score"] > 0
        assert client.get("/news", params={"source": "Example News"}).json()["articles"][0]["id"] == item["id"]
        assert client.get("/news/trending", params={"topic": "chip factory"}).json()["articles"]
        assert client.post("/news/summarize", json={"article_ids": ["0" * 32]}).status_code == 404
        digest = client.post("/news/summarize", json={"article_ids": [item["id"]], "topic": "chip factory"})
        assert digest.status_code == 200
        assert digest.json()["sources"][0]["url"] == item["url"]


def test_graph_refreshes_indexes_calls_tools_and_reuses_evidence(setup):
    with TestClient(create_app(setup)) as client:
        fresh = client.post("/chat", json={"question": "What is the latest chip factory news?"})
        assert fresh.status_code == 200, fresh.text
        assert fresh.json()["fetched_news"]
        assert fresh.json()["sources"][0]["url"] == article().url
        assert setup.collector.topics == ["chip factory"]
        assert setup.model.summary_calls == 1
        assert '"summary": "A factory opened."' in setup.model.last_prompt
        cached = client.post("/chat", json={"question": "Where did the chip factory open?"})
        assert cached.status_code == 200
        assert cached.json()["fetched_news"] is False
        assert setup.collector.topics == ["chip factory"]
        setup.model.answer = "It opened in Osaka [9]."
        assert client.post("/chat", json={"question": "Where did the chip factory open?"}).status_code == 502


def test_missing_evidence_and_credentials(setup):
    with TestClient(create_app(setup)) as client:
        result = client.post("/chat", json={"question": "Where is the chip factory?", "source": "Unrelated source"})
        assert result.status_code == 200
        assert result.json()["sources"] == []
    setup.model = None
    with TestClient(create_app(setup)) as client:
        assert client.post("/chat", json={"question": "Where is the chip factory?"}).status_code == 503


def test_streamlit_pages(monkeypatch, setup):
    with TestClient(create_app(setup)) as client:
        def request(method, url, *, timeout, **kwargs):
            return client.request(method, url, **kwargs)

        monkeypatch.setattr(httpx, "request", request)
        app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
        ui = AppTest.from_file(app_path, default_timeout=30).run()
        assert not ui.exception
        ui.text_input[0].set_value("chip factory")
        ui.button[0].click().run()
        assert not ui.exception
        assert any("Chip maker" in element.value for element in ui.text)
        ui.multiselect[0].select(article().id)
        ui.button[1].click().run()
        assert not ui.exception
        assert any("A factory opened" in element.value for element in ui.text)
        ui.sidebar.radio[0].set_value("Research assistant").run()
        ui.text_area[0].set_value("Where is the chip factory?")
        ui.button[0].click().run()
        assert not ui.exception
        assert any("opened a factory in Osaka" in element.value for element in ui.text)
        ui.sidebar.radio[0].set_value("Analytics").run()
        assert not ui.exception
        assert ui.metric[0].value == "1"
        assert len(ui.get("image")) == 2
