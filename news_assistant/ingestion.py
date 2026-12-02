import hashlib
import ipaddress
import re
import socket
from calendar import timegm
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import feedparser
import httpx
import numpy as np
import pandas as pd
import trafilatura

from .models import CollectedArticle

FEEDS = {
    "BBC News": "https://feeds.bbci.co.uk/news/technology/rss.xml",
    "TechCrunch": "https://techcrunch.com/feed/",
    "The Verge": "https://www.theverge.com/rss/index.xml",
    "Hacker News": "https://news.ycombinator.com/rss",
}
USER_AGENT = "AgenticNewsResearch/1.0"
MAX_BYTES = 2_000_000


class HTMLText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def clean_html(value: str) -> str:
    parser = HTMLText()
    parser.feed(value)
    parser.close()
    return " ".join(" ".join(parser.parts).split())


def canonical_url(value: str) -> str:
    try:
        url = urlsplit(value.strip())
        port = url.port
        if url.scheme not in {"https", "http"} or not url.hostname or url.username or url.password:
            return ""
        if port and port != (443 if url.scheme == "https" else 80):
            return ""
        if not re.fullmatch(r"[a-zA-Z0-9.-]+", url.hostname):
            return ""
        pairs = sorted(
            (key, item) for key, item in parse_qsl(url.query, keep_blank_values=True)
            if not key.lower().startswith("utm_") and key.lower() not in {"fbclid", "gclid"}
        )
        return urlunsplit((url.scheme, url.hostname.lower(), url.path or "/", urlencode(pairs), ""))
    except ValueError:
        return ""


def public_address(url: str) -> str | None:
    host = urlsplit(url).hostname
    if not host:
        return None
    try:
        addresses = [ipaddress.ip_address(entry[4][0]) for entry in
                     socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)]
        if addresses and all(address.is_global for address in addresses):
            return str(min(addresses, key=lambda address: address.version))
    except (OSError, ValueError):
        return None
    return None


def download(client: httpx.Client, url: str, *, article: bool = False) -> tuple[bytes, str]:
    for _ in range(4):
        url = canonical_url(url)
        address = public_address(url) if url else None
        if not address:
            raise ValueError("URL does not resolve to a public host")
        original = httpx.URL(url)
        with client.stream(
            "GET", original.copy_with(host=address), headers={"Host": original.netloc.decode()},
            extensions={"sni_hostname": original.host},
        ) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers["location"])
                continue
            response.raise_for_status()
            if article and "html" not in response.headers.get("content-type", "").lower():
                raise ValueError("Article is not HTML")
            data = bytearray()
            for block in response.iter_bytes(chunk_size=16_384):
                data.extend(block)
                if len(data) > MAX_BYTES:
                    raise ValueError("Response exceeds size limit")
            return bytes(data), url
    raise ValueError("Too many redirects")


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold())) - {
        "a", "an", "and", "are", "for", "from", "in", "is", "latest", "news",
        "of", "on", "recent", "the", "to", "today", "what", "with",
    }


def title_key(title: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", title.casefold()))


def score_frame(frame: pd.DataFrame, topic: str) -> pd.DataFrame:
    query = tokens(topic)
    relevance = np.array([
        (len(query & tokens(title)) * 0.8 + len(query & tokens(description)) * 0.2)
        / max(len(query), 1)
        for title, description in zip(frame.title, frame.description)
    ])
    dates = pd.to_datetime(frame.published_at, utc=True, errors="coerce", format="mixed")
    hours = (pd.Timestamp.now(tz="UTC") - dates).dt.total_seconds().to_numpy() / 3600
    recency = np.where(np.isfinite(hours), np.exp(-np.maximum(hours, 0) / 72), 0)
    return frame.assign(relevance=relevance, score=0.7 * relevance + (0.3 if query else 1) * recency)


def rank(rows: list[dict], topic: str, limit: int, *, filter_topic: bool = False) -> list[dict]:
    if not rows:
        return []
    frame = score_frame(pd.DataFrame(rows), topic)
    if filter_topic and tokens(topic):
        frame = frame[(frame.relevance > 0) | frame.google]
    frame = frame.assign(title_key=frame.title.map(title_key))
    return (
        frame.sort_values(["score", "url"], ascending=[False, True])
        .drop_duplicates("url").drop_duplicates("title_key")
        .head(limit).drop(columns=["relevance", "title_key"]).to_dict("records")
    )


def feed_rows(client: httpx.Client, name: str, url: str) -> list[dict]:
    data, _ = download(client, url)
    feed = feedparser.parse(data)
    if not feed.entries and (feed.bozo or not feed.version):
        raise ValueError("Invalid RSS feed")
    rows = []
    for entry in feed.entries[:45]:
        title = clean_html(entry.get("title", ""))[:350]
        source = clean_html(entry.get("source", {}).get("title", name))[:160] or name
        if name == "Google News" and title.endswith(f" - {source}"):
            title = title.removesuffix(f" - {source}")
        published = entry.get("published_parsed") or entry.get("updated_parsed")
        link = canonical_url(entry.get("link", ""))
        if title and link:
            description = clean_html(entry.get("summary", ""))[:1800]
            if name == "Google News" and description in {title, f"{title} {source}"}:
                description = ""
            rows.append({
                "title": title, "source": source, "url": link, "description": description,
                "published_at": datetime.fromtimestamp(timegm(published), timezone.utc) if published else None,
                "google": name == "Google News",
            })
    return rows


def enrich(client: httpx.Client, row: dict) -> CollectedArticle:
    row = {key: value for key, value in row.items() if key != "google"}
    text = None
    try:
        page, final_url = download(client, row["url"], article=True)
        if urlsplit(final_url).hostname != "news.google.com":
            text = trafilatura.extract(page, include_comments=False, include_tables=False)
    except (httpx.HTTPError, ValueError, KeyError):
        pass
    if text and len(text.strip()) >= 200:
        row["url"] = final_url
        kind = "article"
    else:
        text = "\n".join(dict.fromkeys(part for part in (row["title"], row["description"]) if part))
        kind = "rss"
    article_id = hashlib.sha256(row["url"].encode()).hexdigest()[:32]
    return CollectedArticle(**row, id=article_id, text=text[:24_000], content_kind=kind)


class NewsCollector:
    def fetch(self, topic: str, limit: int) -> tuple[list[CollectedArticle], list[str]]:
        feeds = {
            "Google News": "https://news.google.com/rss/search?" + urlencode({
                "q": f"{topic} when:7d", "hl": "en-US", "gl": "US", "ceid": "US:en",
            }),
            **FEEDS,
        }
        warnings = []
        rows = []
        with httpx.Client(
            timeout=6, headers={"User-Agent": USER_AGENT}, trust_env=False,
            limits=httpx.Limits(max_keepalive_connections=0),
        ) as client:
            with ThreadPoolExecutor(max_workers=5) as pool:
                jobs = {name: pool.submit(feed_rows, client, name, url) for name, url in feeds.items()}
                for name, job in jobs.items():
                    try:
                        rows.extend(job.result())
                    except (httpx.HTTPError, ValueError, KeyError):
                        warnings.append(f"{name} could not be read.")
                ordered = rank(rows, topic, limit, filter_topic=True)
                articles = list(pool.map(lambda row: enrich(client, row), ordered))
        unique = {article.id: article for article in reversed(articles)}
        return list(reversed(unique.values())), warnings
