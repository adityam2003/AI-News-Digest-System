import hashlib
from threading import RLock

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .ingestion import rank, title_key
from .models import CollectedArticle

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def metadata_filter(topic=None, source=None, since=None):
    clauses = []
    if topic:
        clauses.append({"topics": {"$contains": topic.casefold()}})
    if source:
        clauses.append({"source_key": source.casefold()})
    if since:
        clauses.append({"published_ts": {"$gte": since.timestamp()}})
    if len(clauses) > 1:
        return {"$and": clauses}
    return clauses[0] if clauses else None


class NewsIndex:
    def __init__(self, path, embed=None):
        self.client = chromadb.PersistentClient(path=path, settings=ChromaSettings(anonymized_telemetry=False))
        self.chunks = self.client.get_or_create_collection(
            "news_minilm_v1", embedding_function=None, configuration={"hnsw": {"space": "cosine"}},
        )
        self.catalog = self.client.get_or_create_collection("news_articles_v1", embedding_function=None)
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=140)
        self.lock = RLock()
        self.model = None
        self.embed = embed or self._embed

    def _embed(self, texts):
        from sentence_transformers import SentenceTransformer

        if self.model is None:
            self.model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
        return self.model.encode(texts, batch_size=16, normalize_embeddings=True).tolist()

    @staticmethod
    def _article(article_id, body, metadata):
        return CollectedArticle.model_validate({
            **metadata, "id": article_id, "text": body,
            "published_at": metadata.get("published_at"),
        })

    def put(self, articles, topic):
        saved = []
        with self.lock:
            for article in articles:
                key = title_key(article.title)
                conditions = [{"id": article.id}]
                if key:
                    conditions.append({"title_key": key})
                existing = self.catalog.get(
                    where={"$or": conditions} if len(conditions) > 1 else conditions[0],
                    limit=1, include=["documents", "metadatas"],
                )
                topics = [topic.casefold()]
                if existing["ids"]:
                    old_metadata = existing["metadatas"][0]
                    topics = sorted(set(old_metadata["topics"]) | set(topics))
                    article = self._article(existing["ids"][0], existing["documents"][0], old_metadata)
                    self.chunks.update(ids=old_metadata["chunk_ids"], metadatas=[
                        {"topics": topics} for _ in old_metadata["chunk_ids"]
                    ])
                    self.catalog.update(ids=[article.id], metadatas=[{"topics": topics}])
                else:
                    self._insert(article, key, topics)
                saved.append(article)
        return list({article.id: article for article in saved}.values())

    def _insert(self, article, key, topics):
        docs = self.splitter.split_text(f"{article.title}\n\n{article.text}")
        chunk_ids = [hashlib.sha256(f"{article.id}:{i}".encode()).hexdigest() for i in range(len(docs))]
        record = article.model_dump(mode="json", exclude={"text", "score"}, exclude_none=True)
        record.update(
            title_key=key, source_key=article.source.casefold(), topics=topics,
            published_ts=article.published_at.timestamp() if article.published_at else -1.0,
        )
        self.chunks.upsert(ids=chunk_ids, documents=docs, embeddings=self.embed(docs), metadatas=[record] * len(docs))
        self.catalog.upsert(ids=[article.id], documents=[article.text], embeddings=[[1.0]],
                            metadatas=[{**record, "chunk_ids": chunk_ids}])

    def list(self, limit, topic=None, source=None, since=None):
        result = self.catalog.get(where=metadata_filter(topic, source, since), include=["metadatas"])
        return rank(result["metadatas"], topic or "", limit)

    def articles(self, ids):
        result = self.catalog.get(ids=ids, include=["documents", "metadatas"])
        articles = {
            article_id: self._article(article_id, document, metadata)
            for article_id, document, metadata in zip(result["ids"], result["documents"], result["metadatas"])
        }
        return [articles[article_id] for article_id in dict.fromkeys(ids) if article_id in articles]

    def retrieve(self, query, topic=None, source=None, since=None):
        with self.lock:
            if not self.chunks.count():
                return []
            result = self.chunks.query(
                query_embeddings=self.embed([query]), n_results=24,
                where=metadata_filter(topic, source, since), include=["documents", "metadatas", "distances"],
            )
            hits = []
            counts = {}
            ids = list({metadata["id"] for metadata in result["metadatas"][0]})
            committed = set(self.catalog.get(ids=ids, include=[])["ids"]) if ids else set()
            for doc, metadata, distance in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0]
            ):
                article_id = metadata["id"]
                if article_id not in committed or distance > 0.72 or counts.get(article_id, 0) >= 2:
                    continue
                counts[article_id] = counts.get(article_id, 0) + 1
                hits.append((metadata, doc))
                if len(hits) == 8:
                    break
            return hits
