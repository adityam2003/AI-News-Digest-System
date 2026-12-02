import os

import httpx
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("NEWS_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="News Research Assistant", page_icon="🗞️", layout="wide")
st.title("News Research Assistant")
page = st.sidebar.radio("Workspace", ["News dashboard", "Research assistant", "Analytics"])


def api(method, path, **kwargs):
    try:
        response = httpx.request(method, f"{API_URL}{path}", timeout=180, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail")
        except ValueError:
            detail = None
        st.error(detail if isinstance(detail, str) else f"Backend returned HTTP {exc.response.status_code}.")
    except httpx.RequestError:
        st.error("Could not reach the backend. Check that FastAPI is running and NEWS_API_URL is correct.")
    return None


def show_sources(sources):
    for source in sources:
        st.link_button(f"[{source['number']}] {source['title']}", source["url"])
        st.caption(f"{source['source']} · {'RSS' if source['content_kind'] == 'rss' else 'Article'}")


def show_warnings(result):
    for warning in result["warnings"]:
        st.warning(warning)


if page == "News dashboard":
    with st.form("fetch"):
        topic = st.text_input("Topic", value=st.session_state.get("news_topic", "Generative AI"), max_chars=160)
        limit = st.slider("Articles to fetch", 1, 15, 8)
        submitted = st.form_submit_button("Fetch news", type="primary")
    if submitted and len(topic.strip()) < 2:
        st.warning("Enter a topic with at least two characters.")
    elif submitted:
        st.session_state.news_topic = topic.strip()
        st.session_state.pop("digest", None)
        with st.spinner("Collecting and indexing news…"):
            fetched = api("POST", "/news/fetch", json={"topic": topic, "limit": limit})
        if fetched:
            show_warnings(fetched)
            st.success(f"Indexed or matched {len(fetched['articles'])} articles.")
    active_topic = st.session_state.get("news_topic")
    result = api("GET", "/news/trending", params={"topic": active_topic} if active_topic else {})
    if result is not None:
        articles = result["articles"]
        if not articles:
            st.info("No indexed articles match this view. Fetch a topic to get started.")
        else:
            by_id = {article["id"]: article for article in articles}
            with st.form("summarize"):
                ids = st.multiselect(
                    "Articles to summarize", list(by_id), max_selections=8,
                    format_func=lambda article_id: by_id[article_id]["title"],
                    key=f"summary_articles_{active_topic}",
                )
                summarize = st.form_submit_button("Generate summary")
            if summarize and ids:
                with st.spinner("Generating a source-backed summary…"):
                    st.session_state.digest = api(
                        "POST", "/news/summarize", json={"article_ids": ids, "topic": active_topic}
                    )
            elif summarize:
                st.info("Select at least one article.")
            if st.session_state.get("digest"):
                digest = st.session_state.digest
                st.subheader("Summary")
                st.text(digest["summary"])
                for point in digest["key_points"]:
                    st.text(f"• {point}")
                show_sources(digest["sources"])
            for article in articles:
                with st.container(border=True):
                    st.text(article["title"])
                    published = str(article["published_at"] or "")[:10] or "Date unknown"
                    kind = "Article text" if article["content_kind"] == "article" else "RSS"
                    st.text(f"{article['source']} · {published} · {kind}")
                    if article["description"]:
                        st.text(article["description"])
                    st.link_button("Read source", article["url"])

elif page == "Research assistant":
    with st.form("research"):
        question = st.text_area("Research question", max_chars=1000)
        left, right = st.columns(2)
        topic = left.text_input("Indexed topic filter", max_chars=160)
        source = right.text_input("Publisher filter", max_chars=160)
        fresh = st.checkbox("Fetch fresh news")
        ask = st.form_submit_button("Research", type="primary")
    if ask:
        with st.spinner("Searching the index and gathering evidence…"):
            st.session_state.research_answer = api(
                "POST", "/chat",
                json={"question": question, "topic": topic.strip() or None, "source": source.strip() or None, "fresh": fresh},
            )
    if st.session_state.get("research_answer"):
        result = st.session_state.research_answer
        show_warnings(result)
        st.text(result["answer"])
        if result["sources"]:
            st.subheader("Sources")
            show_sources(result["sources"])

else:
    st.subheader("Indexed news activity")
    result = api("GET", "/news", params={"limit": 100})
    if result is not None and not result["articles"]:
        st.info("Fetch a topic to populate the charts.")
    if result and result["articles"]:
        from matplotlib.figure import Figure

        frame = pd.DataFrame(result["articles"])
        st.caption("Based on up to 100 indexed articles, ranked by publication recency.")
        left, right = st.columns(2)
        left.metric("Articles", len(frame))
        right.metric("Publishers", frame["source"].nunique())
        figure = Figure(figsize=(8, 4))
        axis = figure.subplots()
        publishers = frame["source"].value_counts().head(10).sort_values()
        axis.barh(publishers.index, publishers.values, color="#5575bf")
        axis.set(xlabel="Articles", ylabel="", title="Top publishers")
        figure.tight_layout()
        st.pyplot(figure)
        days = pd.to_datetime(frame["published_at"], utc=True, errors="coerce").dropna().dt.date
        if not days.empty:
            figure = Figure(figsize=(8, 3))
            axis = figure.subplots()
            activity = days.value_counts().sort_index()
            axis.plot(activity.index, activity.values, marker="o", color="#5575bf")
            axis.set(ylabel="Articles", title="Publication activity by day (UTC)")
            figure.autofmt_xdate()
            figure.tight_layout()
            st.pyplot(figure)
