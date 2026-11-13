from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

import streamlit as st

from linuxlens import config
from linuxlens.preprocess import normalize_title

COMPARE = "Compare all three"
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!$<>|~])")


def md_escape(text: str) -> str:
    return _MD_SPECIAL.sub(r"\\\1", text)


@st.cache_resource(show_spinner="Loading indexes and encoder (first start only)...")
def _load_engine(index_dir: str):
    from linuxlens.engine import SearchEngine

    engine = SearchEngine.load(Path(index_dir))
    engine.warmup()
    return engine


def search(query: str, mode: str, k: int) -> dict:
    api = os.environ.get("LINUXLENS_API_URL")
    if api:
        qs = urllib.parse.urlencode({"q": query, "mode": mode, "k": k})
        with urllib.request.urlopen(f"{api.rstrip('/')}/search?{qs}", timeout=30) as resp:
            return json.load(resp)
    return _load_engine(str(config.INDEX_DIR)).search(query, mode, k).to_dict()


@st.cache_data(show_spinner=False)
def _dev_judgments() -> dict[str, list[str]]:
    from linuxlens import data

    try:
        queries = data.load_queries()
        qrels = data.load_qrels("dev")
    except FileNotFoundError:
        return {}
    return {normalize_title(queries[q]): sorted(rel) for q, rel in qrels.items() if q in queries}


def render_results(resp: dict, judged: set[str] | None) -> None:
    ids = [r["doc_id"] for r in resp["results"]]
    st.caption(f"{resp['latency_ms']:.1f} ms")
    if judged is not None:
        st.caption(f"Judged-relevant in top {len(ids)}: {len(judged & set(ids))} of {len(judged)}")
    if not ids:
        st.write("No results.")
    for r in resp["results"]:
        mark = "\u2705 " if judged is not None and r["doc_id"] in judged else ""
        st.markdown(f"**{r['rank']}.** {mark}[{md_escape(r['title'])}]({r['url']})")
        st.caption(f"score {r['score']:.4f}")
        if r["snippet"]:
            st.caption(md_escape(r["snippet"]))


def main() -> None:
    st.set_page_config(page_title="LinuxLens", layout="wide")
    st.title("LinuxLens")
    st.caption("Find existing Unix & Linux questions with keyword (BM25), semantic (dense) "
               "or hybrid (RRF) retrieval.")

    with st.sidebar:
        view = st.radio("Retrieval mode", [COMPARE, *config.MODES], index=0)
        k = st.slider("Results per mode", min_value=3, max_value=20, value=10)

    query = st.text_input("Describe your problem", placeholder="how to mount a usb drive").strip()
    if not query:
        st.info("Enter a question above to search.")
        return

    modes = config.MODES if view == COMPARE else (view,)
    try:
        responses = [search(query, m, k) for m in modes]
    except FileNotFoundError:
        st.error("No index found. Run `linuxlens download` and `linuxlens build-index` "
                 "(or just `./run.sh`), then reload this page.")
        return
    except OSError as exc:
        st.error(f"Could not reach the search service at {os.environ.get('LINUXLENS_API_URL')}: {exc}")
        return

    judged_ids = _dev_judgments().get(normalize_title(query))
    judged = set(judged_ids) if judged_ids else None
    if judged is not None:
        st.success(f"This is a development query: \u2705 marks the {len(judged)} judged-relevant "
                   "documents.")

    for col, resp in zip(st.columns(len(responses)), responses):
        with col:
            st.subheader(resp["mode"])
            render_results(resp, judged)


main()
