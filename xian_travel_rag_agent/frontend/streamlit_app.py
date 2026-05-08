"""Streamlit front end for the Xi'an travel RAG Agent assistant."""

from __future__ import annotations

import html
import json
import sys
import uuid
from pathlib import Path
from typing import Iterator

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_frontend_api_base_url


APP_NAME = "西安旅游助手"
API_BASE = get_frontend_api_base_url()
WELCOME_MESSAGE = "你好，我是西安旅游助手。你可以问我兵马俑、大雁塔、钟楼附近怎么玩，我会结合知识库给你介绍景点并规划行程。"

st.set_page_config(page_title=APP_NAME, page_icon="📍", layout="wide")


def inject_style() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: #f7f9fc;
            color: #172033;
        }
        section[data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid #e7edf6;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            min-height: 46px;
            padding: 8px 10px;
            border-radius: 10px;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background: #eef5ff;
        }
        .brand {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 10px 4px 22px;
            font-size: 25px;
            font-weight: 800;
            color: #14213d;
        }
        .brand-icon {
            width: 38px;
            height: 38px;
            border-radius: 12px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            color: white;
            background: linear-gradient(135deg, #1d74ff, #31c7c7);
            font-size: 20px;
        }
        .hero-panel {
            border-radius: 8px;
            padding: 30px 34px;
            margin-bottom: 22px;
            background:
                linear-gradient(90deg, rgba(234,244,255,0.96), rgba(238,252,249,0.95)),
                radial-gradient(circle at 92% 20%, rgba(37, 116, 255, 0.18), transparent 24%);
            border: 1px solid #deebfb;
        }
        .hero-title {
            font-size: 31px;
            line-height: 1.25;
            font-weight: 850;
            margin: 0 0 8px;
            letter-spacing: 0;
        }
        .hero-subtitle {
            color: #60708a;
            font-size: 16px;
            margin: 0;
        }
        .metric-strip {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 12px;
            margin: 14px 0 18px;
        }
        .metric {
            background: #ffffff;
            border: 1px solid #e7edf6;
            border-radius: 8px;
            padding: 14px 16px;
        }
        .metric b {
            display: block;
            font-size: 22px;
            color: #1967f2;
            margin-bottom: 2px;
        }
        .metric span {
            color: #65758b;
            font-size: 13px;
        }
        .card {
            background: #ffffff;
            border: 1px solid #e7edf6;
            border-radius: 8px;
            padding: 16px;
            min-height: 188px;
            box-shadow: 0 8px 22px rgba(22, 34, 51, 0.04);
        }
        .card-title {
            font-size: 17px;
            font-weight: 800;
            color: #172033;
            margin-bottom: 8px;
        }
        .card-meta {
            color: #64748b;
            font-size: 13px;
            margin-bottom: 10px;
        }
        .card-summary {
            color: #36455c;
            font-size: 14px;
            line-height: 1.58;
            margin-bottom: 12px;
        }
        .badge {
            display: inline-block;
            border-radius: 999px;
            background: #eef5ff;
            color: #1d63d8;
            font-size: 12px;
            padding: 4px 9px;
            margin: 0 6px 6px 0;
        }
        .section-title {
            font-size: 21px;
            font-weight: 850;
            margin: 22px 0 12px;
            color: #172033;
        }
        .api-warning {
            border: 1px solid #ffd8a8;
            background: #fff7ed;
            color: #9a3412;
            padding: 12px 14px;
            border-radius: 8px;
            margin: 10px 0;
        }
        div[data-testid="stChatInput"] textarea {
            border-radius: 14px;
        }
        @media (max-width: 900px) {
            .metric-strip {
                grid-template-columns: 1fr;
            }
            .hero-panel {
                padding: 24px 20px;
            }
            .hero-title {
                font-size: 25px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state() -> None:
    query_session_id = st.query_params.get("session_id")
    if "session_id" not in st.session_state:
        st.session_state.session_id = query_session_id or uuid.uuid4().hex
        st.query_params["session_id"] = st.session_state.session_id
    if "page" not in st.session_state:
        st.session_state.page = "首页"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "history_loaded" not in st.session_state:
        st.session_state.history_loaded = False


def api_get(path: str, params: dict[str, object] | None = None) -> dict[str, object]:
    response = requests.get(f"{API_BASE}{path}", params=params, timeout=10)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=60)
def fetch_recommendations(limit: int = 8) -> dict[str, object]:
    return api_get("/api/recommendations", {"limit": limit})


@st.cache_data(ttl=60)
def fetch_attractions(keyword: str = "", level: str = "", district: str = "") -> dict[str, object]:
    return api_get("/api/attractions", {"keyword": keyword, "level": level, "district": district})


def fetch_history() -> list[dict[str, object]]:
    data = api_get("/api/history", {"session_id": st.session_state.session_id, "limit": 50})
    return list(data.get("messages", []))


def load_history_once() -> None:
    if st.session_state.history_loaded:
        return
    try:
        history = fetch_history()
        st.session_state.messages = [
            {"role": str(item["role"]), "content": str(item["content"])} for item in history
        ]
    except Exception:
        st.session_state.messages = []
    if not st.session_state.messages:
        st.session_state.messages = [{"role": "assistant", "content": WELCOME_MESSAGE}]
    st.session_state.history_loaded = True


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            f'<div class="brand"><span class="brand-icon">旅</span>{APP_NAME}</div>',
            unsafe_allow_html=True,
        )
        if st.button("旅游助手", use_container_width=True):
            st.session_state.page = "首页"
            st.rerun()
        page = st.radio(
            "导航",
            ["首页", "景点", "智能问答"],
            index=["首页", "景点", "智能问答"].index(st.session_state.page),
            label_visibility="collapsed",
        )
        if page != st.session_state.page:
            st.session_state.page = page
            st.rerun()


def show_api_warning(exc: Exception) -> None:
    st.markdown(
        f"""
        <div class="api-warning">
        后端接口暂时不可用：{html.escape(str(exc))}<br>
        请先在项目目录运行：<code>uvicorn backend.main:app --reload --port 8000</code>
        </div>
        """,
        unsafe_allow_html=True,
    )


def attraction_card(item: dict[str, object]) -> str:
    tags = "".join(f'<span class="badge">{html.escape(str(tag))}</span>' for tag in list(item.get("tags", []))[:3])
    return f"""
    <div class="card">
      <div class="card-title">{html.escape(str(item.get("name", "")))}</div>
      <div class="card-meta">{html.escape(str(item.get("level", "")))} · {html.escape(str(item.get("district", "")))}</div>
      <div class="card-summary">{html.escape(str(item.get("summary", "")))}</div>
      <div>{tags}</div>
    </div>
    """


def render_cards(items: list[dict[str, object]], columns: int = 3) -> None:
    if not items:
        st.info("没有找到匹配的景点。")
        return
    cols = st.columns(columns)
    for index, item in enumerate(items):
        with cols[index % columns]:
            st.markdown(attraction_card(item), unsafe_allow_html=True)


def show_home() -> None:
    st.markdown(
        """
        <div class="hero-panel">
          <div class="hero-title">你好，我来帮你规划西安旅行</div>
          <p class="hero-subtitle">输入一个景点或旅行想法，助手会检索知识库、调用行程工具，并生成适合你的游玩路线。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    try:
        data = fetch_attractions()
        recommendations = list(fetch_recommendations(limit=8).get("items", []))
        st.markdown(
            f"""
            <div class="metric-strip">
              <div class="metric"><b>{data.get("total", 0)}</b><span>收录景点与地标</span></div>
              <div class="metric"><b>5</b><span>西安 5A 核心景区</span></div>
              <div class="metric"><b>3</b><span>推荐经典线路</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="section-title">推荐景点</div>', unsafe_allow_html=True)
        render_cards(recommendations[:6], columns=3)
        st.markdown('<div class="section-title">快速提问</div>', unsafe_allow_html=True)
        quick_questions = [
            "介绍一下兵马俑并规划一日游",
            "钟楼附近怎么玩",
            "西安有哪些 5A 景区",
        ]
        quick_cols = st.columns(3)
        for index, question in enumerate(quick_questions):
            with quick_cols[index]:
                if st.button(question, use_container_width=True):
                    st.session_state.pending_prompt = question
                    st.session_state.page = "智能问答"
                    st.rerun()
    except Exception as exc:
        show_api_warning(exc)


def show_attractions() -> None:
    st.markdown('<div class="section-title">景点汇</div>', unsafe_allow_html=True)
    try:
        meta = fetch_attractions()
        levels = [""] + list(meta.get("levels", []))
        districts = [""] + list(meta.get("districts", []))
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            keyword = st.text_input("搜索景点", placeholder="例如：兵马俑、大雁塔、钟楼")
        with col2:
            level = st.selectbox("等级", levels, format_func=lambda value: "全部等级" if not value else value)
        with col3:
            district = st.selectbox("区域", districts, format_func=lambda value: "全部区域" if not value else value)

        data = fetch_attractions(keyword=keyword, level=level, district=district)
        items = list(data.get("items", []))
        st.caption(f"共找到 {data.get('total', len(items))} 个景点或地标")
        render_cards(items, columns=3)
    except Exception as exc:
        show_api_warning(exc)


def stream_chat(message: str) -> Iterator[tuple[str, dict[str, object]]]:
    response = requests.post(
        f"{API_BASE}/api/chat/stream",
        json={"session_id": st.session_state.session_id, "message": message},
        timeout=180,
        stream=True,
    )
    response.raise_for_status()
    event = ""
    data_lines: list[str] = []
    for raw_line in response.iter_lines(decode_unicode=True):
        if raw_line is None:
            continue
        line = raw_line.strip()
        if not line:
            if event:
                payload = json.loads("\n".join(data_lines)) if data_lines else {}
                yield event, payload
            event = ""
            data_lines = []
            continue
        if line.startswith("event:"):
            event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())


def render_chat_messages() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def handle_prompt(prompt: str) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status = st.empty()
        placeholder = st.empty()
        status.info("思考中...")
        answer = ""
        try:
            for event, data in stream_chat(prompt):
                if event == "thinking":
                    status.info(str(data.get("message", "思考中...")))
                elif event == "token":
                    status.empty()
                    answer += str(data.get("content", ""))
                    placeholder.markdown(answer + "▌")
                elif event == "done":
                    status.empty()
                    answer = str(data.get("answer") or answer)
                    placeholder.markdown(answer)
                elif event == "error":
                    status.empty()
                    answer = f"运行失败：{data.get('message', '未知错误')}"
                    st.error(answer)
        except Exception as exc:
            status.empty()
            answer = f"请求后端失败：{exc}"
            st.error(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})


def show_chat() -> None:
    load_history_once()
    st.markdown('<div class="section-title">智能问答</div>', unsafe_allow_html=True)

    quick_cols = st.columns(4)
    quick_questions = ["兵马俑一日游", "钟楼附近怎么玩", "大雁塔晚上怎么玩", "西安有哪些 5A 景区"]
    for index, question in enumerate(quick_questions):
        with quick_cols[index]:
            if st.button(question, use_container_width=True, key=f"quick_{index}"):
                st.session_state.pending_prompt = question
                st.rerun()

    render_chat_messages()
    pending = st.session_state.pop("pending_prompt", None) if "pending_prompt" in st.session_state else None
    prompt = st.chat_input("询问西安景点、路线或附近玩法...")
    active_prompt = pending or prompt
    if active_prompt:
        handle_prompt(str(active_prompt))


def main() -> None:
    inject_style()
    init_state()
    render_sidebar()
    if st.session_state.page == "首页":
        show_home()
    elif st.session_state.page == "景点":
        show_attractions()
    else:
        show_chat()


if __name__ == "__main__":
    main()
