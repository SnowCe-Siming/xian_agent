"""RAG + Agent orchestration for the Xi'an travel assistant."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterator

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import StructuredTool

from .attractions import Attraction, AttractionCatalog, get_catalog
from .qwen_models import QwenChatModel
from .rag import TravelRAG


@dataclass
class AgentRun:
    user_query: str
    rag_context: str
    memory_context: str
    plan: dict
    observations: list[str]
    final_messages: list[SystemMessage | HumanMessage]


class XianTravelAgent:
    """A compact ReAct-style Agent for resume-friendly demos."""

    def __init__(
        self,
        llm: QwenChatModel | None = None,
        rag: TravelRAG | None = None,
        catalog: AttractionCatalog | None = None,
    ) -> None:
        self.llm = llm or QwenChatModel()
        self.rag = rag or TravelRAG()
        self.catalog = catalog or get_catalog()
        self.tools = {
            "search_attractions": StructuredTool.from_function(
                func=self._tool_search_attractions,
                name="search_attractions",
                description="按用户问题检索西安景点，返回命中的景点简介、等级、位置、看点和附近可串联景点。",
            ),
            "plan_itinerary": StructuredTool.from_function(
                func=self._tool_plan_itinerary,
                name="plan_itinerary",
                description="围绕一个西安景点生成半日或一日行程规划。",
            ),
            "list_recommendations": StructuredTool.from_function(
                func=self._tool_list_recommendations,
                name="list_recommendations",
                description="列出西安旅游助手推荐景点，适合用户询问西安有哪些景点或第一次来怎么玩。",
            ),
        }

    def prepare(self, user_query: str, memory_context: str = "") -> AgentRun:
        rag_context = self.rag.retrieve_context(user_query)
        plan = self._plan(user_query=user_query, rag_context=rag_context)
        observations = self._run_tools(plan)
        final_messages = self._build_final_messages(
            user_query=user_query,
            rag_context=rag_context,
            memory_context=memory_context,
            plan=plan,
            observations=observations,
        )
        return AgentRun(user_query, rag_context, memory_context, plan, observations, final_messages)

    def answer(self, user_query: str, memory_context: str = "") -> str:
        run = self.prepare(user_query, memory_context=memory_context)
        return str(self.llm.invoke(run.final_messages).content).strip()

    def stream_answer(self, run: AgentRun) -> Iterator[str]:
        for chunk in self.llm.stream(run.final_messages):
            content = getattr(chunk, "content", "")
            if content:
                yield str(content)

    def _plan(self, user_query: str, rag_context: str) -> dict:
        rule_plan = self._rule_based_plan(user_query)
        if rule_plan["confidence"] >= 0.8:
            return rule_plan

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是西安旅游 RAG Agent 的规划器。只输出 JSON，不要输出 Markdown。"
                    "可用 action：search_attractions、plan_itinerary、list_recommendations、answer_only。"
                    "如果用户询问具体景点、附近怎么玩或规划路线，选择 search_attractions 和 plan_itinerary。"
                    "如果用户问推荐景点、5A景区、景点列表，选择 list_recommendations。"
                    "target 填最可能的景点名或别名；trip_length 填 半日 或 一日。",
                ),
                (
                    "human",
                    "用户问题：{query}\n\nRAG 上下文：\n{context}\n\n"
                    '输出格式：{"thought":"...","actions":["..."],"target":"...","trip_length":"...","confidence":0.0}',
                ),
            ]
        )
        try:
            raw = self.llm.invoke(prompt.format_messages(query=user_query, context=rag_context)).content
            plan = self._parse_json(str(raw))
        except Exception:
            plan = {}
        if not plan:
            return rule_plan
        plan.setdefault("confidence", 0.6)
        plan.setdefault("actions", ["answer_only"])
        plan.setdefault("target", rule_plan.get("target", ""))
        plan.setdefault("trip_length", rule_plan.get("trip_length", "一日"))
        return plan

    def _rule_based_plan(self, user_query: str) -> dict:
        matches = self.catalog.find_by_text(user_query, limit=3)
        asks_list = any(word in user_query for word in ("哪些景点", "景点列表", "推荐景点", "5A", "AAAAA", "必去", "第一次来"))
        asks_plan = any(word in user_query for word in ("路线", "行程", "规划", "怎么玩", "附近", "一日", "半日", "游玩"))
        trip_length = "半日" if "半日" in user_query or "半天" in user_query else "一日"

        if matches:
            return {
                "thought": "识别到用户询问具体景点，需要先检索景点资料，再调用行程规划工具。",
                "actions": ["search_attractions", "plan_itinerary"],
                "target": matches[0].name,
                "trip_length": trip_length,
                "confidence": 0.95,
            }
        if asks_list:
            return {
                "thought": "用户在询问景点范围或推荐列表。",
                "actions": ["list_recommendations"],
                "target": "西安推荐景点",
                "trip_length": trip_length,
                "confidence": 0.9,
            }
        if asks_plan:
            return {
                "thought": "用户需要行程规划，但没有明确景点，先给推荐列表再结合 RAG 回答。",
                "actions": ["list_recommendations"],
                "target": "西安推荐景点",
                "trip_length": trip_length,
                "confidence": 0.75,
            }
        return {
            "thought": "未识别到明确工具需求，结合 RAG 与历史对话直接回答。",
            "actions": ["answer_only"],
            "target": "",
            "trip_length": trip_length,
            "confidence": 0.5,
        }

    def _run_tools(self, plan: dict) -> list[str]:
        observations: list[str] = []
        actions = plan.get("actions") or ["answer_only"]
        target = str(plan.get("target") or "")
        trip_length = str(plan.get("trip_length") or "一日")
        for action in actions:
            if action == "search_attractions":
                observations.append(self.tools["search_attractions"].invoke({"query": target}))
            elif action == "plan_itinerary":
                observations.append(
                    self.tools["plan_itinerary"].invoke({"attraction_name": target, "trip_length": trip_length})
                )
            elif action == "list_recommendations":
                observations.append(self.tools["list_recommendations"].invoke({}))
        return observations

    def _tool_search_attractions(self, query: str) -> str:
        matches = self.catalog.find_by_text(query, limit=5) or self.catalog.search(keyword=query)[:5]
        if not matches:
            return "未查到精准匹配景点，可建议用户换一个景点名称，或从首页推荐景点中选择。"
        return self.catalog.as_context(matches)

    def _tool_plan_itinerary(self, attraction_name: str, trip_length: str = "一日") -> str:
        return self.catalog.plan_itinerary(attraction_name=attraction_name, trip_length=trip_length)

    def _tool_list_recommendations(self) -> str:
        items = self.catalog.recommendations(limit=8)
        lines = [
            f"{index}. {item.name}（{item.level}，{item.district}）：{item.summary}"
            for index, item in enumerate(items, start=1)
        ]
        return "\n".join(lines)

    def _build_final_messages(
        self,
        user_query: str,
        rag_context: str,
        memory_context: str,
        plan: dict,
        observations: list[str],
    ) -> list[SystemMessage | HumanMessage]:
        return [
            SystemMessage(
                content=(
                    "你是“西安旅游助手”，一个面向西安旅行场景的中文大模型应用。"
                    "你必须基于 RAG 上下文、工具观测和历史记录回答，不要编造实时票价、开闭馆时间、演出时间。"
                    "用户问具体景点时，用简洁自然的中文回答：先用 1-2 句话介绍景点，再给看点，最后给半日或一日行程。"
                    "用户问泛化问题时，优先推荐兵马俑、华清宫、大雁塔、城墙、陕西历史博物馆、钟楼、鼓楼、回民街等高价值线路。"
                    "如果未命中景点，说明没有精准匹配，并给出可以继续询问的相近推荐。"
                    "如果用户问之前聊过什么，优先参考历史记录。"
                    "回答保持面向游客，不要暴露内部 JSON。"
                )
            ),
            HumanMessage(
                content=(
                    f"用户问题：{user_query}\n\n"
                    f"历史记录：\n{memory_context or '暂无历史对话。'}\n\n"
                    f"Agent 计划：{json.dumps(plan, ensure_ascii=False)}\n\n"
                    f"工具观测：\n{chr(10).join(observations) if observations else '无'}\n\n"
                    f"RAG 检索上下文：\n{rag_context or '无'}\n\n"
                    "请给出最终回答。"
                )
            ),
        ]

    @staticmethod
    def _parse_json(text: str) -> dict:
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.S)
            if not match:
                return {}
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return {}
