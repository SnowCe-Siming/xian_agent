"""Attraction catalog and itinerary helpers."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config import DATA_DIR


DISTRICT_HINTS = [
    "临潼区",
    "雁塔区",
    "碑林区",
    "未央区",
    "莲湖区",
    "新城区",
    "灞桥区",
    "长安区",
    "鄠邑区",
    "周至县",
    "蓝田县",
    "高陵区",
    "阎良区",
    "曲江新区",
    "浐灞生态区",
    "国际港务区",
    "经开区",
    "高新区",
    "西咸新区",
    "市中心",
]


@dataclass(frozen=True)
class Attraction:
    id: str
    name: str
    level: str
    address: str
    district: str
    source: str
    recommended: bool
    aliases: list[str]
    tags: list[str]
    duration_hours: float
    summary: str
    highlights: list[str]
    nearby: list[str]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Attraction":
        name = str(raw["name"])
        level = str(raw.get("level", "未评级"))
        address = str(raw.get("address", "西安市"))
        district = str(raw.get("district") or _infer_district(address) or "西安市")
        tags = [str(tag) for tag in raw.get("tags", [])]
        aliases = [str(alias) for alias in raw.get("aliases", [])]
        summary = str(raw.get("summary") or _default_summary(name, level, district, tags))
        highlights = [str(item) for item in raw.get("highlights", [])] or _default_highlights(tags)
        nearby = [str(item) for item in raw.get("nearby", [])]
        return cls(
            id=str(raw["id"]),
            name=name,
            level=level,
            address=address,
            district=district,
            source=str(raw.get("source", "local")),
            recommended=bool(raw.get("recommended", False)),
            aliases=aliases,
            tags=tags,
            duration_hours=float(raw.get("duration_hours", 2.0)),
            summary=summary,
            highlights=highlights,
            nearby=nearby,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def searchable_text(self) -> str:
        return " ".join([self.name, *self.aliases, self.level, self.district, self.address, *self.tags])

    def to_rag_chunk(self) -> str:
        return (
            f"景点：{self.name}\n"
            f"等级：{self.level}\n"
            f"区域：{self.district}\n"
            f"地址：{self.address}\n"
            f"标签：{'、'.join(self.tags) if self.tags else '综合景区'}\n"
            f"简介：{self.summary}\n"
            f"看点：{'、'.join(self.highlights)}\n"
            f"建议游玩时长：约 {self.duration_hours:g} 小时\n"
            f"附近可串联：{'、'.join(self.nearby) if self.nearby else '可按用户时间与交通偏好安排'}"
        )


class AttractionCatalog:
    def __init__(self, attractions: list[Attraction]) -> None:
        self.attractions = attractions

    @classmethod
    def load(cls, path: Path | None = None) -> "AttractionCatalog":
        raw_items = json.loads((path or DATA_DIR / "attractions.json").read_text(encoding="utf-8"))
        return cls([Attraction.from_dict(item) for item in raw_items])

    def all(self) -> list[Attraction]:
        return self.attractions

    def recommendations(self, limit: int = 8) -> list[Attraction]:
        recommended = [item for item in self.attractions if item.recommended]
        return recommended[:limit]

    def search(self, keyword: str = "", level: str = "", district: str = "") -> list[Attraction]:
        keyword = _normalize(keyword)
        level = level.strip()
        district = district.strip()
        results: list[Attraction] = []
        for item in self.attractions:
            if level and item.level != level:
                continue
            if district and item.district != district:
                continue
            if keyword and keyword not in _normalize(item.searchable_text()):
                continue
            results.append(item)
        return results

    def find_by_text(self, text: str, limit: int = 5) -> list[Attraction]:
        normalized = _normalize(text)
        scored: list[tuple[int, Attraction]] = []
        for item in self.attractions:
            names = [item.name, *item.aliases]
            score = 0
            for name in names:
                normalized_name = _normalize(name)
                if normalized_name and normalized_name in normalized:
                    score = max(score, 100 + len(normalized_name))
                elif normalized_name and _soft_contains(normalized, normalized_name):
                    score = max(score, 50 + len(normalized_name))
            if score:
                scored.append((score, item))
        return [item for _, item in sorted(scored, key=lambda pair: pair[0], reverse=True)[:limit]]

    def get_by_name(self, name: str) -> Attraction | None:
        matches = self.find_by_text(name, limit=1)
        return matches[0] if matches else None

    def levels(self) -> list[str]:
        order = {"AAAAA": 0, "AAAA": 1, "AAA": 2, "AA": 3, "城市地标": 4, "城市街区": 5}
        return sorted({item.level for item in self.attractions}, key=lambda value: order.get(value, 99))

    def districts(self) -> list[str]:
        return sorted({item.district for item in self.attractions})

    def as_context(self, items: list[Attraction]) -> str:
        return "\n\n".join(item.to_rag_chunk() for item in items)

    def plan_itinerary(self, attraction_name: str, trip_length: str = "一日") -> str:
        attraction = self.get_by_name(attraction_name) or self.attractions[0]
        nearby = [self.get_by_name(name) for name in attraction.nearby]
        nearby = [item for item in nearby if item is not None]
        if "半" in trip_length or attraction.duration_hours <= 2:
            return self._half_day_plan(attraction, nearby)
        return self._one_day_plan(attraction, nearby)

    def _half_day_plan(self, attraction: Attraction, nearby: list[Attraction]) -> str:
        next_stop = nearby[0].name if nearby else "附近街区或餐饮点"
        return (
            f"半日路线：先游览{attraction.name}，重点看{_join(attraction.highlights)}；"
            f"随后前往{next_stop}补充体验。整体节奏控制在 3 到 4 小时，适合上午或下午单独安排。"
        )

    def _one_day_plan(self, attraction: Attraction, nearby: list[Attraction]) -> str:
        if attraction.district == "临潼区":
            return (
                "一日路线：上午从市区出发到秦始皇帝陵博物院，重点参观兵马俑坑和铜车马；"
                "中午在临潼用餐；下午游览华清宫和骊山区域；傍晚返回市区，晚上可去钟楼、鼓楼或回民街收尾。"
            )
        if "曲江" in attraction.district or attraction.name in {"陕西历史博物馆", "西安大雁塔·大唐芙蓉园景区"}:
            return (
                "一日路线：上午预约参观陕西历史博物馆；下午去大雁塔和大慈恩寺区域；"
                "傍晚进入大唐芙蓉园或大唐不夜城，夜间看唐风街区和灯光氛围。"
            )
        if attraction.name in {"西安城墙·碑林历史文化景区", "西安钟楼", "西安鼓楼", "回民街"}:
            return (
                "一日路线：上午从南门登西安城墙，步行或骑行体验古城格局；"
                "下午参观碑林或西安博物院；傍晚到钟楼、鼓楼拍夜景，晚餐安排在回民街或附近街区。"
            )
        next_stops = "、".join(item.name for item in nearby[:2]) if nearby else "周边景点或市区夜游点"
        return (
            f"一日路线：上午游览{attraction.name}，重点看{_join(attraction.highlights)}；"
            f"中午就近用餐；下午串联{next_stops}；晚上按住宿位置选择钟鼓楼、回民街或大唐不夜城。"
        )


@lru_cache(maxsize=1)
def get_catalog() -> AttractionCatalog:
    return AttractionCatalog.load()


def _infer_district(address: str) -> str:
    for district in DISTRICT_HINTS:
        if district in address:
            return district
    return ""


def _default_summary(name: str, level: str, district: str, tags: list[str]) -> str:
    tag_text = "、".join(tags[:3]) if tags else "综合旅游"
    return f"{name}位于{district}，是西安{level}级别或特色旅游资源，适合关注{tag_text}的游客纳入行程。"


def _default_highlights(tags: list[str]) -> list[str]:
    if not tags:
        return ["景区核心游览区", "本地文化体验"]
    return [f"{tag}体验" for tag in tags[:3]]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


def _soft_contains(text: str, target: str) -> bool:
    if len(target) < 3:
        return False
    important = target.replace("西安", "").replace("景区", "").replace("旅游", "")
    return len(important) >= 2 and important in text


def _join(items: list[str]) -> str:
    return "、".join(items) if items else "核心看点"
