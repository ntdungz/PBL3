"""Kịch bản sự cố: tắt nút hoặc liên kết tại thời điểm t theo `failures` trong config.

Mỗi phần tử:
    {t: 300, type: node, id: 12}                   # một vệ tinh (int) hoặc trạm ("gs:Tokyo" / "Tokyo")
    {t: 360, type: node, ids: [4, 10, 16]}         # nhiều nút cùng lúc (giai đoạn II kiểu CORE-LEO)
    {t: 200, type: link, id: [3, 4]}               # một liên kết (hai đầu; int = vệ tinh)
    {t: 200, type: link, ids: [[3, 4], [5, 16]]}
    tùy chọn `until: 450` để hồi phục; không có thì hỏng tới hết lần chạy.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.types import gs_node, sat_node


def _node_name(x: int | str) -> str:
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return sat_node(int(x))
    s = str(x)
    if s.startswith("sat:") or s.startswith("gs:"):
        return s
    if s.isdigit():
        return sat_node(int(s))
    return gs_node(s)


@dataclass(frozen=True)
class FailureEvent:
    t: float
    kind: str                                  # "node" | "link"
    nodes: tuple[str, ...] = ()
    links: tuple[frozenset[str], ...] = ()
    until: float | None = None

    def active(self, t: float) -> bool:
        return self.t <= t and (self.until is None or t < self.until)


def parse_failures(items: list[dict] | None) -> list[FailureEvent]:
    events: list[FailureEvent] = []
    for it in items or []:
        kind = it.get("type")
        targets = it["ids"] if "ids" in it else [it["id"]]
        until = it.get("until")
        until = None if until is None else float(until)
        if kind == "node":
            events.append(FailureEvent(float(it["t"]), "node",
                                       nodes=tuple(_node_name(x) for x in targets), until=until))
        elif kind == "link":
            links = []
            for pair in targets:
                if len(pair) != 2:
                    raise ValueError(f"Liên kết hỏng cần đúng 2 đầu: {pair}")
                links.append(frozenset((_node_name(pair[0]), _node_name(pair[1]))))
            events.append(FailureEvent(float(it["t"]), "link", links=tuple(links), until=until))
        else:
            raise ValueError(f"Loại sự cố không hợp lệ: {kind!r} (node | link)")
    return events


class FailureSchedule:
    """Tra tập nút/liên kết hỏng tại thời điểm t."""

    def __init__(self, cfg_or_items: dict | list | None) -> None:
        items = cfg_or_items.get("failures") if isinstance(cfg_or_items, dict) else cfg_or_items
        self.events = parse_failures(items)

    def state_at(self, t: float) -> tuple[set[str], set[frozenset[str]]]:
        nodes: set[str] = set()
        links: set[frozenset[str]] = set()
        for ev in self.events:
            if ev.active(t):
                nodes.update(ev.nodes)
                links.update(ev.links)
        return nodes, links

    def __bool__(self) -> bool:
        return bool(self.events)
