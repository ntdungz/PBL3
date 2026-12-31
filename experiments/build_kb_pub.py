"""Dựng kho RAG mở rộng cho thông số công bố → data/kb_pub/core_leo_kb.jsonl.

2 chòm (66 vệ tinh, Telesat 351) × 5 kịch bản × 4 mức tải × 2 seed × 5 chu kỳ = 400 chu kỳ; bỏ các chu kỳ mà
mọi bộ trọng số ứng viên cho cùng điểm (mạng rỗng hoặc không nghẽn), nên số bản ghi thực tế nhỏ hơn.
Seed 101-102 tách biệt với seed đánh giá (1-3) và seed khảo sát K (11-13). Vệ tinh hỏng khác với kịch bản bóc tách.

    .venv/bin/python -m experiments.build_kb_pub [--workers 12]
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")            # trước khi import numpy
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import time
from collections import Counter

from experiments.build_kb import SCENARIO_OVERRIDES, build_kb_entries
from sim.config import ROOT, deep_merge, load_config

LOADS, SEEDS = [1.0, 2.0, 3.0, 4.0], [101, 102]
HOT = {"weight": 4, "t_start": 60, "t_end": 480}


def scenarios(failures: list[dict]) -> dict[str, dict]:
    return {
        "hotspot_asia": {},
        "hotspot_atlantic": SCENARIO_OVERRIDES["hotspot_atlantic"],
        "hotspot_both": {"traffic": {"hotspots": [{"city": c, **HOT} for c in
                                                  ("Tokyo", "Shanghai", "New-York-Newark", "London")]}},
        "uniform": {"traffic": {"hotspots": []}},
        "node_failure": {"failures": failures},
    }


# chòm → (cấu hình, sự cố hỏng vệ tinh)
CONSTELLATIONS = {
    "sat66": ("pub_kb66", SCENARIO_OVERRIDES["node_failure"]["failures"]),
    "telesat351": ("pub_telesat", [{"t": 120, "type": "node", "ids": [5, 110, 215]},
                                   {"t": 200, "type": "node", "ids": list(range(20, 351, 30))}]),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    entries: list[dict] = []
    for name, (conf, failures) in CONSTELLATIONS.items():
        t0 = time.perf_counter()
        cfg = deep_merge(load_config(ROOT / "configs" / "experiments" / f"{conf}.yaml"),
                         {"sim": {"duration_s": 300}, "ga": {"time_limit_s": None}})
        got = build_kb_entries(cfg, LOADS, SEEDS, workers=a.workers, scenarios=scenarios(failures), drop_ties=True)
        for e in got:
            e["meta"]["constellation"] = name
        entries += got
        print(f"{name}: {len(got)} bản ghi, {(time.perf_counter() - t0) / 60:.1f} phút", flush=True)
    for i, e in enumerate(entries, 1):
        e["id"] = f"kb-{i:04d}"
    out = ROOT / "data" / "kb_pub" / "core_leo_kb.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")
    print(f"Đã ghi {len(entries)} bản ghi vào {out}; bộ trọng số tốt nhất: {Counter(e['meta']['policy'] for e in entries)}")


if __name__ == "__main__":
    main()
