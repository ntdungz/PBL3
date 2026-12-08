"""Phép thử oracle ưu tiên: so các biến thể ưu tiên với baseline theo cặp seed.

    .venv/bin/python -m analysis.priority results/prio_none results/prio_crit10 results/prio_ds5

Biến thể đầu tiên là baseline. Với mỗi tải: QoS của nhóm luồng khẩn cấp (10%, cùng tập ở mọi
biến thể), nhóm còn lại, lớp delay_sensitive, và toàn mạng; hiệu so với baseline (điểm %) kèm t cặp.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.plots import iter_runs

METRICS = [  # (cột, nhãn)
    ("crit_qos", "khẩn cấp: vi phạm QoS"), ("crit_loss", "khẩn cấp: mất gói"),
    ("oth_qos", "còn lại: vi phạm QoS"), ("oth_loss", "còn lại: mất gói"),
    ("ds_qos", "delay_sensitive: vi phạm QoS"), ("bw_qos", "bandwidth_sensitive: vi phạm QoS"),
    ("all_qos", "toàn mạng: vi phạm QoS"), ("all_loss", "toàn mạng: mất gói"),
]


def load(exp_dir: str | Path, method: str = "GA-Fixed") -> pd.DataFrame:
    rows = []
    for _, d in iter_runs(Path(exp_dir)):
        sp, s, c = d["spec"], d["summary"], d.get("critical") or {}
        if sp["method"] != method:
            continue
        rows.append({
            "scenario": sp["scenario"], "load": sp["load"], "seed": sp["seed"],
            "crit_qos": (c.get("critical") or {}).get("qos_violation_rate"),
            "crit_loss": (c.get("critical") or {}).get("loss_rate"),
            "oth_qos": (c.get("others") or {}).get("qos_violation_rate"),
            "oth_loss": (c.get("others") or {}).get("loss_rate"),
            "ds_qos": s["per_service"]["delay_sensitive"]["qos_violation_rate"],
            "bw_qos": s["per_service"]["bandwidth_sensitive"]["qos_violation_rate"],
            "all_qos": s["all"]["qos_violation_rate"], "all_loss": s["all"]["loss_rate"],
        })
    return pd.DataFrame(rows)


def compare(base: pd.DataFrame, var: pd.DataFrame) -> pd.DataFrame:
    """Hiệu var − base theo cặp (scenario, load, seed), đơn vị điểm %."""
    key = ["scenario", "load", "seed"]
    m = base.merge(var, on=key, suffixes=("_b", "_v"))
    out = []
    for (sc, load), g in m.groupby(["scenario", "load"]):
        row = {"scenario": sc, "load": load, "n": len(g)}
        for col, _ in METRICS:
            d = (g[f"{col}_v"] - g[f"{col}_b"]) * 100
            sd = d.std(ddof=1)
            row[f"{col}_base"] = g[f"{col}_b"].mean() * 100
            row[f"{col}_var"] = g[f"{col}_v"].mean() * 100
            row[f"{col}_t"] = float(d.mean() / (sd / np.sqrt(len(d)))) if len(d) > 1 and sd > 0 else float("nan")
        out.append(row)
    return pd.DataFrame(out)


def to_markdown(c: pd.DataFrame, name: str) -> str:
    lines = [f"### {name} so với baseline (điểm %, baseline → biến thể, t cặp)", "",
             "| tải | " + " | ".join(lbl for _, lbl in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for r in c.itertuples():
        cells = [f"{getattr(r, col + '_base'):.1f} → {getattr(r, col + '_var'):.1f} "
                 f"(t={getattr(r, col + '_t'):.1f})" for col, _ in METRICS]
        lines.append(f"| {r.load:g} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dirs", nargs="+", help="baseline trước, rồi các biến thể")
    ap.add_argument("--method", default="GA-Fixed")
    a = ap.parse_args()
    base = load(a.exp_dirs[0], a.method)
    for e in a.exp_dirs[1:]:
        c = compare(base, load(e, a.method))
        c.to_csv(Path(e) / "priority_vs_base.csv", index=False)
        print(to_markdown(c, Path(e).name))
        print()


if __name__ == "__main__":
    main()
