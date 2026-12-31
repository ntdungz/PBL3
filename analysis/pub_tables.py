"""Bảng kết quả cho thí nghiệm thông số công bố (đầu ra của experiments.sweep configs/experiments/pub_eval.yaml).

    .venv/bin/python -m analysis.pub_tables results/pub_eval [--md]

Ghi <exp>/runs.csv và in bảng mean ± std, so sánh ghép cặp theo (tải, seed), model LLM.
score = mất gói (%) + vi phạm QoS (% luồng), như (16a) của báo cáo; thấp hơn là tốt hơn.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["Min-delay", "DQ-Dijkstra", "GA-W:default", "GA-KNN", "GA-LLM-RAG"]


def load(exp: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(exp.glob("*/*/load*_seed*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        s, a, sv = d["spec"], d["summary"]["all"], d["summary"]["per_service"]
        infos = [h.get("info") or {} for h in d["history"]]
        rows.append({
            "scenario": s["scenario"], "method": s["method"], "load": int(s["load"]), "seed": s["seed"],
            "loss": a["loss_rate"] * 100, "qos": a["qos_violation_rate"] * 100, "delay": a["delay_ms"],
            "tput_gbps": a["throughput_mbps"] / 1000, "hops": a["avg_hops"],
            "qos_bw": sv["bandwidth_sensitive"]["qos_violation_rate"] * 100,
            "qos_ds": sv["delay_sensitive"]["qos_violation_rate"] * 100,
            "failed": max(d["slot_log"]["n_failed_nodes"]),
            "timed_out": (d.get("ga") or {}).get("n_timed_out", 0),
            "fallback": sum(bool(i.get("fallback")) for i in infos), "wall_s": d["wall_s"],
        })
    df = pd.DataFrame(rows)
    df["score"] = df.loss + df.qos
    return df


def paired(df: pd.DataFrame, a: str, b: str) -> dict:
    w = df.pivot_table(index=["load", "seed"], columns="method", values="score")
    x = (w[a] - w[b]).dropna()
    return {"n": len(x), "diff": x.mean(), "se": x.std(ddof=1) / np.sqrt(len(x)), "wins": int((x < -1e-9).sum()),
            "ties": int((x.abs() <= 1e-9).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("exp", type=Path)
    a = ap.parse_args()
    df = load(a.exp)
    df.to_csv(a.exp / "runs.csv", index=False)
    for sc, g in df.groupby("scenario"):
        print(f"\n### {sc}: {len(g)} lần chạy")
        print("| κ | Phương pháp | Mất gói (%) | Vi phạm QoS (%) | Tổng | Trễ (ms) | Thông lượng (Gbps) | Số chặng | n |")
        print("|---|---|---|---|---|---|---|---|---|")
        for (l, m), x in sorted(g.groupby(["load", "method"]), key=lambda t: (t[0][0], ORDER.index(t[0][1]))):
            f = lambda c, k=2: f"{x[c].mean():.{k}f} ± {x[c].std(ddof=1):.{k}f}"
            print(f"| {l} | {m} | {f('loss')} | {f('qos')} | {x.score.mean():.2f} | {f('delay', 1)} | "
                  f"{x.tput_gbps.mean():.0f} | {x.hops.mean():.2f} | {len(x)} |")
        for lo, gg in [("mọi tải", g)] + [(f"κ={l}", z) for l, z in g.groupby("load")]:
            for ref in ORDER[:-1]:
                try:
                    r = paired(gg, "GA-LLM-RAG", ref)
                except KeyError:
                    continue
                print(f"- {lo}: GA-LLM-RAG − {ref} = {r['diff']:+.3f} ± {r['se']:.3f} "
                      f"(tốt hơn {r['wins']}/{r['n']}, bằng {r['ties']})")
        print(f"- số nút hỏng lớn nhất {g.failed.max()}; GA hết giờ {g.timed_out.sum()}; LLM fallback {g.fallback.sum()}; vi phạm trễ lớn nhất "
              f"{g.qos_ds.max():.2f}%")


if __name__ == "__main__":
    main()
