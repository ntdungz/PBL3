"""Bước 4: khoảng trống oracle của lưới trọng số cố định.

    .venv/bin/python -m analysis.sensitivity results/sens_p100 [results/sens_p30 ...]

Điểm tổng hợp (càng thấp càng tốt):  score = loss_rate + qos_violation_rate  (cả hai là tỉ lệ 0–1).
Với mỗi (kịch bản, tải):
    default        score TB qua seed của GA-W:default (= GA-Fixed)
    best_set/best  bộ có score TB nhỏ nhất (oracle chọn MỘT bộ cho cả lần chạy, biết trước kết quả)
    gap            default − best (tuyệt đối, điểm %) và gap/default (tương đối)
    paired_t       gap TB / (std của hiệu theo cặp seed / √n): >≈ 2–3 mới đáng tin
    spread_sets    độ lệch chuẩn giữa score TB của các bộ
    noise_seed     độ lệch chuẩn theo seed (TB qua các bộ)
Lưu ý: chọn bộ tốt nhất trên chính các seed dùng để đo nên gap bị thổi phồng (winner's curse);
đây là giới hạn TRÊN.
Ghi <exp>/oracle.csv và in bảng markdown.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.plots import load_runs
from experiments.methods import GRID_PREFIX

DEFAULT = GRID_PREFIX + "default"


def add_score(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["score"] = df["loss_rate"] + df["qos_violation_rate"]
    return df


def oracle_table(df: pd.DataFrame) -> pd.DataFrame:
    df = add_score(df[df.method.str.startswith(GRID_PREFIX)])
    rows = []
    for (sc, load), g in df.groupby(["scenario", "load"]):
        piv = g.pivot_table(index="seed", columns="method", values="score")
        loss = g.pivot_table(index="seed", columns="method", values="loss_rate")
        qos = g.pivot_table(index="seed", columns="method", values="qos_violation_rate")
        if DEFAULT not in piv:
            continue
        means = piv.mean()
        best = means.idxmin()
        diff = piv[DEFAULT] - piv[best]
        n = diff.notna().sum()
        sd = diff.std(ddof=1)
        worst = means.idxmax()
        rows.append({
            "scenario": sc, "load": load, "n_sets": piv.shape[1], "n_seeds": int(n),
            "default_score": means[DEFAULT], "best_set": best.removeprefix(GRID_PREFIX),
            "best_score": means[best], "worst_set": worst.removeprefix(GRID_PREFIX),
            "worst_score": means[worst],
            "gap_abs": means[DEFAULT] - means[best],
            "gap_rel": (means[DEFAULT] - means[best]) / means[DEFAULT] if means[DEFAULT] > 0 else 0.0,
            "paired_t": float(diff.mean() / (sd / np.sqrt(n))) if n > 1 and sd > 0 else float("nan"),
            "spread_sets": float(means.std(ddof=1)),
            "noise_seed": float(piv.std(ddof=1).mean()),
            "default_loss": loss[DEFAULT].mean(), "best_loss": loss[best].mean(),
            "default_qos": qos[DEFAULT].mean(), "best_qos": qos[best].mean(),
            "rank_default": int((means < means[DEFAULT]).sum()) + 1,
        })
    return pd.DataFrame(rows)


def to_markdown(t: pd.DataFrame, title: str) -> str:
    lines = [f"### {title}", "",
             "| kịch bản | tải | default | best (bộ) | gap | gap % | t cặp | spread bộ | nhiễu seed | hạng default |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        lines.append(f"| {r.scenario} | {r.load:g} | {r.default_score*100:.2f} | {r.best_score*100:.2f} "
                     f"({r.best_set}) | {r.gap_abs*100:.2f} | {r.gap_rel*100:.0f}% | {r.paired_t:.1f} | "
                     f"{r.spread_sets*100:.2f} | {r.noise_seed*100:.2f} | {r.rank_default}/{r.n_sets} |")
    lines.append("")
    lines.append("score = mất gói + vi phạm QoS, đơn vị điểm %; gap = default − best.")
    return "\n".join(lines)


def set_means(df: pd.DataFrame) -> pd.DataFrame:
    """score TB theo (kịch bản, tải) × bộ trọng số (để xem toàn cảnh)."""
    df = add_score(df[df.method.str.startswith(GRID_PREFIX)])
    t = df.pivot_table(index=["scenario", "load"], columns="method", values="score") * 100
    t.columns = [c.removeprefix(GRID_PREFIX) for c in t.columns]
    return t.round(2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dirs", nargs="+")
    a = ap.parse_args()
    for e in a.exp_dirs:
        df = load_runs(e)
        if df.empty:
            print(f"(không có kết quả trong {e})")
            continue
        t = oracle_table(df)
        t.to_csv(Path(e) / "oracle.csv", index=False)
        sm = set_means(df)
        sm.to_csv(Path(e) / "set_scores.csv")
        print(to_markdown(t, Path(e).name))
        print()
        print(sm.to_string())
        print()


if __name__ == "__main__":
    main()
