"""Phân tích và vẽ khảo sát K (đầu ra của experiments.k_sweep).

    .venv/bin/python -m analysis.plot_k_sweep results/k_sweep

Ghi:
    <exp>/runs.csv         một dòng mỗi lần chạy
    <exp>/summary.csv      mean, std theo (thiết lập, tải, K)
    <exp>/decision.md      K được chọn theo luật 1-SE và so sánh ghép cặp với K = 5
    <exp>/k_sweep.{pdf,png}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUES = {2: "#7fb2ee", 3: "#257de0", 4: "#0f3f7a"}        # tải có thứ tự: một sắc, nhạt → đậm
GREEN, ORANGE, GRAY = "#008a6e", "#e0601f", "#8c8c8c"
SETUPS = {("core_leo_telesat", "GA-W:default"): "telesat", ("core_leo_starlink", "GA-W:default"): "starlink",
          ("core_leo_telesat", "GA-LLM-RAG"): "llm"}
NAMES = {"telesat": "Telesat, trọng số cố định", "starlink": "Starlink, trọng số cố định",
         "llm": "Telesat, GA-LLM-RAG"}
K_REF = 5


def load(exp: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(exp.glob("K*/*/*/load*_seed*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        sp, a, t = d["spec"], d["summary"]["all"], d["summary"]["timing"]
        assert d["ga"]["n_timed_out"] == 0, p
        rows.append({"setup": SETUPS[sp["scenario"], sp["method"]], "load": int(sp["load"]), "seed": sp["seed"],
                     "K": d["config"]["candidates"]["k"], "loss": a["loss_rate"] * 100,
                     "qos": a["qos_violation_rate"] * 100, "delay": a["delay_ms"], "hops": a["avg_hops"],
                     "route_s": t["route_mean_s"],
                     "route_epoch_s": t["route_epoch_mean_s"],
                     "fallback": sum(bool(h["info"].get("fallback")) for h in d["history"])})
    df = pd.DataFrame(rows)
    df["score"] = df.loss + df.qos                         # (16a) của báo cáo
    return df


def paired(df: pd.DataFrame, col: str, ref: int) -> pd.DataFrame:
    """Hiệu ghép cặp col(K) − col(ref) trên cùng (tải, seed): mean, SE, số cặp K tốt hơn (thấp hơn)."""
    w = df.pivot_table(index=["load", "seed"], columns="K", values=col).dropna()
    diff = w.sub(w[ref], axis=0)
    n = len(w)
    return pd.DataFrame({"mean": diff.mean(), "se": diff.std(ddof=1) / np.sqrt(n), "wins": (diff < 0).sum(), "n": n})


def decide(df: pd.DataFrame, col: str = "score") -> tuple[int, int]:
    """(K có trung bình thấp nhất, K nhỏ nhất không kém nó quá 1 SE)."""
    best = int(df.groupby("K")[col].mean().idxmin())
    p = paired(df, col, best)
    return best, int(p.index[p["mean"] <= p["se"].fillna(0)].min())


def report(df: pd.DataFrame, timing: pd.DataFrame) -> str:
    out = ["# Khảo sát K", "", "score = mất gói (%) + vi phạm QoS (% luồng), thấp hơn là tốt hơn. "
           "Luật chốt trước: K nhỏ nhất không kém K tốt nhất quá 1 SE ghép cặp.", ""]
    groups = [(NAMES[s] + (", mọi tải" if s == "telesat" else ", tải 3"), df[df.setup == s]) for s in NAMES]
    groups += [(f"{NAMES['telesat']}, tải {l}", df[(df.setup == "telesat") & (df.load == l)]) for l in BLUES]
    for name, g in groups:
        if g.empty:
            continue
        best, pick = decide(g)
        p = paired(g, "score", K_REF)
        m = g.groupby("K")[["loss", "qos", "score", "delay", "hops"]].mean()
        out += [f"## {name}", "", f"Trung bình thấp nhất: K = {best}. **Luật 1-SE chọn K = {pick}.**", "",
                f"| K | mất gói | vi phạm QoS | score | trễ (ms) | số chặng | hiệu score so với K={K_REF} ± SE | K này tốt hơn |",
                "|---|---|---|---|---|---|---|---|"]
        for k, r in m.iterrows():
            q = p.loc[k]
            out.append(f"| {k} | {r.loss:.2f} | {r.qos:.2f} | {r.score:.2f} | {r.delay:.1f} | {r.hops:.2f} | "
                       f"{q['mean']:+.2f} ± {q['se']:.2f} | {int(q.wins)}/{int(q.n)} |")
        out.append("")
    if len(timing):
        out += ["## Thời gian định tuyến (chạy tuần tự, Telesat tải 3)", "", "| K | đầu chu kỳ (s) | TB mỗi lần (s) |", "|---|---|---|"]
        out += [f"| {int(r.K)} | {r.route_epoch_s:.2f} | {r.route_s:.3f} |" for r in timing.sort_values("K").itertuples()]
    return "\n".join(out) + "\n"


def line(ax, g: pd.DataFrame, col: str, color: str, marker: str, label: str) -> None:
    s = g.groupby("K")[col]
    ax.errorbar(s.mean().index, s.mean(), yerr=s.sem(), color=color, marker=marker, ms=5, lw=1.8, capsize=2.5,
                elinewidth=1, label=label)


def plot(df: pd.DataFrame, timing: pd.DataFrame, diag: dict | None, out: Path) -> None:
    plt.rcParams.update({"font.family": ["Liberation Serif", "DejaVu Serif"], "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
                         "legend.frameon": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.4))
    (a, b), (c, d) = axes
    for l, col in BLUES.items():
        g = df[(df.setup == "telesat") & (df.load == l)]
        if len(g):
            line(a, g, "score", col, "os^"[l - 2], f"κ = {l}")
    a.set_title("(a) Telesat, trọng số cố định")
    for s, col, mk in (("starlink", GREEN, "s"), ("llm", ORANGE, "D")):
        g = df[df.setup == s]
        if len(g):
            line(b, g, "score", col, mk, NAMES[s])
    b.set_title("(b) Kiểm tra lại ở κ = 3")
    for ax in (a, b):
        ax.set_ylabel("Mất gói + vi phạm QoS (điểm %)")
        ax.legend(fontsize=9)
    if len(timing):
        t = timing.sort_values("K")
        c.plot(t.K, t.route_epoch_s, color=BLUES[3], marker="o", ms=5, lw=1.8)
    c.set_title("(c) Thời gian định tuyến lại toàn bộ luồng")
    c.set_ylabel("Giây mỗi đầu chu kỳ (Telesat, κ = 3)")
    if diag:
        r = pd.DataFrame(diag["ranks"])
        d.bar(r["rank"], r.new_edge_frac * 100, color=BLUES[3], width=0.7)
        for x, y in zip(r["rank"], r.new_edge_frac * 100):
            d.text(x, y + 1.5, f"{y:.0f}", ha="center", fontsize=8.5)
        d.grid(axis="x", visible=False)
    d.set_title("(d) Phần đường mới mà ứng viên thứ k mang lại")
    d.set_ylabel("Cạnh chưa có ở các ứng viên trước (%)")
    for ax in (a, b, c):
        ax.set_ylim(bottom=0)
        ax.axvline(K_REF, color=GRAY, ls="--", lw=1, zorder=0)
        ax.set_xlabel("Số đường ứng viên K")
    d.set_xlabel("Thứ tự ứng viên k")
    for ax in axes.flat:
        ax.set_xticks(range(1, 11))
        ax.title.set_fontsize(10.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"k_sweep.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    exp = Path(ap.parse_args().exp_dir)
    df = load(exp)
    tdir = exp.with_name(exp.name + "_timing")
    timing = load(tdir) if tdir.exists() else pd.DataFrame()
    dfile = exp / "diag.json"
    diag = json.loads(dfile.read_text(encoding="utf-8")) if dfile.exists() else None
    df.to_csv(exp / "runs.csv", index=False)
    g = df.groupby(["setup", "load", "K"])[["loss", "qos", "score", "delay", "hops"]]
    g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).reset_index().to_csv(exp / "summary.csv", index=False)
    txt = report(df, timing)
    (exp / "decision.md").write_text(txt, encoding="utf-8")
    plot(df, timing, diag, exp)
    print(txt, f"\n{len(df)} lần chạy, {int(df.fallback.sum())} lần LLM fallback → {exp}")


if __name__ == "__main__":
    main()
