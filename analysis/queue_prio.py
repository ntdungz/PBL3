"""Phân tích thí nghiệm hàng đợi ưu tiên (configs/experiments/prio_q.yaml).

    .venv/bin/python -m analysis.queue_prio results/prio_q [--fig-dir docs/figures/priority]

Câu hỏi:
  Q1  Static-Prio − FIFO: delay_sensitive (QoS, mất gói, trễ) được bao nhiêu, best_effort mất bao nhiêu.
  Q2a Oracle-Crit − Static-Prio trên nhóm 10% luồng khẩn cấp: giá trị của intent biết luồng nào khẩn cấp.
  Q2b Best-Static − Static-Prio (điểm = mất gói + vi phạm QoS toàn mạng): giá trị của việc chọn bản đồ
      dịch vụ → lớp theo tình huống. Chọn trong mẫu (lạc quan) và leave-one-seed-out (công bằng).
  Q3  Wrong-Prio − FIFO / − Static-Prio: thiệt hại khi chọn sai.
Hiệu tính theo cặp seed (cùng luồng, cùng sự cố); t = mean/(sd/√n) của hiệu cặp.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.plots import PALETTE, SCENARIO_ORDER, iter_runs  # noqa: E402
from experiments.methods import split_method  # noqa: E402

KEY = ["scenario", "base", "load"]
STATIC_SET = ["FIFO", "Static-Prio", "Wrong-Prio", "Map:021", "Map:102", "Map:001", "Map:011"]
MODE_ORDER = ["FIFO", "Static-Prio", "Oracle-Crit", "Wrong-Prio", "Best-Static"]
MODE_COLOR = {m: PALETTE[i] for i, m in enumerate(MODE_ORDER)}
MODE_MARK = dict(zip(MODE_ORDER, ["o", "s", "^", "v", "D"]))


def _scenarios(col) -> list[str]:
    """Kịch bản theo thứ tự chuẩn, kịch bản lạ (vd. telesat) xếp sau theo tên."""
    v = set(col)
    return [x for x in SCENARIO_ORDER if x in v] + sorted(v - set(SCENARIO_ORDER))


def run_row(d: dict) -> dict:
    sp, s = d["spec"], d["summary"]
    base, mode = split_method(sp["method"])
    ps, c = s["per_service"], d.get("critical") or {}
    a = s["all"]
    row = {"scenario": sp["scenario"], "base": base, "mode": mode or "FIFO", "load": sp["load"],
           "seed": sp["seed"], "all_loss": a["loss_rate"], "all_qos": a["qos_violation_rate"],
           "all_delay": a["delay_ms"], "all_thr": a["throughput_mbps"], "wall_s": d.get("wall_s")}
    row["score"] = row["all_loss"] + row["all_qos"]
    for svc, ab in (("delay_sensitive", "ds"), ("bandwidth_sensitive", "bw"), ("best_effort", "be")):
        row |= {f"{ab}_loss": ps[svc]["loss_rate"], f"{ab}_qos": ps[svc]["qos_violation_rate"],
                f"{ab}_delay": ps[svc]["delay_ms"], f"{ab}_thr": ps[svc]["throughput_mbps"]}
    # điểm cân bằng: mất gói TB của 3 dịch vụ (mỗi dịch vụ ngang nhau) + vi phạm QoS. Cần vì DS chỉ có
    # ràng buộc trễ: rơi gói DS lúc nghẽn làm DS "đạt QoS" hơn mà `score` (mất gói theo Mb) gần như không phạt.
    row["score_eq"] = row["all_qos"] + (row["ds_loss"] + row["bw_loss"] + row["be_loss"]) / 3
    for grp, ab in (("critical", "crit"), ("others", "oth")):
        g = c.get(grp) or {}
        row |= {f"{ab}_loss": g.get("loss_rate"), f"{ab}_qos": g.get("qos_violation_rate"),
                f"{ab}_delay": g.get("delay_ms")}
    return row


def load_runs(exp_dir: str | Path) -> pd.DataFrame:
    return pd.DataFrame([run_row(d) for _, d in iter_runs(Path(exp_dir))])


def paired(df: pd.DataFrame, var: str, ref: str, cols: list[str]) -> pd.DataFrame:
    """Hiệu var − ref theo cặp seed cho mỗi (scenario, base, load): mean ref, mean var, Δ, t."""
    a = df[df["mode"] == ref].set_index(KEY + ["seed"])[cols]
    b = df[df["mode"] == var].set_index(KEY + ["seed"])[cols]
    j = a.add_suffix("_r").join(b.add_suffix("_v"), how="inner")
    out = []
    for k, g in j.groupby(level=KEY):
        row = dict(zip(KEY, k)) | {"n": len(g)}
        for c in cols:
            d = (g[f"{c}_v"] - g[f"{c}_r"]).astype(float)
            sd = d.std(ddof=1)
            row |= {f"{c}_ref": g[f"{c}_r"].mean(), f"{c}_var": g[f"{c}_v"].mean(), f"{c}_d": d.mean(),
                    f"{c}_t": float(d.mean() / (sd / np.sqrt(len(d)))) if len(d) > 1 and sd > 0 else np.nan}
        out.append(row)
    return pd.DataFrame(out)


def best_static(df: pd.DataFrame, metric: str = "score", name: str = "Best-Static") -> pd.DataFrame:
    """Thêm hàng mode="Best-Static" (chọn hậu nghiệm trong mẫu) và "Best-Static-LOSO".

    Trong mẫu: bản đồ có `metric` TB thấp nhất trên mọi seed của ô (scenario, base, load).
    LOSO: với mỗi seed s, chọn bản đồ tốt nhất trên các seed còn lại rồi lấy kết quả ở seed s
    (ước lượng không lạc quan của "biết trước bản đồ tốt nhất cho tình huống")."""
    st = df[df["mode"].isin(STATIC_SET)]
    rows, picks = [], []
    for k, g in st.groupby(KEY):
        means = g.groupby("mode")[metric].mean()
        best = means.idxmin()
        picks.append(dict(zip(KEY, k)) | {"best": best, "best_score": means[best],
                                          "static_score": means.get("Static-Prio", np.nan),
                                          "fifo_score": means.get("FIFO", np.nan)})
        rows.append(g[g["mode"] == best].assign(mode=name, picked=best))
        for s in (g.seed.unique() if g.seed.nunique() > 1 else []):
            m2 = g[g.seed != s].groupby("mode")[metric].mean().idxmin()
            rows.append(g[(g["mode"] == m2) & (g.seed == s)].assign(mode=f"{name}-LOSO", picked=m2))
    return pd.concat([df] + rows, ignore_index=True), pd.DataFrame(picks)


def _fmt(r, c, k=100, nd=1) -> str:
    return (f"{r[c + '_ref'] * k:.{nd}f} → {r[c + '_var'] * k:.{nd}f} "
            f"({r[c + '_d'] * k:+.{nd}f}, t={r[c + '_t']:.1f})")


def table(p: pd.DataFrame, cols: list[tuple[str, str, float, int]], title: str) -> str:
    lines = [f"#### {title}", "", "| kịch bản | phương pháp | tải | " + " | ".join(l for _, l, _, _ in cols) + " |",
             "|---|---|---|" + "---|" * len(cols)]
    if p.empty:
        return "\n".join(lines + ["(không đủ dữ liệu)"]) + "\n"
    p = p.assign(_o=p.scenario.map({s: i for i, s in enumerate(SCENARIO_ORDER)})).sort_values(["_o", "base", "load"])
    for _, r in p.iterrows():
        lines.append(f"| {r.scenario} | {r.base} | {r.load:g} | "
                     + " | ".join(_fmt(r, c, k, nd) for c, _, k, nd in cols) + " |")
    return "\n".join(lines) + "\n"


Q1_COLS = [("score_eq", "điểm cân bằng", 100, 2), ("ds_qos", "DS vi phạm QoS (%)", 100, 1), ("ds_loss", "DS mất gói (%)", 100, 2),
           ("ds_delay", "DS trễ (ms)", 1, 1), ("bw_qos", "BW vi phạm QoS (%)", 100, 1),
           ("be_loss", "BE mất gói (%)", 100, 2), ("be_thr", "BE thông lượng (Mbps)", 1, 1),
           ("score", "điểm toàn mạng", 100, 2)]
Q2A_COLS = [("crit_qos", "khẩn cấp: vi phạm QoS (%)", 100, 1), ("crit_loss", "khẩn cấp: mất gói (%)", 100, 2),
            ("crit_delay", "khẩn cấp: trễ (ms)", 1, 1), ("oth_qos", "còn lại: vi phạm QoS (%)", 100, 1),
            ("score", "điểm toàn mạng", 100, 2)]
Q2B_COLS = [("score", "điểm toàn mạng", 100, 2), ("score_eq", "điểm cân bằng", 100, 2), ("all_qos", "vi phạm QoS (%)", 100, 1),
            ("all_loss", "mất gói (%)", 100, 2), ("ds_qos", "DS vi phạm QoS (%)", 100, 1)]
Q3_COLS = [("ds_qos", "DS vi phạm QoS (%)", 100, 1), ("ds_loss", "DS mất gói (%)", 100, 2),
           ("all_qos", "vi phạm QoS (%)", 100, 1), ("score", "điểm toàn mạng", 100, 2),
           ("score_eq", "điểm cân bằng", 100, 2)]


def report(df: pd.DataFrame) -> tuple[str, dict[str, pd.DataFrame]]:
    df2, picks = best_static(df)
    df3, picks_eq = best_static(df, "score_eq", "Best-Static-Eq")
    df2 = pd.concat([df2, df3[df3["mode"].str.startswith("Best-Static-Eq")]], ignore_index=True)
    cols = sorted({c for cs in (Q1_COLS, Q2A_COLS, Q2B_COLS, Q3_COLS) for c, *_ in cs})
    res = {
        "q1_static_vs_fifo": paired(df2, "Static-Prio", "FIFO", cols),
        "q2a_oracle_vs_static": paired(df2, "Oracle-Crit", "Static-Prio", cols),
        "q2a_oracle_vs_fifo": paired(df2, "Oracle-Crit", "FIFO", cols),
        "q2b_best_vs_static": paired(df2, "Best-Static", "Static-Prio", cols),
        "q2b_loso_vs_static": paired(df2, "Best-Static-LOSO", "Static-Prio", cols),
        "q2b_eq_loso_vs_static": paired(df2, "Best-Static-Eq-LOSO", "Static-Prio", cols),
        "q3_wrong_vs_fifo": paired(df2, "Wrong-Prio", "FIFO", cols),
        "q3_wrong_vs_static": paired(df2, "Wrong-Prio", "Static-Prio", cols),
        "best_picks": picks,
        "best_picks_eq": picks_eq,
    }
    md = ["# Hàng đợi ưu tiên — bảng chi tiết (ref → biến thể (Δ, t cặp 5 seed); % = điểm %)", "",
          "Điểm = mất gói + tỉ lệ luồng vi phạm QoS (toàn mạng), như Phần 1.", ""]
    md.append(table(res["q1_static_vs_fifo"], Q1_COLS, "Q1. Static-Prio so với FIFO"))
    md.append(table(res["q2a_oracle_vs_static"], Q2A_COLS, "Q2a. Oracle-Crit so với Static-Prio"))
    md.append(table(res["q2a_oracle_vs_fifo"], Q2A_COLS, "Q2a'. Oracle-Crit so với FIFO"))
    md.append(table(res["q2b_best_vs_static"], Q2B_COLS, "Q2b. Best-Static (trong mẫu, lạc quan) so với Static-Prio"))
    md.append(table(res["q2b_loso_vs_static"], Q2B_COLS, "Q2b'. Best-Static leave-one-seed-out so với Static-Prio"))
    md.append(table(res["q2b_eq_loso_vs_static"], Q2B_COLS, "Q2b''. Best-Static chọn theo score_eq, LOSO, so với Static-Prio"))
    md.append(table(res["q3_wrong_vs_fifo"], Q3_COLS, "Q3. Wrong-Prio so với FIFO"))
    md.append(table(res["q3_wrong_vs_static"], Q3_COLS, "Q3'. Wrong-Prio so với Static-Prio"))
    pk = picks.merge(picks_eq[KEY + ["best", "best_score", "static_score"]], on=KEY, suffixes=("", "_eq"))
    pk = pk.assign(_o=pk.scenario.map({s: i for i, s in enumerate(SCENARIO_ORDER)})).sort_values(["_o", "base", "load"])
    md += ["#### Bản đồ tĩnh tốt nhất (trong mẫu) theo ô", "",
           "| kịch bản | phương pháp | tải | tốt nhất (score) | score: tốt nhất / Static / FIFO "
           "| tốt nhất (score_eq) | score_eq: tốt nhất / Static |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r.scenario} | {r.base} | {r.load:g} | {r.best} | {r.best_score*100:.2f} / "
           f"{r.static_score*100:.2f} / {r.fifo_score*100:.2f} | {r.best_eq} | {r.best_score_eq*100:.2f} / "
           f"{r.static_score_eq*100:.2f} |" for r in pk.itertuples()]
    wall = df.groupby(["base", "mode"]).wall_s.mean().unstack(0)
    md += ["", "#### Thời gian một lần chạy TB (s, gồm cả song song 10 tiến trình)", "",
           "| chế độ | " + " | ".join(wall.columns) + " |", "|---|" + "---|" * len(wall.columns)]
    md += [f"| {m} | " + " | ".join(f"{v:.1f}" for v in r) + " |" for m, r in wall.iterrows()]
    return "\n".join(md) + "\n", res


def _style(ax) -> None:
    ax.grid(alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_modes(df: pd.DataFrame, col: str, label: str, k: float, modes: list[str], f: Path,
               base: str = "GA-Fixed") -> Path:
    """Mỗi kịch bản một ô; mỗi chế độ một đường mean ± std theo tải (một phương pháp định tuyến)."""
    scen = _scenarios(df.scenario)
    fig, axes = plt.subplots(1, len(scen), figsize=(4.2 * len(scen), 3.6), sharey=True, squeeze=False)
    for ax, sc in zip(axes[0], scen):
        sub = df[(df.scenario == sc) & (df.base == base)]
        for m in modes:
            g = sub[sub["mode"] == m].groupby("load")[col]
            if g.ngroups == 0:
                continue
            mu, sd = g.mean() * k, g.std(ddof=1).fillna(0) * k
            ax.errorbar(mu.index, mu.values, yerr=sd.values, color=MODE_COLOR[m], marker=MODE_MARK[m],
                        ms=6, lw=2, capsize=3, elinewidth=1, label=m)
        ax.set_title(f"{sc} ({base})", fontsize=11)
        ax.set_xlabel("load_scale")
        _style(ax)
    axes[0][0].set_ylabel(label)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    f.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f, dpi=130)
    plt.close(fig)
    return f


def plot_gaps(res: dict[str, pd.DataFrame], f: Path) -> Path:
    """Δ điểm so với Static-Prio (âm = tốt hơn), mỗi kịch bản một ô, GA-Fixed và DQ-Dijkstra."""
    items = [("q2b_eq_loso_vs_static", "score_eq", "Best-Static (LOSO, score_eq): Δ điểm cân bằng", "Best-Static"),
             ("q2a_oracle_vs_static", "crit_qos", "Oracle-Crit: Δ vi phạm QoS nhóm khẩn cấp", "Oracle-Crit")]
    scen = _scenarios(res["q1_static_vs_fifo"].scenario)
    fig, axes = plt.subplots(1, len(scen), figsize=(4.2 * len(scen), 3.6), sharey=True, squeeze=False)
    for ax, sc in zip(axes[0], scen):
        for key, col, lab, mode in items:
            if res[key].empty:
                continue
            p = res[key][res[key].scenario == sc]
            for base, ls in (("GA-Fixed", "-"), ("DQ-Dijkstra", "--")):
                q = p[p.base == base].sort_values("load")
                ax.plot(q.load, q[f"{col}_d"] * 100, ls=ls, color=MODE_COLOR[mode], marker=MODE_MARK[mode],
                        ms=6, lw=2, label=f"{lab} — {base}")
        ax.axhline(0, color="#8c8c8c", lw=1)
        ax.set_title(sc, fontsize=11)
        ax.set_xlabel("load_scale")
        _style(ax)
    axes[0][0].set_ylabel("Δ so với Static-Prio (điểm %)")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(f, dpi=130)
    plt.close(fig)
    return f


CAPTION = "chòm 66 vệ tinh kiểu Iridium (6×11, 780 km, 86,4°), mô phỏng 600 s"
SUMMARY_LINES = [("DQ-Dijkstra", "FIFO", "DQ-Dijkstra (baseline Phần 1)"), ("GA-Fixed", "FIFO", "GA (FIFO)"),
                 ("GA-Fixed", "Static-Prio", "GA + ưu tiên tĩnh"), ("GA-Fixed", "Oracle-Crit", "GA + intent oracle (trần LLM)")]
SUMMARY_COLS = [("all_qos", "Vi phạm QoS toàn mạng (%)"), ("ds_qos", "Vi phạm QoS delay_sensitive (%)"),
                ("crit_qos", "Vi phạm QoS nhóm khẩn cấp 10% (%)"), ("be_loss", "Mất gói best_effort (%)")]


def plot_summary(df: pd.DataFrame, f: Path, caption: str = CAPTION) -> Path:
    """Hình tổng hợp: hàng = kịch bản, cột = chỉ số; 4 đường = baseline → GA → + ưu tiên → + intent."""
    scen = _scenarios(df.scenario)
    fig, axes = plt.subplots(len(scen), len(SUMMARY_COLS), figsize=(3.6 * len(SUMMARY_COLS), 2.9 * len(scen)),
                             sharex=True, squeeze=False)
    for i, sc in enumerate(scen):
        for j, (col, lab) in enumerate(SUMMARY_COLS):
            ax = axes[i][j]
            for k, (base, mode, name) in enumerate(SUMMARY_LINES):
                g = df[(df.scenario == sc) & (df.base == base) & (df["mode"] == mode)].groupby("load")[col]
                mu, sd = g.mean() * 100, g.std(ddof=1).fillna(0) * 100
                ax.errorbar(mu.index, mu.values, yerr=sd.values, color=PALETTE[k], marker="osD^"[k], ms=5,
                            lw=2, capsize=2, elinewidth=1, label=name)
            if i == 0:
                ax.set_title(lab, fontsize=10)
            if j == 0:
                ax.set_ylabel(sc, fontsize=11, fontweight="bold")
            if i == len(scen) - 1:
                ax.set_xlabel("tải (load_scale)")
            ax.set_xticks(sorted(df.load.unique()))
            _style(ax)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, fontsize=10)
    fig.suptitle(f"Thấp hơn = tốt hơn. TB ± độ lệch chuẩn qua {df.seed.nunique()} seed; {caption}",
                 y=0.005, va="bottom", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    f.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f, dpi=130)
    plt.close(fig)
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    ap.add_argument("--fig-dir", default=None, help="mặc định <exp_dir>/plots_prio")
    ap.add_argument("--caption", default=CAPTION, help="mô tả chòm sao dưới hình tổng hợp")
    a = ap.parse_args()
    exp = Path(a.exp_dir)
    df = load_runs(exp)
    if df.empty:
        raise SystemExit(f"không có kết quả trong {exp}")
    df.to_csv(exp / "prio_runs.csv", index=False)
    md, res = report(df)
    (exp / "queue_prio.md").write_text(md, encoding="utf-8")
    for k, v in res.items():
        v.to_csv(exp / f"{k}.csv", index=False)
    fig = Path(a.fig_dir) if a.fig_dir else exp / "plots_prio"
    df2, _ = best_static(df)
    main_modes = ["FIFO", "Static-Prio", "Oracle-Crit", "Wrong-Prio"]
    files = []
    for base in sorted(df.base.unique()):
        tag = base.replace("-", "").lower()
        files += [plot_modes(df, "ds_qos", "Vi phạm QoS delay_sensitive (%)", 100, main_modes, fig / f"ds_qos_{tag}.png", base),
                  plot_modes(df, "be_loss", "Mất gói best_effort (%)", 100, main_modes, fig / f"be_loss_{tag}.png", base),
                  plot_modes(df, "crit_qos", "Vi phạm QoS nhóm khẩn cấp 10% (%)", 100, main_modes, fig / f"crit_qos_{tag}.png", base),
                  plot_modes(df2.replace({"mode": {"Best-Static-LOSO": "Best-Static", "Best-Static": "_in"}}),
                             "score", "Điểm = mất gói + vi phạm QoS (%)", 100,
                             ["FIFO", "Static-Prio", "Best-Static", "Wrong-Prio"], fig / f"score_{tag}.png", base)]
    files.append(plot_gaps(res, fig / "gaps_vs_static.png"))
    files.append(plot_summary(df, fig / "summary.png", a.caption))
    print(md)
    print(f"{len(df)} lần chạy → {exp/'queue_prio.md'}, {len(files)} hình trong {fig}")


if __name__ == "__main__":
    main()
