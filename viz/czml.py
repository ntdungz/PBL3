"""Dựng tài liệu CZML (định dạng thời gian của CesiumJS) từ topo + trace của một lần chạy.

Thực thể:
- `sat<i>`: vệ tinh, vị trí ECEF lấy mẫu mỗi `pos_step` khe (nội suy Lagrange), màu theo mức pin
  (xanh ≥ 0,6; vàng ≥ 0,4; cam ≥ ngưỡng an toàn; đỏ < ngưỡng an toàn; xám: tạm ngắt do cạn pin;
  tím: hỏng vật lý);
- `isl<j>`: liên kết liên vệ tinh, nối tham chiếu hai vệ tinh; màu/độ rộng theo mức tải, ẩn khi cạnh
  không hoạt động;
- `gs<g>`: trạm mặt đất (điểm nóng màu đỏ, có nhãn);
- `path<i>`: luồng mẫu đang được theo dõi, màu theo dịch vụ;
- `eclipse`: hình trụ bóng tối của Trái Đất theo hướng `energy.sun_dir` (cố định trong ECEF như mô phỏng).
Màu và độ rộng chỉ đổi theo khoảng thời gian khi mức thay đổi (gộp các khe liên tiếp cùng mức).
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np

from core.types import is_gs
from topology.common import EARTH_RADIUS_M
from viz.trace import TraceRecorder, gs_id, sat_id

EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)   # mốc thời gian hiển thị (vị trí là ECEF nên không phụ thuộc)

SOC_RGBA = {
    0: [46, 204, 113, 255],     # ≥ 0,6
    1: [241, 196, 15, 255],     # ≥ 0,4
    2: [230, 126, 34, 255],     # ≥ ngưỡng an toàn
    3: [231, 76, 60, 255],      # < ngưỡng an toàn
    4: [110, 110, 110, 255],    # tạm ngắt do cạn pin
    5: [155, 89, 182, 255],     # hỏng vật lý
}
ISL_STYLE = {                   # mức tải → (rgba, độ rộng px)
    0: ([120, 170, 220, 70], 1.0),     # rảnh (< 30 %)
    1: ([241, 196, 15, 200], 1.5),     # 30–70 %
    2: ([230, 126, 34, 235], 2.0),     # 70–100 %
    3: ([231, 76, 60, 255], 3.0),      # ≥ 100 % tải hoặc hàng đợi ≥ 70 %
}
SERVICE_RGBA = {
    "delay_sensitive": [0, 229, 255, 255],
    "bandwidth_sensitive": [255, 64, 210, 255],
    "best_effort": [255, 255, 255, 255],
}


def iso(t_s: float) -> str:
    return (EPOCH + timedelta(seconds=float(t_s))).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def runs(values: list) -> list[tuple[int, int, object]]:
    """Gộp các khe liên tiếp cùng giá trị: [(khe đầu, khe sau cuối, giá trị)]."""
    out: list[tuple[int, int, object]] = []
    for k, v in enumerate(values):
        if out and out[-1][2] == v:
            out[-1] = (out[-1][0], k + 1, v)
        else:
            out.append((k, k + 1, v))
    return out


def soc_level(soc: np.ndarray, state: np.ndarray, safe_soc: float) -> np.ndarray:
    lvl = np.where(soc >= 0.6, 0, np.where(soc >= 0.4, 1, np.where(soc >= safe_soc, 2, 3)))
    lvl = np.where(state == 1, 4, lvl)
    return np.where(state == 2, 5, lvl).astype(np.int8)


def isl_level(util: np.ndarray, queue: np.ndarray, active: np.ndarray) -> np.ndarray:
    lvl = np.where(util < 0.3, 0, np.where(util < 0.7, 1, np.where(util < 1.0, 2, 3)))
    lvl = np.where(queue >= 0.7, 3, np.maximum(lvl, np.where(queue >= 0.3, 1, 0)))
    return np.where(active, lvl, -1).astype(np.int8)


def _z_to(v: np.ndarray) -> list[float]:
    """Quaternion [x, y, z, w] quay trục +z về véc-tơ đơn vị v (trục của hình trụ Cesium là z)."""
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z, v)
    s, c = float(np.linalg.norm(axis)), float(z @ v)
    if s < 1e-9:
        return [0.0, 0.0, 0.0, 1.0] if c > 0 else [1.0, 0.0, 0.0, 0.0]
    a = math.atan2(s, c)
    axis = axis / s * math.sin(a / 2)
    return [float(axis[0]), float(axis[1]), float(axis[2]), math.cos(a / 2)]


def build_czml(topo, trace: TraceRecorder, cfg: dict, *, title: str, pos_step: int = 10,
               isl_mode: str = "all") -> list[dict]:
    """isl_mode: 'all' (mọi ISL, rảnh thì mờ), 'loaded' (chỉ ISL có tải ≥ 30 %), 'none'."""
    a = trace.arrays()
    times = a["t"]
    n_slots = len(times)
    dt = float(cfg["sim"]["dt_s"])
    t_end = float(times[-1]) + dt
    def interval(k0: int, k1: int) -> str:
        return f"{iso(times[k0])}/{iso(times[k1] if k1 < n_slots else t_end)}"

    doc: list[dict] = [{
        "id": "document", "name": title, "version": "1.0",
        "clock": {"interval": f"{iso(times[0])}/{iso(t_end)}", "currentTime": iso(times[0]),
                  "multiplier": 10, "range": "LOOP_STOP", "step": "SYSTEM_CLOCK_MULTIPLIER"},
    }]

    # --- bóng tối Trái Đất
    en = cfg.get("energy", {})
    if en.get("eclipse_enabled"):
        u = np.asarray(en.get("sun_dir", (1.0, 0.0, 0.0)), dtype=float)
        u = u / np.linalg.norm(u)
        r_max = float(np.linalg.norm(topo.sat_pos_m, axis=-1).max())
        length = r_max * 1.15
        centre = -u * length / 2
        doc.append({
            "id": "eclipse", "name": "Vùng tối (bóng Trái Đất)",
            "position": {"cartesian": [float(x) for x in centre]},
            "orientation": {"unitQuaternion": _z_to(-u)},
            "cylinder": {"length": length, "topRadius": EARTH_RADIUS_M, "bottomRadius": EARTH_RADIUS_M,
                         "material": {"solidColor": {"color": {"rgba": [10, 10, 40, 80]}}},
                         "outline": False, "slices": 96},
        })

    # --- vệ tinh
    idx = list(range(0, n_slots, max(1, pos_step)))
    if idx[-1] != n_slots - 1:
        idx.append(n_slots - 1)
    k_topo = [int(np.searchsorted(topo.times_s, times[k])) for k in idx]
    safe = float(en.get("safe_soc", 0.2))
    lvl = soc_level(a["soc"], a["state"], safe)
    n_sats = topo.num_sats
    size = 6 if n_sats <= 500 else 4
    t0 = float(times[0])
    for i in range(n_sats):
        cart: list[float] = []
        for k, kt in zip(idx, k_topo):
            x, y, z = topo.sat_pos_m[kt, i]
            cart += [round(float(times[k]) - t0, 3), round(float(x)), round(float(y)), round(float(z))]
        colors = [{"interval": interval(k0, k1), "rgba": SOC_RGBA[int(v)]}
                  for k0, k1, v in runs(lvl[:, i].tolist())]
        p, s = divmod(i, topo.sats_per_plane)
        doc.append({
            "id": sat_id(i), "name": f"Vệ tinh {i} (mặt phẳng {p}, vị trí {s})",
            "position": {"epoch": iso(t0), "cartesian": cart, "interpolationAlgorithm": "LAGRANGE",
                         "interpolationDegree": 5, "referenceFrame": "FIXED",
                         "forwardExtrapolationType": "HOLD"},
            "point": {"pixelSize": size, "color": colors,
                      "outlineColor": {"rgba": [0, 0, 0, 200]}, "outlineWidth": 1},
        })

    # --- ISL
    if isl_mode != "none":
        il = isl_level(a["isl_util"], a["isl_queue"], a["isl_active"])
        for j, (sa, sb) in enumerate(topo.isl_pairs):
            col = il[:, j].tolist()
            if isl_mode == "loaded":
                col = [v if v >= 1 else -1 for v in col]
            rr = runs(col)
            if all(v < 0 for _, _, v in rr):
                continue
            doc.append({
                "id": f"isl{j}", "name": f"ISL {int(sa)}–{int(sb)}",
                "polyline": {
                    "positions": {"references": [f"{sat_id(sa)}#position", f"{sat_id(sb)}#position"]},
                    "arcType": "NONE",
                    "show": [{"interval": interval(k0, k1), "boolean": bool(v >= 0)} for k0, k1, v in rr],
                    "width": [{"interval": interval(k0, k1), "number": ISL_STYLE[max(int(v), 0)][1]}
                              for k0, k1, v in rr],
                    "material": {"solidColor": {"color": [
                        {"interval": interval(k0, k1), "rgba": ISL_STYLE[max(int(v), 0)][0]}
                        for k0, k1, v in rr]}},
                },
            })

    # --- trạm mặt đất
    hot = {h["city"] for h in (cfg.get("traffic", {}).get("hotspots") or [])}
    for g, name in enumerate(topo.gs_names):
        x, y, z = topo.gs_pos_m[g]
        pkt = {"id": gs_id(g), "name": f"Trạm {name}" + (" (điểm nóng)" if name in hot else ""),
               "position": {"cartesian": [float(x), float(y), float(z)]},
               "point": {"pixelSize": 10 if name in hot else 4,
                         "color": {"rgba": [255, 59, 48, 255] if name in hot else [0, 150, 136, 230]},
                         "outlineColor": {"rgba": [255, 255, 255, 255]}, "outlineWidth": 1}}
        if name in hot:
            pkt["label"] = {"text": name, "font": "13px sans-serif", "fillColor": {"rgba": [255, 255, 255, 255]},
                            "outlineColor": {"rgba": [0, 0, 0, 255]}, "outlineWidth": 3, "style": "FILL_AND_OUTLINE",
                            "pixelOffset": {"cartesian2": [0, -16]}}
        doc.append(pkt)

    # --- luồng mẫu
    gs_index = {name: g for g, name in enumerate(topo.gs_names)}

    def ref(node: str) -> str:
        if is_gs(node):
            return f"{gs_id(gs_index[node[3:]])}#position"
        return f"{sat_id(int(node.split(':')[1]))}#position"

    for i in range(trace.n_paths):
        col = [p[i] if i < len(p) else None for p in trace.paths]
        rr = runs([(c[0], c[4]) if c else None for c in col])
        if all(v is None for _, _, v in rr):
            continue
        shown = [(k0, k1, col[k0]) for k0, k1, v in rr if v is not None]
        doc.append({
            "id": f"path{i}", "name": f"Luồng mẫu {i + 1}",
            "polyline": {
                "positions": [{"interval": interval(k0, k1), "references": [ref(n) for n in c[4]]}
                              for k0, k1, c in shown],
                "arcType": "NONE",
                "width": 4,
                "show": [{"interval": interval(k0, k1), "boolean": v is not None} for k0, k1, v in rr],
                "material": {"polylineOutline": {
                    "color": [{"interval": interval(k0, k1), "rgba": SERVICE_RGBA.get(c[1], [255, 255, 255, 255])}
                              for k0, k1, c in shown],
                    "outlineColor": {"rgba": [0, 0, 0, 255]}, "outlineWidth": 1}},
            },
        })
    return doc


def build_meta(trace: TraceRecorder, res, cfg: dict, info: dict) -> dict:
    """Số liệu cho bảng thông tin của trình xem: chỉ số theo khe, trọng số/lý giải LLM theo chu kỳ."""
    a = trace.arrays()
    sl = res.slot_log
    st = a["state"]

    def col(key: str, nd: int = 4) -> list:
        return [None if v is None or (isinstance(v, float) and not math.isfinite(v)) else round(float(v), nd)
                for v in sl[key]]

    epochs = []
    for i, call in enumerate(res.decide_calls):
        inf = call.get("info") or {}
        w = res.history[i]["weights"] if i < len(res.history) else None
        epochs.append({
            "t": float(call["t"]),
            "weights": {s: {k: round(float(x), 3) for k, x in d.items()} for s, d in (w or {}).items()},
            "reasoning": inf.get("reasoning"), "called": inf.get("called"), "cached": inf.get("cached"),
            "fallback": inf.get("fallback"), "latency_ms": inf.get("latency_ms"),
        })
    s_all = res.summary["all"]
    return {
        **info,
        "epoch_iso": iso(0.0), "t0": float(a["t"][0]), "dt": float(cfg["sim"]["dt_s"]),
        "n_sats": int(a["soc"].shape[1]),
        "summary": {k: s_all.get(k) for k in ("loss_rate", "qos_violation_rate", "delay_ms",
                                              "throughput_mbps", "offered_mbps")},
        "slots": {
            "t": [float(x) for x in a["t"]],
            "n_active": sl["n_active"], "loss_rate": col("loss_rate"), "delay_ms": col("delay_ms", 2),
            "queue_mean": col("queue_mean", 2), "n_congested_links": sl["n_congested_links"],
            "min_soc": col("min_soc", 3),
            "n_depleted": (st == 1).sum(axis=1).tolist(), "n_failed": (st == 2).sum(axis=1).tolist(),
            "n_eclipse": (~a["sunlit"]).sum(axis=1).tolist(),
        },
        "soc_pct": np.rint(a["soc"] * 100).astype(int).tolist(),
        "state": st.tolist(),
        "paths": [[None if c is None else [c[0], c[1], c[2], c[3], len(c[4]) - 1] for c in p] for p in trace.paths],
        "epochs": epochs,
    }
