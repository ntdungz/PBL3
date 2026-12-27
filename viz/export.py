"""Chạy mô phỏng có ghi trace rồi xuất dữ liệu cho trình xem 3D Cesium.

    .venv/bin/python -m viz.export --scenario core_leo_telesat --load 3 --seed 1 --serve
    .venv/bin/python -m viz.export --scenario core_leo_starlink --load 3 --seed 1 --isl loaded

Mặc định chạy Min-delay, DQ-Dijkstra và GA-LLM-RAG song song (mỗi phương pháp một tiến trình) với
cấu hình giống các đợt đánh giá (`sim.duration_s` 300, `ga.time_limit_s` null), nên GA-LLM-RAG đọc
lại phản hồi LLM từ `llm_cache/` thay vì gọi API (đổi tải/seed/thời lượng sẽ khiến LLM được gọi thật).

Đầu ra: results/viz/<tên>/ gồm index.html, viewer.js, config.js, manifest.json, <phương pháp>.czml,
<phương pháp>.json. Mở bằng `python -m viz.serve <tên>` (trình duyệt không cho đọc file:// trực tiếp).
Token Cesium ion (tùy chọn) lấy từ biến CESIUM_ION_TOKEN trong .env: có token thì dùng ảnh vệ tinh
của Cesium ion, không có thì dùng ảnh NaturalEarthII đi kèm CesiumJS (không cần tài khoản).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.methods import flow_hook, make_method
from experiments.run import RunSpec, build_config, safe_name
from sim.config import ROOT
from sim.engine import run_simulation
from sim.traffic import generate_flows
from topology import load_topology
from viz.czml import build_czml, build_meta
from viz.trace import TraceRecorder

VIZ_DIR = ROOT / "results" / "viz"
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_METHODS = ["Min-delay", "DQ-Dijkstra", "GA-LLM-RAG"]
EVAL_OVERRIDES = {"sim": {"duration_s": 300}, "ga": {"time_limit_s": None}}


def export_one(method: str, scenario: str, load: float, seed: int, overrides: dict, out_dir: str,
               n_paths: int, pos_step: int, isl_mode: str) -> dict:
    t0 = time.perf_counter()
    spec = RunSpec(method, load, seed, scenario, "viz", overrides)
    cfg = build_config(spec)
    topo = load_topology(cfg)
    flows = generate_flows(cfg, topo.gs_names, seed)
    hook = flow_hook(method)
    if hook is not None:
        flows = hook(flows, cfg)
    router, policy = make_method(method, cfg, seed)
    focus = [h["city"] for h in (cfg["traffic"].get("hotspots") or [])]
    trace = TraceRecorder(n_paths=n_paths, focus_cities=focus)
    res = run_simulation(cfg, router, policy, topo=topo, flows=flows, seed=seed, trace=trace)

    title = f"{method} – {scenario}, tải ×{load:g}, seed {seed}"
    doc = build_czml(topo, trace, cfg, title=title, pos_step=pos_step, isl_mode=isl_mode)
    focus_ll = None
    if focus and focus[0] in topo.gs_names:
        lat, lon = topo.gs_latlon_deg[topo.gs_names.index(focus[0])]
        focus_ll = [float(lat), float(lon)]
    meta = build_meta(trace, res, cfg, {
        "method": method, "scenario": scenario, "load": load, "seed": seed,
        "num_planes": topo.num_planes, "sats_per_plane": topo.sats_per_plane,
        "gs_names": list(topo.gs_names), "hotspots": cfg["traffic"].get("hotspots") or [],
        "focus_latlon": focus_ll, "safe_soc": float(cfg["energy"].get("safe_soc", 0.2)),
    })
    out = Path(out_dir)
    name = safe_name(method)
    (out / f"{name}.czml").write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")),
                                      encoding="utf-8")
    (out / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")),
                                      encoding="utf-8")
    return {"method": method, "czml": f"{name}.czml", "meta": f"{name}.json",
            "summary": meta["summary"], "wall_s": time.perf_counter() - t0}


def write_viewer(out: Path) -> None:
    """Chép trang xem và ghi config.js (token Cesium ion nếu có trong .env; không in token ra màn hình)."""
    for f in STATIC_DIR.iterdir():
        if f.is_file():
            shutil.copy2(f, out / f.name)
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass
    token = os.environ.get("CESIUM_ION_TOKEN") or None
    (out / "config.js").write_text(f"window.VIZ_CONFIG = {json.dumps({'cesiumToken': token})};\n",
                                   encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", default="core_leo_telesat")
    ap.add_argument("--load", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--duration", type=float, default=None, help="ghi đè sim.duration_s (mặc định 300)")
    ap.add_argument("--name", default=None, help="tên thư mục trong results/viz/")
    ap.add_argument("--paths", type=int, default=6, help="số luồng mẫu hiển thị đường đi")
    ap.add_argument("--pos-step", type=int, default=10, help="lấy mẫu vị trí mỗi bao nhiêu khe")
    ap.add_argument("--isl", choices=["all", "loaded", "none"], default="all",
                    help="all: mọi ISL; loaded: chỉ ISL tải ≥ 30%% (nhẹ hơn cho Starlink); none")
    ap.add_argument("--serve", action="store_true", help="mở trình xem sau khi xuất xong")
    a = ap.parse_args()

    over = json.loads(json.dumps(EVAL_OVERRIDES))
    if a.duration:
        over["sim"]["duration_s"] = a.duration
    name = a.name or f"{a.scenario}_load{a.load:g}_seed{a.seed}"
    out = VIZ_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    write_viewer(out)

    print(f"chạy {len(a.methods)} phương pháp ({', '.join(a.methods)}) → {out}")
    with ProcessPoolExecutor(max_workers=len(a.methods)) as ex:
        futs = [ex.submit(export_one, m, a.scenario, a.load, a.seed, over, str(out), a.paths,
                          a.pos_step, a.isl) for m in a.methods]
        items = []
        for f in futs:
            r = f.result()
            s = r["summary"]
            print(f"  {r['method']:<12} mất gói {s['loss_rate']*100:5.2f} %  vi phạm QoS "
                  f"{s['qos_violation_rate']*100:5.2f} %  trễ {s['delay_ms']:.1f} ms  ({r['wall_s']:.0f} s)")
            items.append(r)
    manifest = {"name": name, "scenario": a.scenario, "load": a.load, "seed": a.seed,
                "methods": [{k: r[k] for k in ("method", "czml", "meta", "summary")} for r in items]}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"xong. Mở trình xem: .venv/bin/python -m viz.serve {name}")
    if a.serve:
        from viz.serve import serve
        serve(name)


if __name__ == "__main__":
    main()
