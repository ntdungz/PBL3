"""Chạy thử mô phỏng: `python -m sim.smoke [--load 0.5 1 2] [--source walker_fallback]`.

Dùng router tối giản (đường ngắn nhất theo prop_delay_s, networkx), không có WeightPolicy.
In metrics tổng hợp cho mỗi mức tải.
"""
from __future__ import annotations

import argparse
import time

import networkx as nx

from core.types import Flow, NetworkView, Weights, gs_node, is_gs
from sim.config import load_config
from sim.engine import run_simulation
from sim.traffic import generate_flows
from topology import load_topology


def _no_gs_transit(src: str):
    """Trọng số prop_delay_s; cấm đi ra từ trạm mặt đất khác nguồn (không quá cảnh qua gs)."""
    return lambda u, v, d: None if (is_gs(u) and u != src) else d["prop_delay_s"]


class ShortestDelayRouter:
    """Đường lan truyền ngắn nhất (bỏ qua hàng đợi và trọng số). Chỉ để chạy thử."""

    def route(self, net: NetworkView, flows: list[Flow],
              weights: Weights | None) -> dict[int, list[str]]:
        g = net.graph
        out: dict[int, list[str]] = {}
        by_src: dict[str, list[Flow]] = {}
        for f in flows:
            by_src.setdefault(gs_node(f.request.src), []).append(f)
        for src, fs in by_src.items():
            if src not in g:
                continue
            _, paths = nx.single_source_dijkstra(g, src, weight=_no_gs_transit(src))
            for f in fs:
                p = paths.get(gs_node(f.request.dst))
                if p is not None:
                    out[f.id] = p
        return out


def _fmt(d: dict) -> str:
    return (f"delay {d['delay_ms']:7.1f} ms | jitter {d['jitter_ms']:5.1f} | loss {d['loss_rate']*100:5.2f}% "
            f"(queue {d['loss_rate_queue']*100:5.2f}%, noroute {d['loss_rate_noroute']*100:4.2f}%) | "
            f"thr {d['throughput_mbps']:7.1f}/{d['offered_mbps']:7.1f} Mbps | hops {d['avg_hops']:4.2f} | "
            f"{d['energy_eff_mb_per_j']:.3f} Mb/J | QoS viol {d['qos_violation_rate']*100:5.1f}% | n={d['n_flows']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--load", type=float, nargs="*", default=None, help="các giá trị load_scale")
    ap.add_argument("--source", default=None, help="satgenpy | walker_fallback")
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    over: dict = {}
    if args.source:
        over.setdefault("constellation", {})["source"] = args.source
    if args.duration:
        over.setdefault("sim", {})["duration_s"] = args.duration
    base = load_config(args.config, over)
    t0 = time.perf_counter()
    topo = load_topology(base)
    print(f"Topo {topo.source}: {topo.num_sats} vệ tinh, {len(topo.isl_pairs)} ISL, "
          f"{topo.num_gs} trạm, {topo.num_slots} khe ({time.perf_counter() - t0:.2f} s)")

    loads = args.load if args.load else [float(base["traffic"]["load_scale"])]
    for ls in loads:
        cfg = load_config(args.config, {**over, "traffic": {"load_scale": ls}})
        seed = cfg["seed"] if args.seed is None else args.seed
        flows = generate_flows(cfg, topo.gs_names, seed)
        res = run_simulation(cfg, ShortestDelayRouter(), None, topo=topo, flows=flows, seed=seed)
        s = res.summary
        print(f"\n=== load_scale {ls}: {s['n_flows_generated']} luồng, "
              f"{s['timing']['wall_s']:.1f} s (route {s['timing']['route_total_s']:.1f} s, "
              f"{s['timing']['route_calls']} lời gọi)")
        print(f"  all                 {_fmt(s['all'])}")
        for svc, d in s["per_service"].items():
            print(f"  {svc:<19} {_fmt(d)}")
        e = s["energy"]
        print(f"  energy: {e['total_consumed_j']:.0f} J, SoC cuối TB {e['mean_soc_end']:.2f} "
              f"min {e['min_soc_end']:.2f}, {e['n_low_battery_end']} vệ tinh < safe_soc; "
              f"max n_hot_sats {max(res.slot_log['n_hot_sats'])}, "
              f"max load_ratio {max(res.slot_log['load_ratio']):.2f}, "
              f"chu kỳ ghi: {len(res.history)}")


if __name__ == "__main__":
    main()
