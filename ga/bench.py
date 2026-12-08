"""Benchmark nhỏ trên mạng giả: 3 Dijkstra vs GA-Fixed vs GA-Rule.

    .venv/bin/python -m ga.bench [--flows 20 50 100] [--seeds 3] [--scenario normal hot]

Chỉ số là ƯỚC LƯỢNG bằng mô hình tải của routing/load_model.py (cùng mô hình mà fitness
GA dùng), không phải mô phỏng gói tin. Vì GA tối ưu chính mô hình này nên so sánh có lợi
cho GA; kết quả thật phải đo trên trình mô phỏng (sim/).

Kịch bản:
    normal  không có nghẽn sẵn; tải chỉ đến từ các luồng được định tuyến.
    hot     vùng nghẽn quanh một vệ tinh (hàng đợi + tải nền cao) và vài vệ tinh pin thấp.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np

from core.types import EpochRecord, Flow, NetworkView, sat_node
from routing.dijkstra import MinDelayDijkstra, MinHopDijkstra, QueueAwareDijkstra
from routing.ga_router import GARouter
from routing.load_model import RoutesEval, evaluate_routes
from tests.fake_net import FakeNet, build_fake_net, congest, fake_state, load_cfg, make_flows, sats_near, set_battery
from weights.fixed import FixedWeights
from weights.rule_based import RuleBasedWeights

METHODS = ["Min-hop", "Min-delay", "DQ-Dijkstra", "GA-Fixed", "GA-Rule"]


@dataclass
class Row:
    method: str
    ev: RoutesEval
    runtime_s: float
    generations: int | None = None
    switched: bool | None = None


def make_scenario(cfg: dict, scenario: str, gs_links: int) -> FakeNet:
    net = build_fake_net(cfg, gs_links=gs_links)
    if scenario == "hot":
        c = cfg["constellation"]
        center = sat_node(int(c["num_planes"]) // 2 * int(c["sats_per_plane"]) + 2)
        region = sats_near(net, center, 1)
        congest(net, region, queue_pkts=0.6 * cfg["queue"]["capacity_packets"], util=0.6)
        set_battery(net, sats_near(net, sat_node(5), 1), 0.25)
    return net


def history_from(ev: RoutesEval, state: dict, weights, info: dict) -> EpochRecord:
    """Một bản ghi lịch sử giả từ kết quả ước lượng (dùng cho GA-Rule)."""
    metrics = {s: {"n_flows": int(m["n_flows"]), "delay_ms": m["delay_ms"],
                   "per_hop_delay_ms": m["per_hop_delay_ms"], "loss_rate": 0.0,
                   "throughput_mbps": 0.0, "qos_violation_rate": 0.0}
               for s, m in ev.per_service.items()}
    return {"t": 0.0, "state": state, "weights": weights, "metrics": metrics, "info": info}  # type: ignore[typeddict-item]


def run_once(net: NetworkView, flows: list[Flow]) -> list[Row]:
    cfg = net.cfg
    rows: list[Row] = []
    for name, cls in (("Min-hop", MinHopDijkstra), ("Min-delay", MinDelayDijkstra),
                      ("DQ-Dijkstra", QueueAwareDijkstra)):
        t0 = time.perf_counter()
        routes = cls(cfg).route(net, flows, None)
        rows.append(Row(name, evaluate_routes(net, flows, routes), time.perf_counter() - t0))

    state = fake_state(net)
    requests = [f.request for f in flows]

    t0 = time.perf_counter()
    w_fixed, info_fixed = FixedWeights(cfg).decide(state, requests, [])
    ga = GARouter(cfg)
    routes = ga.route(net, flows, w_fixed)
    ev_fixed = evaluate_routes(net, flows, routes)
    rows.append(Row("GA-Fixed", ev_fixed, time.perf_counter() - t0, ga.last_info["generations"]))

    # GA-Rule: lịch sử = một chu kỳ GA-Fixed trước đó trên cùng mạng
    history = [history_from(ev_fixed, state, w_fixed, info_fixed)]
    t0 = time.perf_counter()
    w_rule, info_rule = RuleBasedWeights(cfg).decide(state, requests, history)
    ga = GARouter(cfg)
    routes = ga.route(net, flows, w_rule)
    rows.append(Row("GA-Rule", evaluate_routes(net, flows, routes), time.perf_counter() - t0,
                    ga.last_info["generations"], info_rule["switched"]))
    return rows


def fmt(xs: list[float], prec: int = 1) -> str:
    a = np.asarray(xs, dtype=float)
    if len(a) == 1:
        return f"{a[0]:.{prec}f}"
    return f"{a.mean():.{prec}f}±{a.std():.{prec}f}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flows", type=int, nargs="+", default=[20, 50, 100])
    ap.add_argument("--seeds", type=int, default=3, help="số seed (seed cfg, cfg+1, ...)")
    ap.add_argument("--scenario", nargs="+", default=["normal", "hot"], choices=["normal", "hot"])
    ap.add_argument("--gs-links", type=int, default=3, help="số vệ tinh mỗi trạm mặt đất nối tới")
    args = ap.parse_args(argv)

    cfg = load_cfg()
    base_seed = int(cfg["seed"])
    print(f"Mạng giả {cfg['constellation']['num_planes']}×{cfg['constellation']['sats_per_plane']} "
          f"vệ tinh, 5 trạm mặt đất × {args.gs_links} GSL, ISL/GSL {cfg['links']['isl_rate_mbps']} Mbps; "
          f"K={cfg['candidates']['k']}, quần thể {cfg['ga']['population']}, "
          f"{cfg['ga']['generations']} thế hệ; {args.seeds} seed (trung bình±độ lệch chuẩn)\n")
    hdr = (f"{'kịch bản':8} {'luồng':>5} {'phương pháp':12} {'trễ TB ms':>12} {'max util':>11} "
           f"{'cạnh tràn':>10} {'vi phạm QoS':>12} {'số chặng':>10} {'thời gian ms':>13} {'thế hệ':>6}")
    print(hdr)
    print("-" * len(hdr))
    ga50: list[float] = []
    for scen in args.scenario:
        for n in args.flows:
            acc: dict[str, list[Row]] = {m: [] for m in METHODS}
            for k in range(args.seeds):
                net = make_scenario(cfg, scen, args.gs_links)
                flows = make_flows(net, n, seed=base_seed + k)
                for r in run_once(net, flows):
                    acc[r.method].append(r)
            for m in METHODS:
                rs = acc[m]
                gen = "" if rs[0].generations is None else fmt([r.generations for r in rs], 0)
                sw = ""
                if m == "GA-Rule":
                    sw = f"  (đổi trọng số {sum(bool(r.switched) for r in rs)}/{len(rs)})"
                print(f"{scen:8} {n:>5} {m:12} {fmt([r.ev.mean_delay_ms for r in rs]):>12} "
                      f"{fmt([r.ev.max_util for r in rs], 2):>11} {fmt([r.ev.n_overflow_edges for r in rs]):>10} "
                      f"{fmt([100 * r.ev.qos_violation_rate for r in rs]) + '%':>12} "
                      f"{fmt([r.ev.mean_hops for r in rs], 2):>10} {fmt([1e3 * r.runtime_s for r in rs]):>13} "
                      f"{gen:>6}{sw}")
                if m.startswith("GA") and n == 50:
                    ga50 += [r.runtime_s for r in rs]
            print()
    if ga50:
        print(f"GA với 50 luồng, K={cfg['candidates']['k']}: tối đa {max(ga50):.3f} s "
              f"(mục tiêu < 2 s: {'ĐẠT' if max(ga50) < 2 else 'CHƯA ĐẠT'})")


if __name__ == "__main__":
    main()
