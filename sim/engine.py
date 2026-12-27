"""Vòng lặp mô phỏng chính. Router và WeightPolicy được truyền vào (dependency injection).

Mỗi khe k (thời điểm t):
  1. cập nhật sự cố và topo (`Network.set_slot`);
  2. nhận luồng mới đến trong [t, t+dt);
  3. đầu chu kỳ quyết định (t chia hết decision_epoch_s): đóng chu kỳ trước (ghi EpochRecord),
     `summarize_state`, `policy.decide` (nếu có), rồi `router.route` cho MỌI luồng đang hoạt động;
     giữa chu kỳ: `router.route` một lần cho (luồng mới + luồng có đường bị đứt), trọng số hiện hành;
  4. trước mỗi lần route: `background_load_bps` = tải của các luồng không nằm trong lời gọi;
  5. hàng đợi, năng lượng, metrics, log theo khe.
Đếm đổi đường: mỗi lời gọi route ghi `n_prev_routed` (luồng đã có đường trước đó) và
`n_changed` (trong số đó, đường mới khác đường cũ, kể cả mất đường) vào `route_calls`; slot_log có
cột `n_path_changed`. Chỉ đếm, không ảnh hưởng mô phỏng.
Luồng không có đường trong khe ⇒ toàn bộ gói của khe đó tính là mất (lý do "no route").
`trace` (tùy chọn, mặc định None): đối tượng có `record_slot(engine, k, t, active)`, được gọi ở cuối
mỗi khe để ghi trạng thái cho trình xem 3D (viz/). Chỉ đọc, không ảnh hưởng mô phỏng.
Lớp ưu tiên hàng đợi của luồng (khi queue.priority.n_classes > 1): request.priority nếu khác None;
nếu không thì info["queue_priority"][service] do policy trả ở đầu chu kỳ hiện tại; nếu không nữa
thì queue.priority.service_class. Áp như nhau cho mọi phương pháp.
Đường hợp lệ: bắt đầu ở gs nguồn, kết thúc ở gs đích, mọi cạnh đang hoạt động, và (trừ khi
`sim.allow_gs_transit: true`) không đi qua trạm mặt đất trung gian.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from core.types import (
    SERVICE_TYPES, EpochRecord, Flow, Router, Weights, WeightPolicy, gs_node, is_gs, sat_node,
)
from sim.energy import EnergyModel, sunlit_mask
from sim.failures import FailureSchedule
from sim.metrics import MetricsCollector
from sim.network import Network
from sim.queue_model import step_queues
from sim.state import summarize_state
from sim.traffic import generate_flows
from topology import TopologyData, load_topology

SLOT_LOG_KEYS = (
    "t", "n_active", "n_routed", "n_rerouted", "n_path_changed", "offered_mbps", "delivered_mbps", "loss_rate",
    "delay_ms", "queue_mean", "queue_p90", "n_hot_sats", "n_congested_links",
    "n_low_battery_sats", "n_failed_nodes", "load_ratio", "mean_soc", "min_soc", "route_time_s",
)


@dataclass
class SimResult:
    summary: dict                          # metrics tổng hợp (cả lần chạy + theo dịch vụ + thời gian)
    history: list[EpochRecord]             # một bản ghi mỗi chu kỳ quyết định
    slot_log: dict[str, list]              # cột theo khe, độ dài = số khe (SLOT_LOG_KEYS)
    route_calls: list[dict]                # {t, kind, n_flows, time_s, n_unrouted}
    decide_calls: list[dict]               # {t, time_s, info}
    flow_table: list[dict] = field(default_factory=list)
    seed: int = 0


class _FlowState:
    __slots__ = ("flow", "remaining_mb", "path", "eids", "rate_bps")

    def __init__(self, flow: Flow) -> None:
        self.flow = flow
        self.remaining_mb = float(flow.size_mb)
        self.path: list[str] | None = None
        self.eids: np.ndarray | None = None
        self.rate_bps = float(flow.request.rate_mbps) * 1e6


class Engine:
    """Một lần chạy mô phỏng. `topo` và `flows` có thể truyền sẵn để dùng chung giữa các phương pháp."""

    def __init__(self, cfg: dict, router: Router, policy: WeightPolicy | None = None,
                 topo: TopologyData | None = None, flows: list[Flow] | None = None,
                 seed: int | None = None, trace=None) -> None:
        self.cfg = cfg
        self.trace = trace
        self.router = router
        self.policy = policy
        self.seed = int(cfg["seed"] if seed is None else seed)
        self.topo = topo if topo is not None else load_topology(cfg)
        self.net = Network(self.topo, cfg)
        self.flows = flows if flows is not None else generate_flows(cfg, self.topo.gs_names, self.seed)
        self.dt = float(cfg["sim"]["dt_s"])
        self.epoch_slots = max(1, int(round(float(cfg["sim"]["decision_epoch_s"]) / self.dt)))
        self.packet_bits = float(cfg["links"]["packet_size_bits"])
        self.pkt_mb = self.packet_bits / 1e6
        self.j_per_mb = float(cfg["energy"]["tx_energy_j_per_mb"])
        self.iterations = int(cfg["queue"].get("loss_iterations", 3))
        self.allow_gs_transit = bool(cfg["sim"].get("allow_gs_transit", False))
        self.energy = EnergyModel(cfg, self.net.battery_j)
        self.failures = FailureSchedule(cfg)
        self._phys_failed_nodes: set[str] = set()
        self.metrics = MetricsCollector(cfg, self.flows)

        self.weights: Weights | None = None
        self.history: list[EpochRecord] = []
        self.route_calls: list[dict] = []
        self.decide_calls: list[dict] = []
        self.invalid_paths = 0
        self._n_changed_slot = 0
        self._epoch_state: dict | None = None
        self._epoch_info: dict = {}
        self._epoch_weights: Weights | None = None
        self._recent: deque = deque(maxlen=self.epoch_slots)
        pr = cfg["queue"].get("priority") or {}
        self.n_classes = self.net.n_classes
        self.base_class_map = {s: self._clip_class(((pr.get("service_class") or {}).get(s, 0)))
                               for s in SERVICE_TYPES}
        self.class_map = dict(self.base_class_map)
        self.class_map_log: list[dict] = []

    # ------------------------------------------------------------------ lớp ưu tiên

    def _clip_class(self, v) -> int:
        try:
            c = int(v)
        except (TypeError, ValueError):
            return 0
        return min(max(c, 0), self.n_classes - 1)

    def _update_class_map(self, info: dict, t: float) -> None:
        """Lớp theo dịch vụ cho chu kỳ này: config, ghi đè bởi info["queue_priority"] (nếu hợp lệ)."""
        m = dict(self.base_class_map)
        qp = info.get("queue_priority") if isinstance(info, dict) else None
        if isinstance(qp, dict):
            for svc, v in qp.items():
                if svc in m and not isinstance(v, bool) and isinstance(v, (int, float)):
                    m[svc] = self._clip_class(v)
        self.class_map = m
        if self.n_classes > 1:
            self.class_map_log.append({"t": t, "map": dict(m)})

    def _flow_class(self, s: "_FlowState") -> int:
        p = s.flow.request.priority
        return self._clip_class(p) if p is not None else self.class_map[s.flow.request.service]

    # ------------------------------------------------------------------ định tuyến

    def _route(self, states: list[_FlowState], others: list[_FlowState], kind: str, t: float) -> float:
        bg = np.zeros(self.net.n_eids)
        for s in others:
            if s.eids is not None:
                np.add.at(bg, s.eids, s.rate_bps)
        self.net.set_background_load(bg)
        t0 = time.perf_counter()
        paths = self.router.route(self.net, [s.flow for s in states], self.weights)
        elapsed = time.perf_counter() - t0
        unrouted = 0
        n_prev = n_changed = 0          # số luồng đã có đường trước lời gọi / bị đổi đường
        for s in states:
            old_path = s.path
            p = paths.get(s.flow.id)
            eids = None
            if p and p[0] == gs_node(s.flow.request.src) and p[-1] == gs_node(s.flow.request.dst) \
                    and (self.allow_gs_transit or not any(is_gs(n) for n in p[1:-1])):
                eids = self.net.path_to_eids(list(p))
                if eids is None:
                    self.invalid_paths += 1
            elif p:
                self.invalid_paths += 1
            s.path = list(p) if eids is not None else None
            s.eids = eids
            unrouted += eids is None
            if old_path is not None:
                n_prev += 1
                n_changed += s.path != old_path
        self.route_calls.append({"t": t, "kind": kind, "n_flows": len(states),
                                 "time_s": elapsed, "n_unrouted": unrouted,
                                 "n_prev_routed": n_prev, "n_changed": n_changed})
        self._n_changed_slot += n_changed
        return elapsed

    def _close_epoch(self, t_end: float) -> None:
        if self._epoch_state is None:
            return
        self.history.append(EpochRecord(
            t=t_end, state=self._epoch_state, weights=self._epoch_weights,
            metrics=self.metrics.epoch_metrics(t_end), info=self._epoch_info))
        self._epoch_state = None

    # ------------------------------------------------------------------ vòng lặp

    def run(self) -> SimResult:
        wall0 = time.perf_counter()
        net, dt = self.net, self.dt
        times = self.topo.times_s
        log: dict[str, list] = {k: [] for k in SLOT_LOG_KEYS}
        active: list[_FlowState] = []
        next_idx = 0
        last_fail: tuple = (set(), set())

        for k, t in enumerate(times):
            t = float(t)
            fail_nodes, fail_links = self.failures.state_at(t)
            self._phys_failed_nodes = fail_nodes
            if self.energy.shutdown_soc > 0:
                dep = {sat_node(i) for i in np.flatnonzero(self.energy.depleted_sats())}
                fail = (fail_nodes | dep, fail_links)
            else:
                fail = (fail_nodes, fail_links)
            if fail != last_fail:
                net.set_failures(*fail)
                last_fail = fail
            net.set_slot(k)

            new: list[_FlowState] = []
            while next_idx < len(self.flows) and self.flows[next_idx].start_t < t + dt:
                new.append(_FlowState(self.flows[next_idx]))
                next_idx += 1

            route_time = 0.0
            n_rerouted = 0
            self._n_changed_slot = 0
            if k % self.epoch_slots == 0:
                self._close_epoch(t)
                everyone = active + new
                net.stats.service_counts = _count_services(everyone)
                state = summarize_state(net, t)
                info: dict = {}
                if self.policy is not None:
                    t0 = time.perf_counter()
                    self.weights, info = self.policy.decide(
                        state, [s.flow.request for s in everyone], self.history)
                    self.decide_calls.append({"t": t, "time_s": time.perf_counter() - t0, "info": info})
                self._update_class_map(info, t)
                self._epoch_state, self._epoch_info, self._epoch_weights = state, info, self.weights
                if everyone:
                    route_time += self._route(everyone, [], "epoch", t)
                    n_rerouted = len(active)
            else:
                broken = [s for s in active
                          if s.eids is None or not net.edge_active[s.eids].all()]
                todo = new + broken
                if todo:
                    ids = {id(s) for s in todo}
                    route_time += self._route(todo, [s for s in active if id(s) not in ids],
                                              "incremental", t)
                    n_rerouted = len(broken)
            active += new

            self._step(active, t, k, route_time, n_rerouted, log)
            active = [s for s in active if s.remaining_mb > 1e-9]
            net.sync_attrs()

        t_end = float(times[-1]) + dt if len(times) else 0.0
        self._close_epoch(t_end)
        return self._result(t_end, time.perf_counter() - wall0, log)

    def _step(self, active: list[_FlowState], t: float, k: int, route_time: float,
              n_rerouted: int, log: dict[str, list]) -> None:
        net = self.net
        n_a = len(active)
        flow_ids = np.array([s.flow.id for s in active], dtype=np.int64)
        offered_mb = np.array([min(s.rate_bps / 1e6 * self.dt, s.remaining_mb) for s in active])
        offered = offered_mb / self.pkt_mb
        routed = np.array([s.eids is not None for s in active], dtype=bool)
        r_idx = np.flatnonzero(routed)

        classes = (np.array([self._flow_class(s) for s in active], dtype=np.int64)
                   if self.n_classes > 1 else None)
        if net.queue_by_class is None:
            res = step_queues(net.queue_pkts, net.queue_cap_pkts, net.rate_bps, net.distance_m,
                              self.packet_bits, self.dt, [active[i].eids for i in r_idx],
                              offered[r_idx], self.iterations)
        else:
            res = step_queues(net.queue_pkts, net.queue_cap_pkts, net.rate_bps, net.distance_m,
                              self.packet_bits, self.dt, [active[i].eids for i in r_idx],
                              offered[r_idx], self.iterations, flow_class=classes[r_idx],
                              queue_by_class=net.queue_by_class)

        delivered = np.zeros(n_a)
        lost_q = np.zeros(n_a)
        delay = np.full(n_a, np.nan)
        hops = np.zeros(n_a)
        energy_flow = np.zeros(n_a)
        delivered[r_idx] = res.delivered_pkts
        lost_q[r_idx] = res.lost_pkts
        delay[r_idx] = res.delay_s
        hops[r_idx] = [len(active[i].eids) for i in r_idx]
        lost_nr = np.where(routed, 0.0, offered)

        # năng lượng: vệ tinh phát lượng gói đã nhận vào hàng đợi ở cạnh của nó
        src_sat = net.edge_src_sat[res.entry_eid]
        tx_mb_entry = np.where(src_sat >= 0, res.accepted_pkts_entry * self.pkt_mb, 0.0)
        tx_mb_sat = np.bincount(src_sat[src_sat >= 0], weights=tx_mb_entry[src_sat >= 0],
                                minlength=net.num_sats)
        alive = net.alive_sats()
        phys_alive = (np.array([n not in self._phys_failed_nodes for n in net.sat_names])
                      if self._phys_failed_nodes else np.ones(net.num_sats, dtype=bool))
        sunlit = (sunlit_mask(self.topo.sat_pos_m[k], self.energy.sun_dir)
                  if self.energy.eclipse_enabled else None)
        self.energy.step(tx_mb_sat, alive=phys_alive, sunlit=sunlit)
        if len(r_idx):
            energy_flow[r_idx] = np.bincount(res.entry_flow, weights=tx_mb_entry * self.j_per_mb,
                                             minlength=len(r_idx))

        self.metrics.record_slot(flow_ids, offered, delivered, lost_q, lost_nr, delay, hops, energy_flow,
                                 classes=classes)

        # số liệu cho summarize_state
        net.stats.edge_load_bps = res.edge_offered_pkts * self.packet_bits / self.dt
        net.stats.service_counts = _count_services(active)
        w_delay = float(np.nansum(delivered * np.nan_to_num(delay)))
        self._recent.append((float(offered.sum()), float((lost_q + lost_nr).sum()),
                             w_delay, float(delivered.sum())))
        off_w = sum(r[0] for r in self._recent)
        dl_w = sum(r[3] for r in self._recent)
        net.stats.recent_loss_rate = sum(r[1] for r in self._recent) / off_w if off_w > 0 else 0.0
        net.stats.recent_delay_ms = sum(r[2] for r in self._recent) / dl_w * 1e3 if dl_w > 0 else 0.0

        for s, mb in zip(active, offered_mb):
            s.remaining_mb -= mb

        st = summarize_state(net, t)
        soc = self.energy.soc()[alive] if alive.any() else np.zeros(1)
        tot_off, tot_dl = float(offered.sum()), float(delivered.sum())
        row = {
            "t": t, "n_active": n_a, "n_routed": int(routed.sum()), "n_rerouted": n_rerouted,
            "n_path_changed": self._n_changed_slot,
            "offered_mbps": tot_off * self.pkt_mb / self.dt,
            "delivered_mbps": tot_dl * self.pkt_mb / self.dt,
            "loss_rate": 1.0 - tot_dl / tot_off if tot_off > 0 else 0.0,
            "delay_ms": w_delay / tot_dl * 1e3 if tot_dl > 0 else float("nan"),
            "mean_soc": float(soc.mean()), "min_soc": float(soc.min()), "route_time_s": route_time,
        }
        for key in ("queue_mean", "queue_p90", "n_hot_sats", "n_congested_links",
                    "n_low_battery_sats", "n_failed_nodes", "load_ratio"):
            row[key] = st[key]
        for key in SLOT_LOG_KEYS:
            log[key].append(row[key])
        if self.trace is not None:
            self.trace.record_slot(self, k, t, active)

    def _result(self, t_end: float, wall_s: float, log: dict[str, list]) -> SimResult:
        duration = t_end - float(self.topo.times_s[0]) if len(self.topo.times_s) else 0.0
        summary = self.metrics.summary(duration)
        rt = np.array([c["time_s"] for c in self.route_calls]) if self.route_calls else np.zeros(0)
        epoch_rt = np.array([c["time_s"] for c in self.route_calls if c["kind"] == "epoch"])
        dt_ = np.array([c["time_s"] for c in self.decide_calls]) if self.decide_calls else np.zeros(0)
        summary["timing"] = {
            "wall_s": wall_s,
            "route_calls": int(len(rt)), "route_total_s": float(rt.sum()),
            "route_mean_s": float(rt.mean()) if rt.size else 0.0,
            "route_epoch_mean_s": float(epoch_rt.mean()) if epoch_rt.size else 0.0,
            "decide_calls": int(len(dt_)), "decide_total_s": float(dt_.sum()),
            "decide_mean_s": float(dt_.mean()) if dt_.size else 0.0,
        }
        soc = self.energy.soc()
        summary["energy"] = {
            "total_consumed_j": self.energy.total_consumed_j,
            "mean_soc_end": float(soc.mean()), "min_soc_end": float(soc.min()),
            "n_low_battery_end": self.energy.n_low_battery(self.net.alive_sats()),
        }
        summary["n_flows_generated"] = len(self.flows)
        if self.n_classes > 1:
            summary["queue_priority"] = {"n_classes": self.n_classes, "class_map_log": self.class_map_log}
        summary["invalid_paths"] = self.invalid_paths
        summary["dropped_on_link_removal_pkts"] = self.net.dropped_on_removal_pkts
        return SimResult(summary=summary, history=self.history, slot_log=log,
                         route_calls=self.route_calls, decide_calls=self.decide_calls,
                         flow_table=self.metrics.per_flow_table(), seed=self.seed)


def _count_services(states: list[_FlowState]) -> dict[str, int]:
    counts = {s: 0 for s in SERVICE_TYPES}
    for s in states:
        counts[s.flow.request.service] += 1
    return counts


def run_simulation(cfg: dict, router: Router, policy: WeightPolicy | None = None,
                   topo: TopologyData | None = None, flows: list[Flow] | None = None,
                   seed: int | None = None, trace=None) -> SimResult:
    """Tiện ích: tạo Engine và chạy."""
    return Engine(cfg, router, policy, topo=topo, flows=flows, seed=seed, trace=trace).run()
