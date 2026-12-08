"""GA đa mục tiêu chọn đường cho nhiều luồng cùng lúc (CORE-LEO Alg. 4, pt. 13).

Nhiễm sắc thể: mảng số nguyên dài N (số luồng), gen i = chỉ số đường ứng viên của luồng i.
Cả quần thể (P×N) được đánh giá một lượt bằng numpy.

Fitness (cực tiểu) của một cá thể:
    J = Σ_i  w[s_i]·(D_i, C_i, E_i)  +  Σ_i Pen_i

Tải trên cạnh e:  λ_e = background_load_bps_e + Σ_{i: e ∈ path_i} rate_i
(tương tác giữa các luồng). Từ λ_e suy ra ρ_e, Q_est_e, trễ chặng, mức nghẽn và cờ tràn
theo routing/load_model.py.

Chuẩn hóa từng thành phần (cùng thang ~1):
    D_i = Σ_{e∈path} delay_e(λ) / D_ref_i,  D_ref_i = min_k độ trễ không tải (d/c + L/R)
          trên các ứng viên của luồng i  →  D_i ≥ 1, đường ngắn và không nghẽn ≈ 1
    C_i = max_{e∈path} max(ρ_e, Q_est_e/Q_cap_e)            (0 = rảnh, ≥1 = quá tải)
          (ga.congestion_mode = max_util, mặc định). Với congestion_mode = excess:
    C_i = Σ_{e∈path} max(0, cong_e − θ)/(1 − θ),  cong_e = max(ρ_e, Q_est_e/Q_cap_e),
          θ = ga.congestion_excess_threshold (null → queue.congestion_threshold)
          → 0 khi mọi chặng dưới θ, mỗi chặng đầy đóng góp ~1 (tổng phần vượt tải).
    E_i = Σ_{v∈sats(path)} (B_cap_v / B_v) / H_ref_i,  H_ref_i = min_k số vệ tinh trên
          ứng viên của luồng i  →  số chặng có trọng số theo mức pin; ≥ 1, vệ tinh pin
          thấp tính nặng hơn (tỉ số B_cap/B bị kẹp ở `ga.energy_soc_floor`).

Ưu tiên (phép thử oracle, mặc định tắt): mỗi luồng nhân (mục tiêu + phạt) với
    ga.priority.service[s_i] × (critical_multiplier nếu luồng khẩn cấp, xem is_critical).

Phạt (khóa ga.penalty, cộng theo luồng):
    qos_violation × (1 + (d_i - max_i)/max_i)           nếu trễ ước lượng d_i > max_delay
    queue_overflow × Σ_{e∈path, tràn} (1 + max(0, ρ_e - 1))
    low_battery × Σ_{v∈path, vi phạm} (1 + thiếu_v / B_cap_v)
    reroute_penalty × [đường ≠ đường hiện tại]      (ga.reroute_penalty, mặc định 0 = tắt;
                                                     chỉ cho luồng có đường hiện tại nằm trong ứng viên)
với pin sau chu kỳ: B_v − tiêu_thụ_v + sạc ; vi phạm nếu < safe_soc·B_cap.
tiêu_thụ_v = tx_energy_j_per_mb × (Σ tải đi ra khỏi v, bps) × horizon / 1e6
sạc       = charge_j_per_slot × horizon / dt_s
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from core.critical import is_critical  # noqa: F401  (giữ ga.scheduler.is_critical như cũ)
from core.types import WEIGHT_KEYS, Flow, NetworkView, Weights, is_sat
from routing.base import hop_delay_free_s, packet_bits, path_edges
from routing.load_model import link_metrics, max_delay_ms_of


# =============================================================== tham số
@dataclass(frozen=True)
class GAParams:
    population: int
    generations: int
    crossover: str
    crossover_rate: float
    mutation_rate: float
    tournament_size: int
    elitism: int
    seed_shortest: bool
    time_limit_s: float | None
    pen_qos: float
    pen_overflow: float
    pen_battery: float
    mutation_mode: str = "rate"       # "rate" = mutation_rate; "inv_n" = 1/N (GA lai, ga.hybrid.mutation = "1/N")

    @classmethod
    def from_cfg(cls, cfg: dict) -> "GAParams":
        g = cfg["ga"]
        if g["crossover"] not in ("one_point", "uniform"):
            raise ValueError(f"ga.crossover phải là one_point|uniform, nhận {g['crossover']!r}")
        tl = g.get("time_limit_s")
        mut = (g.get("hybrid") or {}).get("mutation")
        if mut not in (None, "rate", "1/N"):
            raise ValueError(f"ga.hybrid.mutation phải là null|rate|1/N, nhận {mut!r}")
        return cls(
            population=int(g["population"]),
            generations=int(g["generations"]),
            crossover=g["crossover"],
            crossover_rate=float(g["crossover_rate"]),
            mutation_rate=float(g["mutation_rate"]),
            tournament_size=int(g["tournament_size"]),
            elitism=int(g["elitism"]),
            seed_shortest=bool(g.get("seed_shortest", True)),
            time_limit_s=None if tl is None else float(tl),
            pen_qos=float(g["penalty"]["qos_violation"]),
            pen_overflow=float(g["penalty"]["queue_overflow"]),
            pen_battery=float(g["penalty"]["low_battery"]),
            mutation_mode="inv_n" if mut == "1/N" else "rate",
        )


def priority_weights(flows: list[Flow], cfg: dict) -> np.ndarray:
    """Hệ số ưu tiên mỗi luồng (nhân vào mục tiêu + phạt của luồng đó trong fitness).
    ga.priority.service[s] × (ga.priority.critical_multiplier nếu luồng khẩn cấp). Mặc định 1."""
    pr = cfg["ga"].get("priority") or {}
    svc = pr.get("service") or {}
    frac = float(pr.get("critical_fraction", 0.0) or 0.0)
    mult = float(pr.get("critical_multiplier", 1.0) or 1.0)
    return np.array([float(svc.get(f.request.service, 1.0)) * (mult if is_critical(f.id, frac) else 1.0)
                     for f in flows], dtype=float)


def horizon_s(cfg: dict) -> float:
    """Khoảng thời gian dùng để tính năng lượng: ga.horizon_s, mặc định sim.decision_epoch_s."""
    h = cfg["ga"].get("horizon_s")
    return float(cfg["sim"]["decision_epoch_s"] if h is None else h)


# =============================================================== bài toán + fitness
class FitnessEvaluator:
    """Biến (mạng, luồng, ứng viên, trọng số) thành các mảng để đánh giá cả quần thể.

    `candidates[i]` là danh sách đường (≥ 1) của luồng `flows[i]`.
    `current_idx[i]` (tùy chọn) = chỉ số ứng viên trùng đường hiện tại của luồng i, −1 nếu không có;
    chỉ dùng khi ga.reroute_penalty > 0.
    """

    def __init__(self, net: NetworkView, flows: list[Flow], candidates: list[list[list[str]]],
                 weights: Weights, cfg: dict, current_idx: np.ndarray | None = None) -> None:
        if len(flows) != len(candidates) or any(len(c) == 0 for c in candidates):
            raise ValueError("mỗi luồng cần ít nhất một đường ứng viên")
        g = net.graph
        self.cfg = cfg
        self.L = packet_bits(cfg)
        self.cong_mode = str(cfg["ga"].get("congestion_mode", "max_util"))
        if self.cong_mode not in ("max_util", "excess"):
            raise ValueError(f"ga.congestion_mode phải là max_util|excess, nhận {self.cong_mode!r}")
        thr = cfg["ga"].get("congestion_excess_threshold")
        self.cong_thr = float(cfg["queue"]["congestion_threshold"] if thr is None else thr)
        self.params = GAParams.from_cfg(cfg)
        N = len(flows)
        K = max(len(c) for c in candidates)
        self.n_flows, self.k_max = N, K
        self.n_cand = np.array([len(c) for c in candidates], dtype=np.int64)

        # --- chỉ mục cạnh và vệ tinh xuất hiện trong ứng viên
        edge_id: dict[tuple[str, str], int] = {}
        sat_id: dict[str, int] = {}
        for cands in candidates:
            for p in cands:
                for e in path_edges(p):
                    edge_id.setdefault(e, len(edge_id))
                for n in p:
                    if is_sat(n):
                        sat_id.setdefault(n, len(sat_id))
        self.edges = list(edge_id)
        self.sats = list(sat_id)
        nE, nS = len(self.edges), len(self.sats)
        self.nE, self.nS = nE, nS

        ea = [g.edges[e] for e in self.edges]
        self.rate = np.array([a["rate_bps"] for a in ea], dtype=float)
        self.prop = np.array([a["prop_delay_s"] for a in ea], dtype=float)
        self.q0 = np.array([a["queue_pkts"] for a in ea], dtype=float)
        self.qcap = np.array([a["queue_cap_pkts"] for a in ea], dtype=float)
        self.bg = np.array([a["background_load_bps"] for a in ea], dtype=float)
        # cạnh -> vệ tinh phát (u); -1 nếu u là trạm mặt đất
        self.edge_tx_sat = np.array([sat_id.get(u, -1) for u, _ in self.edges], dtype=np.int64)

        # --- ma trận đường: (N, K, Lmax) chỉ số cạnh, đệm bằng cạnh giả nE
        Lmax = max(len(p) - 1 for c in candidates for p in c)
        Smax = max(sum(is_sat(n) for n in p) for c in candidates for p in c)
        self.PE = np.full((N, K, Lmax), nE, dtype=np.int64)
        self.PS = np.full((N, K, Smax), nS, dtype=np.int64)
        free_delay = np.full((N, K), np.inf)
        n_sats = np.full((N, K), np.inf)
        for i, cands in enumerate(candidates):
            for k, p in enumerate(cands):
                es = path_edges(p)
                self.PE[i, k, : len(es)] = [edge_id[e] for e in es]
                ss = [sat_id[n] for n in p if is_sat(n)]
                self.PS[i, k, : len(ss)] = ss
                free_delay[i, k] = sum(hop_delay_free_s(g.edges[e], self.L) for e in es)
                n_sats[i, k] = max(len(ss), 1)
            # ứng viên thiếu (k ≥ n_cand) lặp lại ứng viên 0 để chỉ số luôn hợp lệ
            for k in range(len(cands), K):
                self.PE[i, k] = self.PE[i, 0]
                self.PS[i, k] = self.PS[i, 0]
        self.d_ref = free_delay.min(axis=1)
        h_ref = n_sats.min(axis=1)

        # --- luồng
        self.rate_flow = np.array([f.request.rate_mbps * 1e6 for f in flows], dtype=float)
        md = [max_delay_ms_of(f.request, cfg) for f in flows]
        self.max_delay_s = np.array([np.inf if x is None else x / 1e3 for x in md], dtype=float)
        self.W = np.array([[weights[f.request.service][k] for k in WEIGHT_KEYS] for f in flows], dtype=float)
        self.prio = priority_weights(flows, cfg)                          # (N,), mặc định toàn 1
        # chi phí đổi đường: tắt khi hệ số = 0 hoặc không biết đường hiện tại
        self.reroute_penalty = float(cfg["ga"].get("reroute_penalty", 0.0) or 0.0)
        self.current_idx = None
        if self.reroute_penalty != 0.0 and current_idx is not None:
            ci = np.asarray(current_idx, dtype=np.int64)
            if ci.shape != (N,):
                raise ValueError("current_idx phải dài bằng số luồng")
            if (ci >= 0).any():
                self.current_idx = ci

        # --- năng lượng
        en = cfg["energy"]
        hz = horizon_s(cfg)
        self.j_per_bps = float(en["tx_energy_j_per_mb"]) * hz / 1e6
        floor = float(cfg["ga"].get("energy_soc_floor", 0.01))
        cap_b = np.array([g.nodes[s]["battery_cap_j"] for s in self.sats], dtype=float)
        bat = np.array([g.nodes[s]["battery_j"] for s in self.sats], dtype=float)
        inv_soc = cap_b / np.maximum(bat, floor * cap_b)
        inv_soc_pad = np.append(inv_soc, 0.0)
        self.E = inv_soc_pad[self.PS].sum(axis=2) / h_ref[:, None]          # (N, K)
        # tiêu thụ nền: tải nền trên MỌI cạnh đi ra của vệ tinh (kể cả cạnh không thuộc ứng viên)
        base_tx_bps = np.array([sum(d["background_load_bps"] for _, _, d in g.out_edges(s, data=True))
                                for s in self.sats], dtype=float)
        charge = float(en["charge_j_per_slot"]) * hz / float(cfg["sim"]["dt_s"])
        self.bat_avail = np.minimum(bat + charge, cap_b) - base_tx_bps * self.j_per_bps
        self.bat_safe = float(en["safe_soc"]) * cap_b
        self.bat_cap = cap_b

    # ------------------------------------------------------------ đánh giá
    def evaluate(self, pop: np.ndarray, *, details: bool = False) -> np.ndarray | tuple[np.ndarray, dict]:
        """pop: (P, N) số nguyên. Trả về fitness (P,) (và chi tiết nếu `details`)."""
        pop = np.asarray(pop, dtype=np.int64)
        P, N = pop.shape
        nE, nS = self.nE, self.nS
        fi = np.arange(N)
        E_idx = self.PE[fi, pop]                      # (P, N, Lmax)
        S_idx = self.PS[fi, pop]                      # (P, N, Smax)
        Lmax = E_idx.shape[2]

        # tải mỗi cạnh của từng cá thể
        flat = (np.arange(P)[:, None, None] * (nE + 1) + E_idx).ravel()
        wts = np.broadcast_to(self.rate_flow[None, :, None], E_idx.shape).ravel()
        load = np.bincount(flat, weights=wts, minlength=P * (nE + 1)).reshape(P, nE + 1)[:, :nE]

        m = link_metrics(load + self.bg, self.rate, self.q0, self.qcap, self.prop, self.L)
        ov_e = np.where(m["overflow"], 1.0 + np.maximum(m["rho"] - 1.0, 0.0), 0.0)
        pad = np.zeros((P, 1))
        delay_e = np.hstack([m["delay_s"], pad])
        cong_e = np.hstack([m["cong"], pad])
        ov_e = np.hstack([ov_e, pad])

        gidx = E_idx.reshape(P, N * Lmax)
        delay = np.take_along_axis(delay_e, gidx, axis=1).reshape(P, N, Lmax).sum(axis=2)
        if self.cong_mode == "excess":
            exc_e = np.maximum(cong_e - self.cong_thr, 0.0) / max(1.0 - self.cong_thr, 1e-9)
            cong = np.take_along_axis(exc_e, gidx, axis=1).reshape(P, N, Lmax).sum(axis=2)
        else:
            cong = np.take_along_axis(cong_e, gidx, axis=1).reshape(P, N, Lmax).max(axis=2)
        n_ov = np.take_along_axis(ov_e, gidx, axis=1).reshape(P, N, Lmax).sum(axis=2)

        D = delay / self.d_ref
        C = cong
        En = self.E[fi, pop]

        # pin: tiêu thụ do các luồng GA trên cạnh có vệ tinh phát
        tx = np.zeros((P, nS + 1))
        has_sat = self.edge_tx_sat >= 0
        if has_sat.any():
            cols = self.edge_tx_sat[has_sat]
            for_sat = load[:, has_sat]
            flat_s = (np.arange(P)[:, None] * (nS + 1) + cols[None, :]).ravel()
            tx = np.bincount(flat_s, weights=for_sat.ravel(), minlength=P * (nS + 1)).reshape(P, nS + 1)
        after = self.bat_avail - tx[:, :nS] * self.j_per_bps
        deficit = np.maximum(self.bat_safe - after, 0.0)
        bat_pen_v = np.where(deficit > 0, 1.0 + deficit / self.bat_cap, 0.0)
        bat_pen_v = np.hstack([bat_pen_v, pad])
        Smax = S_idx.shape[2]
        n_bat = np.take_along_axis(bat_pen_v, S_idx.reshape(P, N * Smax), axis=1).reshape(P, N, Smax).sum(axis=2)

        bounded = np.isfinite(self.max_delay_s)
        md = np.where(bounded, self.max_delay_s, 1.0)
        viol = bounded & (delay > md)
        pen_qos = np.where(viol, 1.0 + (delay - md) / md, 0.0)

        p = self.params
        obj = self.W[:, 0] * D + self.W[:, 1] * C + self.W[:, 2] * En
        pen = p.pen_qos * pen_qos + p.pen_overflow * n_ov + p.pen_battery * n_bat
        if self.current_idx is not None:
            moved = (self.current_idx >= 0)[None, :] & (pop != self.current_idx[None, :])
            pen = pen + self.reroute_penalty * moved
        fit = ((obj + pen) * self.prio).sum(axis=1)
        if not details:
            return fit
        return fit, {
            "delay_s": delay, "D": D, "C": C, "E": En,
            "pen_qos": pen_qos, "n_overflow": n_ov, "n_low_battery": n_bat,
            "objective": obj.sum(axis=1), "penalty": pen.sum(axis=1),
        }


# =============================================================== GA
@dataclass
class GAResult:
    best: np.ndarray
    best_fitness: float
    history: list[float] = field(default_factory=list)   # fitness tốt nhất sau mỗi thế hệ
    generations: int = 0                                   # số thế hệ đã tiến hóa
    timed_out: bool = False
    runtime_s: float = 0.0


def run_ga(evaluator: FitnessEvaluator, rng: np.random.Generator,
           params: GAParams | None = None, init: list[np.ndarray] | None = None) -> GAResult:
    """GA vector hóa: tournament, crossover một điểm/đồng đều, đột biến đổi chỉ số, elitism.

    `init`: cá thể gieo thêm vào quần thể đầu (GA lai: nghiệm tham lam), đặt sau cá thể "đường ngắn
    nhất" và cá thể "giữ đường hiện tại" (nếu có). Không có `init` ⇒ trùng từng bit với GA cũ."""
    t0 = time.perf_counter()
    p = params or evaluator.params
    n_cand = evaluator.n_cand
    N = len(n_cand)
    P = max(p.population, 2)
    elite = min(max(p.elitism, 0), P - 1)
    n_child = P - elite

    def random_genes(shape: tuple[int, int]) -> np.ndarray:
        return np.floor(rng.random(shape) * n_cand[None, :]).astype(np.int64)

    pop = random_genes((P, N))
    if p.seed_shortest:
        pop[0] = 0                         # cá thể "mọi luồng đi đường DQ ngắn nhất"
    cur = getattr(evaluator, "current_idx", None)
    if cur is not None:                    # chỉ khi ga.reroute_penalty > 0: thêm cá thể "giữ đường hiện tại"
        pop[1 if P > 1 and p.seed_shortest else 0] = np.where(cur >= 0, cur, 0)
    if init:
        k0 = int(p.seed_shortest) + int(cur is not None)
        for j, g in enumerate(init[: max(P - k0, 0)]):
            pop[k0 + j] = np.minimum(np.asarray(g, dtype=np.int64), n_cand - 1)
    mut_rate = 1.0 / max(N, 1) if p.mutation_mode == "inv_n" else p.mutation_rate
    fit = evaluator.evaluate(pop)
    b = int(np.argmin(fit))
    best, best_fit = pop[b].copy(), float(fit[b])
    history = [best_fit]
    gens = 0
    timed_out = False

    for _ in range(p.generations):
        if p.time_limit_s is not None and time.perf_counter() - t0 >= p.time_limit_s:
            timed_out = True
            break
        order = np.argsort(fit, kind="stable")
        elites = pop[order[:elite]]

        # tournament: chọn 2 cha mẹ cho mỗi con
        tour = rng.integers(0, P, size=(2, n_child, max(p.tournament_size, 1)))
        winners = np.take_along_axis(tour, np.argmin(fit[tour], axis=2)[..., None], axis=2)[..., 0]
        A, B = pop[winners[0]], pop[winners[1]]

        # crossover
        do_cx = rng.random(n_child) < p.crossover_rate
        if p.crossover == "uniform":
            mask = rng.random((n_child, N)) < 0.5
        else:
            cut = rng.integers(1, max(N, 2), size=n_child)
            mask = np.arange(N)[None, :] < cut[:, None]
        child = np.where(do_cx[:, None] & ~mask, B, A)

        # mutation: mỗi gen đổi sang chỉ số ngẫu nhiên với xác suất mutation_rate
        mut = rng.random((n_child, N)) < mut_rate
        child = np.where(mut, random_genes((n_child, N)), child)

        pop = np.vstack([elites, child])
        fit = evaluator.evaluate(pop)
        gens += 1
        b = int(np.argmin(fit))
        if fit[b] < best_fit:
            best, best_fit = pop[b].copy(), float(fit[b])
        history.append(best_fit)

    return GAResult(best=best, best_fitness=best_fit, history=history, generations=gens,
                    timed_out=timed_out, runtime_s=time.perf_counter() - t0)


__all__ = ["GAParams", "FitnessEvaluator", "GAResult", "run_ga", "horizon_s", "is_critical",
           "priority_weights"]
