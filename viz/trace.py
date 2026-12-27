"""Bộ ghi trạng thái theo khe cho trình xem 3D (Cesium).

Engine gọi `record_slot(engine, k, t, active)` ở cuối mỗi khe (tham số `trace` của `Engine`).
Bộ ghi CHỈ ĐỌC trạng thái, không dùng bộ sinh số ngẫu nhiên, nên kết quả mô phỏng giữ nguyên.

Mỗi khe lưu:
- `soc` (N,): mức pin; `state` (N,): 0 bình thường, 1 tạm ngắt do cạn pin, 2 hỏng vật lý;
- `sunlit` (N,): vệ tinh có được chiếu sáng không;
- `isl_util` (E,): tải đề nghị / tốc độ, lấy max hai chiều; `isl_queue` (E,): hàng đợi / dung lượng;
  `isl_active` (E,): cả hai chiều đều đang hoạt động;
- `paths`: tối đa `n_paths` luồng mẫu đang được theo dõi, dạng (id, dịch vụ, nguồn, đích, [nút]).
"""
from __future__ import annotations

import numpy as np

from core.types import sat_node
from sim.energy import sunlit_mask

# luồng mẫu: ô i ưu tiên dịch vụ SERVICE_ORDER[i % 3] để đủ cả ba loại trên màn hình
SERVICE_ORDER = ("bandwidth_sensitive", "delay_sensitive", "best_effort")


class TraceRecorder:
    def __init__(self, n_paths: int = 6, focus_cities: list[str] | None = None) -> None:
        self.n_paths = int(n_paths)
        self.focus = set(focus_cities or [])
        self.t: list[float] = []
        self.soc: list[np.ndarray] = []
        self.state: list[np.ndarray] = []
        self.sunlit: list[np.ndarray] = []
        self.isl_util: list[np.ndarray] = []
        self.isl_queue: list[np.ndarray] = []
        self.isl_active: list[np.ndarray] = []
        self.paths: list[list[tuple | None]] = []
        self._tracked: list[int | None] = [None] * self.n_paths

    # ------------------------------------------------------------------ ghi
    def record_slot(self, eng, k: int, t: float, active: list) -> None:
        net = eng.net
        e = net.num_isl
        self.t.append(float(t))
        self.soc.append(eng.energy.soc().astype(np.float32))

        st = np.zeros(net.num_sats, dtype=np.int8)
        st[eng.energy.depleted_sats()] = 1
        for name in eng._phys_failed_nodes:
            i = net.node_index.get(name)
            if i is not None:
                st[i] = 2
        self.state.append(st)

        if eng.energy.eclipse_enabled:
            self.sunlit.append(sunlit_mask(eng.topo.sat_pos_m[k], eng.energy.sun_dir))
        else:
            self.sunlit.append(np.ones(net.num_sats, dtype=bool))

        load = np.asarray(net.stats.edge_load_bps[: 2 * e], dtype=float)
        util = load / net.rate_bps[: 2 * e]
        q = net.queue_pkts[: 2 * e] / net.queue_cap_pkts
        act = net.edge_active[: 2 * e]
        self.isl_util.append(np.maximum(util[0::2], util[1::2]).astype(np.float32))
        self.isl_queue.append(np.maximum(q[0::2], q[1::2]).astype(np.float32))
        self.isl_active.append(act[0::2] & act[1::2])

        self.paths.append(self._pick_paths(active))

    def _pick_paths(self, active: list) -> list[tuple | None]:
        routed = {s.flow.id: s for s in active if s.path is not None and s.remaining_mb > 1e-9}
        taken = {fid for fid in self._tracked if fid in routed}
        out: list[tuple | None] = []
        for i in range(self.n_paths):
            fid = self._tracked[i]
            if fid not in routed:
                fid = self._choose(routed, taken, SERVICE_ORDER[i % len(SERVICE_ORDER)])
                if fid is not None:
                    taken.add(fid)
                self._tracked[i] = fid
            if fid is None:
                out.append(None)
                continue
            s = routed[fid]
            r = s.flow.request
            out.append((int(fid), r.service, r.src, r.dst, tuple(s.path)))
        return out

    def _choose(self, routed: dict, taken: set, service: str) -> int | None:
        """Luồng mới cho một ô: ưu tiên luồng chạm thành phố điểm nóng, đúng dịch vụ của ô, id nhỏ."""
        best, best_key = None, None
        for fid, s in routed.items():
            if fid in taken:
                continue
            r = s.flow.request
            key = (not (r.src in self.focus or r.dst in self.focus), r.service != service, fid)
            if best_key is None or key < best_key:
                best, best_key = fid, key
        return best

    # ------------------------------------------------------------------ truy xuất
    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "t": np.asarray(self.t),
            "soc": np.stack(self.soc), "state": np.stack(self.state), "sunlit": np.stack(self.sunlit),
            "isl_util": np.stack(self.isl_util), "isl_queue": np.stack(self.isl_queue),
            "isl_active": np.stack(self.isl_active),
        }


def sat_id(i: int) -> str:
    """Id thực thể CZML (tránh ký tự ':', '.', '#' trong tham chiếu "id#position")."""
    return f"sat{int(i)}"


def gs_id(g: int) -> str:
    return f"gs{int(g)}"
