"""Pin vệ tinh: trừ theo dữ liệu đã phát, cộng sạc mỗi khe (có tùy chọn vùng tối & ngắt pin), kẹp [0, cap]."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from topology.common import EARTH_RADIUS_M


def sunlit_mask(sat_pos_m: np.ndarray, sun_dir: Sequence[float] = (1.0, 0.0, 0.0),
                earth_radius_m: float = EARTH_RADIUS_M) -> np.ndarray:
    """Mặt nạ (N,) True nếu vệ tinh nằm ngoài bóng tối hình trụ của Trái Đất theo hướng `sun_dir`."""
    pos = np.asarray(sat_pos_m, dtype=float)
    u = np.asarray(sun_dir, dtype=float)
    norm = float(np.linalg.norm(u))
    if norm <= 0:
        return np.ones(len(pos), dtype=bool)
    u = u / norm
    proj = pos @ u
    r2 = np.einsum("ij,ij->i", pos, pos)
    perp2 = np.maximum(0.0, r2 - proj * proj)
    return (proj >= 0.0) | (perp2 >= earth_radius_m * earth_radius_m)


class EnergyModel:
    """Thao tác trực tiếp trên mảng `battery_j` (thường là `Network.battery_j`)."""

    def __init__(self, cfg: dict, battery_j: np.ndarray) -> None:
        en = cfg["energy"]
        self.cap_j = float(en["battery_capacity_j"])
        self.safe_soc = float(en["safe_soc"])
        self.j_per_mb = float(en["tx_energy_j_per_mb"])
        self.charge_j = float(en["charge_j_per_slot"])
        self.eclipse_enabled = bool(en.get("eclipse_enabled", False))
        self.sun_dir = np.asarray(en.get("sun_dir", (1.0, 0.0, 0.0)), dtype=float)
        self.shutdown_soc = float(en.get("shutdown_soc", 0.0))
        self.recover_soc = float(en.get("recover_soc", max(self.shutdown_soc, self.safe_soc)))
        self.battery_j = battery_j
        self.total_consumed_j = 0.0
        self._depleted = np.zeros(len(battery_j), dtype=bool)
        if self.shutdown_soc > 0:
            self._depleted = self.soc() <= self.shutdown_soc

    def step(self, tx_mb_per_sat: np.ndarray, alive: np.ndarray | None = None,
             sunlit: np.ndarray | None = None) -> np.ndarray:
        """Một khe: trừ năng lượng phát, cộng sạc (vệ tinh còn sống & ngoài vùng tối). Trả về J tiêu thụ."""
        used = tx_mb_per_sat * self.j_per_mb
        charge = np.full_like(self.battery_j, self.charge_j)
        if alive is not None:
            charge = np.where(alive, charge, 0.0)
        if sunlit is not None:
            charge = np.where(sunlit, charge, 0.0)
        self.battery_j[:] = np.clip(self.battery_j - used + charge, 0.0, self.cap_j)
        self.total_consumed_j += float(used.sum())
        if self.shutdown_soc > 0:
            soc = self.soc()
            self._depleted = np.where(
                soc <= self.shutdown_soc, True,
                np.where(soc >= self.recover_soc, False, self._depleted),
            )
        return used

    def soc(self) -> np.ndarray:
        return self.battery_j / self.cap_j

    def depleted_sats(self) -> np.ndarray:
        """Mặt nạ (N,) vệ tinh đang tạm ngắt phát sóng do cạn pin (hồi phục khi đạt `recover_soc`)."""
        return self._depleted.copy()

    def n_low_battery(self, alive: np.ndarray | None = None) -> int:
        low = self.soc() < self.safe_soc
        if alive is not None:
            low &= alive
        return int(low.sum())
