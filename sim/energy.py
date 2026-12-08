"""Pin vệ tinh: trừ theo dữ liệu đã phát, cộng sạc đều mỗi khe, kẹp trong [0, cap]."""
from __future__ import annotations

import numpy as np


class EnergyModel:
    """Thao tác trực tiếp trên mảng `battery_j` (thường là `Network.battery_j`)."""

    def __init__(self, cfg: dict, battery_j: np.ndarray) -> None:
        en = cfg["energy"]
        self.cap_j = float(en["battery_capacity_j"])
        self.safe_soc = float(en["safe_soc"])
        self.j_per_mb = float(en["tx_energy_j_per_mb"])
        self.charge_j = float(en["charge_j_per_slot"])
        self.battery_j = battery_j
        self.total_consumed_j = 0.0

    def step(self, tx_mb_per_sat: np.ndarray, alive: np.ndarray | None = None) -> np.ndarray:
        """Một khe: trừ năng lượng phát, cộng sạc (chỉ vệ tinh còn sống). Trả về J tiêu thụ (N,)."""
        used = tx_mb_per_sat * self.j_per_mb
        charge = np.full_like(self.battery_j, self.charge_j)
        if alive is not None:
            charge = np.where(alive, charge, 0.0)
        self.battery_j[:] = np.clip(self.battery_j - used + charge, 0.0, self.cap_j)
        self.total_consumed_j += float(used.sum())
        return used

    def soc(self) -> np.ndarray:
        return self.battery_j / self.cap_j

    def n_low_battery(self, alive: np.ndarray | None = None) -> int:
        low = self.soc() < self.safe_soc
        if alive is not None:
            low &= alive
        return int(low.sum())
