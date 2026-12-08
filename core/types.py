"""Hợp đồng dữ liệu dùng chung giữa sim/, routing/, ga/, weights/.

File này là ranh giới giữa các phần được viết song song. Không sửa nếu chưa
ghi lại lý do.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict, runtime_checkable

import networkx as nx

# ---------------------------------------------------------------- Dịch vụ, luồng, trọng số

ServiceType = Literal["delay_sensitive", "bandwidth_sensitive", "best_effort"]
SERVICE_TYPES: tuple[ServiceType, ...] = ("delay_sensitive", "bandwidth_sensitive", "best_effort")

WEIGHT_KEYS: tuple[str, ...] = ("delay", "congestion", "energy")
Weights = dict[ServiceType, dict[str, float]]
"""Ví dụ: {"delay_sensitive": {"delay": 0.7, "congestion": 0.2, "energy": 0.1}, ...}"""


@dataclass
class ServiceRequest:
    src: str                       # tên thành phố / trạm mặt đất (như trong danh sách GS)
    dst: str
    service: ServiceType
    rate_mbps: float
    max_delay_ms: float | None = None
    raw_text: str | None = None    # câu gốc nếu đến từ ngôn ngữ tự nhiên
    priority: int | None = None    # lớp ưu tiên hàng đợi của luồng (0 = cao nhất), vd. do intent
                                   # phát hiện "khẩn cấp"; None = theo dịch vụ (queue.priority)


@dataclass
class Flow:
    id: int
    request: ServiceRequest
    start_t: float
    size_mb: float


# ---------------------------------------------------------------- Tên nút

def sat_node(index: int) -> str:
    """Tên nút vệ tinh, ví dụ 'sat:12'."""
    return f"sat:{index}"


def gs_node(city: str) -> str:
    """Tên nút trạm mặt đất, ví dụ 'gs:Tokyo'."""
    return f"gs:{city}"


def is_sat(node: str) -> bool:
    return node.startswith("sat:")


def is_gs(node: str) -> bool:
    return node.startswith("gs:")


# ---------------------------------------------------------------- Mạng tại một khe thời gian

@runtime_checkable
class NetworkView(Protocol):
    """Ảnh chụp mạng tại thời điểm `t`, là thứ mà Router / GA / WeightPolicy được thấy.

    `graph` là nx.DiGraph chỉ chứa nút còn sống và liên kết đang hoạt động.
    Mỗi liên kết vật lý hai chiều được biểu diễn bằng hai cạnh có hướng.

    Thuộc tính nút (bắt buộc):
        kind            "sat" | "gs"
        battery_j       năng lượng pin hiện tại (J); trạm mặt đất: float("inf")
        battery_cap_j   dung lượng pin (J); trạm mặt đất: float("inf")

    Thuộc tính cạnh u->v (bắt buộc; hàng đợi nằm ở u, chứa gói chờ gửi sang v):
        kind                   "isl" | "gsl"
        distance_m             khoảng cách (m)
        prop_delay_s           distance_m / c
        rate_bps               tốc độ liên kết R
        queue_pkts             độ dài hàng đợi Q hiện tại (gói)
        queue_cap_pkts         dung lượng hàng đợi (gói)
        background_load_bps    tải đang chảy trên cạnh từ các luồng KHÔNG nằm trong
                               lời gọi route() hiện tại (engine tính trước khi gọi)

    Kích thước gói L lấy từ cfg["links"]["packet_size_bits"].
    Độ trễ một chặng: prop_delay_s + L/rate_bps + L*queue_pkts/rate_bps.
    """

    t: float
    graph: nx.DiGraph
    cfg: dict


# ---------------------------------------------------------------- Lịch sử theo chu kỳ quyết định

class ServiceMetrics(TypedDict):
    n_flows: int
    delay_ms: float            # độ trễ đầu-cuối trung bình
    per_hop_delay_ms: float    # độ trễ trung bình mỗi chặng (dùng cho luật Reflection)
    loss_rate: float
    throughput_mbps: float
    qos_violation_rate: float


class EpochRecord(TypedDict):
    """Một phần tử của `history` truyền vào WeightPolicy.decide(); engine tạo ra
    sau mỗi chu kỳ quyết định."""
    t: float                                   # thời điểm kết thúc chu kỳ
    state: dict                                # summarize_state() đầu chu kỳ
    weights: Weights | None                    # trọng số đã dùng (None với Dijkstra)
    metrics: dict[ServiceType, ServiceMetrics] # kết quả đạt được trong chu kỳ
    info: dict                                 # info do WeightPolicy trả về


# ---------------------------------------------------------------- Interface

class Router(Protocol):
    def route(self, net: NetworkView, flows: list[Flow],
              weights: Weights | None) -> dict[int, list[str]]:
        """flow_id -> danh sách nút từ gs nguồn tới gs đích.
        Luồng không tìm được đường thì bỏ ra khỏi kết quả."""
        ...


class WeightPolicy(Protocol):
    def decide(self, state: dict, requests: list[ServiceRequest],
               history: list[EpochRecord]) -> tuple[Weights, dict]:
        """Trả về (weights, info). info chứa: latency_ms, fallback, reasoning, retrieved_ids.
        Tùy chọn info["queue_priority"]: dict[ServiceType, int] = lớp ưu tiên hàng đợi của từng
        dịch vụ (0 = cao nhất) áp dụng tới chu kỳ sau; thiếu khóa ⇒ engine dùng config
        (queue.priority). Luồng có request.priority khác None thì dùng giá trị đó."""
        ...
