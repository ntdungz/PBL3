"""Hàng đợi ưu tiên chặt ở mức sim/queue_model.py."""
from __future__ import annotations

import numpy as np
import pytest

from sim.queue_model import _step_fifo, _step_priority, step_queues

L, DT, R = 12_000.0, 1.0, 12_000.0 * 100        # dịch vụ 100 gói/khe/cạnh


def _rand_case(rng, n_e=12, n_f=40, max_len=5, cap=300.0, scale=150.0):
    paths = [rng.choice(n_e, size=rng.integers(1, max_len + 1), replace=False) for _ in range(n_f)]
    offered = rng.uniform(0, scale, n_f)
    rate = rng.uniform(0.5, 1.5, n_e) * R
    dist = rng.uniform(1e5, 3e6, n_e)
    q = rng.uniform(0, cap, n_e)
    return paths, offered, rate, dist, q, cap


def _same(a, b, exact=True):
    for k in ("delivered_pkts", "lost_pkts", "delay_s", "accepted_pkts_entry", "edge_overflow_pkts"):
        x, y = getattr(a, k), getattr(b, k)
        if exact:
            assert np.array_equal(x, y), k
        else:
            np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-6, err_msg=k)


@pytest.mark.parametrize("seed", range(5))
def test_single_class_is_bit_identical_to_fifo(seed) -> None:
    """Mọi luồng cùng một lớp (dù n_classes = 3) ⇒ đúng từng bit với FIFO gốc."""
    rng = np.random.default_rng(seed)
    paths, offered, rate, dist, q, cap = _rand_case(rng)
    q_fifo = q.copy()
    r0 = step_queues(q_fifo, cap, rate, dist, L, DT, paths, offered, 3)
    for k in range(3):
        q_tot = q.copy()
        qbc = np.zeros((len(q), 3))
        qbc[:, k] = q
        r1 = step_queues(q_tot, cap, rate, dist, L, DT, paths, offered, 3,
                         flow_class=np.full(len(paths), k), queue_by_class=qbc)
        _same(r0, r1, exact=True)
        assert np.array_equal(q_tot, q_fifo) and np.array_equal(qbc[:, k], q_fifo)
        assert not np.delete(qbc, k, axis=1).any()


@pytest.mark.parametrize("seed", range(5))
def test_general_path_one_class_matches_fifo(seed) -> None:
    """Đường tổng quát với C = 1 cho cùng kết quả FIFO (sai số dấu phẩy động)."""
    rng = np.random.default_rng(seed)
    paths, offered, rate, dist, q, cap = _rand_case(rng)
    q_fifo = q.copy()
    r0 = _step_fifo(q_fifo, cap, rate, dist, L, DT, paths, offered, 3)
    q_tot, qbc = q.copy(), q[:, None].copy()
    r1 = _step_priority(q_tot, qbc, cap, rate, dist, L, DT, paths, offered, 3,
                        np.zeros(len(paths), dtype=np.int64))
    _same(r0, r1, exact=False)
    np.testing.assert_allclose(q_tot, q_fifo, atol=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_priority_conservation_and_bounds(seed) -> None:
    rng = np.random.default_rng(seed)
    paths, offered, rate, dist, q, cap = _rand_case(rng, scale=400.0)
    qbc = rng.dirichlet(np.ones(3), size=len(q)) * q[:, None]
    q_tot = qbc.sum(axis=1)
    cls = rng.integers(0, 3, len(paths))
    res = step_queues(q_tot, cap, rate, dist, L, DT, paths, offered, 3, cls, qbc)
    np.testing.assert_allclose(res.delivered_pkts + res.lost_pkts, offered, atol=1e-6)
    assert (res.delivered_pkts >= -1e-9).all() and (res.lost_pkts >= -1e-9).all()
    assert (qbc >= 0).all() and (qbc.sum(axis=1) <= cap + 1e-6).all()
    np.testing.assert_allclose(q_tot, qbc.sum(axis=1))


def test_strict_priority_protects_high_class() -> None:
    """Hai luồng cùng một cạnh quá tải: lớp 0 không mất, lớp 1 chịu hết phần tràn, trễ lớp 0 nhỏ hơn."""
    paths = [np.array([0]), np.array([0])]
    offered = np.array([80.0, 300.0])                 # dịch vụ 100, cap 50 ⇒ tràn 230
    q_tot, qbc = np.zeros(1), np.zeros((1, 2))
    res = step_queues(q_tot, 50.0, np.full(1, R), np.zeros(1), L, DT, paths, offered, 3,
                      np.array([0, 1]), qbc)
    assert res.lost_pkts[0] == pytest.approx(0.0)
    assert res.lost_pkts[1] == pytest.approx(230.0)
    assert qbc[0, 0] == pytest.approx(0.0) and qbc[0, 1] == pytest.approx(50.0)
    assert res.delay_s[0] < res.delay_s[1]
    # FIFO cùng tình huống: chia đều theo tỉ lệ đóng góp
    q_f = np.zeros(1)
    rf = step_queues(q_f, 50.0, np.full(1, R), np.zeros(1), L, DT, paths, offered, 3)
    assert rf.lost_pkts[0] > 0


def test_high_class_drops_only_when_it_alone_overflows() -> None:
    paths = [np.array([0]), np.array([0])]
    offered = np.array([200.0, 50.0])                 # lớp 0 tự vượt 100 + 50
    q_tot, qbc = np.zeros(1), np.zeros((1, 2))
    res = step_queues(q_tot, 50.0, np.full(1, R), np.zeros(1), L, DT, paths, offered, 3,
                      np.array([0, 1]), qbc)
    assert res.lost_pkts[1] == pytest.approx(50.0)    # lớp thấp rơi hết trước
    assert res.lost_pkts[0] == pytest.approx(50.0)    # còn tràn 50 thì lớp 0 chịu


def test_old_low_class_backlog_is_not_pushed_out() -> None:
    """Không đẩy gói cũ ra: hàng đợi đầy lớp 1 ⇒ gói mới lớp 0 chỉ vào được phần đã phục vụ."""
    paths = [np.array([0])]
    q_tot, qbc = np.array([50.0]), np.array([[0.0, 50.0]])
    res = step_queues(q_tot, 50.0, np.full(1, R), np.zeros(1), L, DT, paths, np.array([200.0]), 3,
                      np.array([0]), qbc)
    # phục vụ 100 (lớp 0 trước) ⇒ còn 100 lớp 0 + 50 lớp 1 = 150 > 50 ⇒ rơi 100 gói mới lớp 0
    assert res.lost_pkts[0] == pytest.approx(100.0)
    assert qbc[0, 0] == pytest.approx(0.0) and qbc[0, 1] == pytest.approx(50.0)


def test_empty_step_drains_by_priority() -> None:
    q_tot, qbc = np.array([150.0]), np.array([[60.0, 90.0]])
    step_queues(q_tot, 300.0, np.full(1, R), np.zeros(1), L, DT, [], np.zeros(0), 3,
                np.zeros(0, dtype=np.int64), qbc)
    assert qbc[0, 0] == pytest.approx(0.0) and qbc[0, 1] == pytest.approx(50.0)
    assert q_tot[0] == pytest.approx(50.0)


def test_upstream_priority_loss_propagates() -> None:
    """Luồng lớp 1 bị rơi ở chặng 1 thì chặng 2 nhận ít hơn (vẫn bảo toàn)."""
    paths = [np.array([0, 1]), np.array([0])]
    offered = np.array([100.0, 100.0])
    q_tot, qbc = np.zeros(2), np.zeros((2, 2))
    res = step_queues(q_tot, 20.0, np.full(2, R), np.zeros(2), L, DT, paths, offered, 3,
                      np.array([1, 0]), qbc)
    assert res.lost_pkts[1] == pytest.approx(0.0)
    assert res.lost_pkts[0] == pytest.approx(80.0)
    assert res.accepted_pkts_entry[1] == pytest.approx(20.0)   # chặng 2 của luồng 0
