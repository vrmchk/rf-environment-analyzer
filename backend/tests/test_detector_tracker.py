import numpy as np
import pytest

from rfea_backend.dsp.detector import DetectionSmoother, DetectorConfig, detect
from rfea_backend.dsp.tracker import Tracker, TrackerConfig, iou


def row_with(signals: list[tuple[int, int]], level: float = 20.0) -> np.ndarray:
    p = np.zeros(1024)
    for k1, k2 in signals:
        p[k1 : k2 + 1] = level
    return p


def test_detect_finds_intervals_bridges_gaps_and_drops_spikes() -> None:
    p = row_with([(100, 120), (123, 130), (500, 501), (800, 850)])
    noise, intervals = detect(p, DetectorConfig(gamma_db=6))
    assert noise == 0
    # 100-120 and 123-130 are 2 free bins apart -> one signal; 500-501 is a spike
    assert intervals == [(100, 130), (800, 850)]


def test_detect_respects_threshold() -> None:
    p = row_with([(100, 120)], level=5.0)
    assert detect(p, DetectorConfig(gamma_db=6))[1] == []
    assert detect(p, DetectorConfig(gamma_db=3))[1] == [(100, 120)]


def test_detect_drops_side_lobes_of_a_strong_neighbor() -> None:
    p = row_with([(200, 260)], level=30.0)
    p[240 + 30 : 240 + 36] = 12.0  # 10 bins past the main lobe, 18 dB weaker: side lobe
    p[600:620] = 12.0  # equally weak but far away: a signal of its own
    p[160:180] = 12.0  # 20 bins away, closer than the strong one's width: also a signal
    assert detect(p, DetectorConfig(gamma_db=6))[1] == [(160, 179), (200, 260), (600, 619)]
    # the rule before: anything within the strong neighbor's width was a side lobe
    old = DetectorConfig(gamma_db=6, sidelobe_gap=None)
    assert detect(p, old)[1] == [(200, 260), (600, 619)]


def test_smoothing_joins_a_flickering_signal() -> None:
    rng = np.random.default_rng(0)
    cfg = DetectorConfig(gamma_db=3, merge_gap=2, smooth_rows=4, smooth_bins=5)
    sm = DetectionSmoother(cfg)
    raw_pieces, smooth_pieces = [], []
    for _ in range(12):
        p = rng.normal(0, 0.6, 1024)  # noise in dB around 0
        p[300:340] = 3.5 + rng.normal(0, 2.5, 40)  # weak signal, bins dip below 3 dB
        raw = DetectorConfig(gamma_db=3, merge_gap=2, smooth_bins=1)
        raw_pieces.append(len(detect(p, raw)[1]))
        smooth_pieces.append(len(detect(sm(p), cfg)[1]))
    assert sum(n > 1 for n in raw_pieces) >= 8  # raw rows mostly break the signal up
    assert sum(n == 1 for n in smooth_pieces) >= 10  # smoothed rows keep it whole


def test_iou() -> None:
    assert iou((0, 9), (0, 9)) == 1
    assert iou((0, 9), (5, 14)) == pytest.approx(5 / 15)
    assert iou((0, 9), (20, 29)) == 0


def test_tracker_follows_a_signal_and_closes_it_after_the_gap() -> None:
    tr = Tracker(TrackerConfig(rho=0.5, max_gap=2, min_rows=3))
    tr.update(0, [(100, 120)])
    [t] = tr.active.values()
    assert not tr.confirmed(t)
    tr.update(1, [(101, 121)])
    tr.update(2, [(100, 119), (600, 640)])  # a second signal appears
    assert tr.confirmed(t) and t.rows_seen == 3
    assert len(tr.active) == 2
    closed = []
    for row in range(3, 7):
        closed += tr.update(row, [(600, 640)])
    assert [c.id for c in closed] == [t.id]  # missed rows 3, 4, 5 > max_gap = 2
    assert list(tr.active) == [2]


def test_tracker_opens_a_new_track_when_overlap_is_small() -> None:
    tr = Tracker(TrackerConfig(rho=0.5))
    tr.update(0, [(100, 120)])
    tr.update(1, [(115, 140)])  # IoU 6/41 < 0.5
    assert sorted(tr.active) == [1, 2]


def confirmed_tracker(*bounds: tuple[int, int], **cfg) -> Tracker:
    tr = Tracker(TrackerConfig(rho=0.5, max_gap=1, min_rows=3, **cfg))
    for row in range(3):
        tr.update(row, list(bounds))
    return tr


def test_neighbors_merged_into_one_interval_keep_their_tracks() -> None:
    tr = confirmed_tracker((100, 300), (310, 340))  # a wide signal and a narrow neighbor
    wide, narrow = tr.active.values()
    for row in range(3, 8):  # their intervals merge for longer than max_gap
        assert tr.update(row, [(100, 340)]) == []
    assert list(tr.active) == [wide.id, narrow.id]  # no third track for the merged interval
    assert wide.box() == (100, 300) and narrow.box() == (310, 340)  # bounds kept
    assert (wide.last_row, narrow.last_row) == (7, 7)
    tr.update(8, [(100, 300), (310, 340)])
    assert (wide.box(), narrow.box()) == ((100, 300), (310, 340))


def test_a_merged_interval_is_cut_and_the_neighbor_gets_its_track() -> None:
    tr = confirmed_tracker((100, 200))
    [t] = tr.active.values()
    # a neighbor appears right next to it and the two merge (IoU 101/201 >= rho)
    for row in range(3, 6):
        assert tr.update(row, [(100, 300)]) == []
        assert t.box() == (100, 200) and t.last_row == row  # continued, bounds kept
    [_, neighbor] = tr.active.values()  # opened on the part outside the track, row 3
    assert neighbor.box() == (201, 300) and tr.confirmed(neighbor)
    # before: the track took the merged bounds, the neighbor had no track
    old = confirmed_tracker((100, 200), max_widen=None, split=False, median=False)
    old.update(3, [(100, 300)])
    assert [(x.k1, x.k2) for x in old.active.values()] == [(100, 300)]


def test_a_part_that_is_a_side_lobe_of_the_track_opens_nothing() -> None:
    p = row_with([(100, 200)], level=30.0)
    p[201:260] = 12.0  # merged into the interval, 18 dB weaker: the track's side lobe
    tr = confirmed_tracker((100, 200))
    tr.update(3, [(100, 259)], p, 0.0)
    assert len(tr.active) == 1
    p[201:260] = 25.0  # a neighbor of comparable strength
    tr.update(4, [(100, 259)], p, 0.0)
    assert len(tr.active) == 2


def test_containment_tolerates_an_interval_a_little_narrower_than_the_track() -> None:
    # merged with a wide neighbor, the interval starts 2 bins inside the track (IoU < rho)
    tr = confirmed_tracker((100, 200))
    t = tr.active[1]
    tr.update(3, [(102, 400)])
    assert t.box() == (100, 200) and t.last_row == 3
    assert [x.box() for x in tr.active.values()] == [(100, 200), (201, 400)]
    strict = confirmed_tracker((100, 200), contain_share=1.0)
    strict.update(3, [(102, 400)])
    assert [x.box() for x in strict.active.values()] == [(100, 200), (102, 400)]


def test_bounds_are_the_median_over_rows() -> None:
    tr = confirmed_tracker((100, 200))
    t = tr.active[1]
    tr.update(3, [(100, 200)])
    tr.update(4, [(110, 160)])  # the last row of a fading signal
    assert (t.k1, t.k2) == (110, 160) and t.box() == (100, 200)
    tr.update(5, [(100, 160)])  # IoU with the box 61/101; with the last row it would be 51/101
    assert t.last_row == 5


def test_pieces_of_a_new_signal_are_not_kept_by_containment() -> None:
    tr = Tracker(TrackerConfig(rho=0.5, max_gap=1, min_rows=3))
    tr.update(0, [(100, 120), (140, 160)])  # a wide signal first seen in two pieces
    for row in range(1, 4):
        tr.update(row, [(100, 300)])
    assert [(t.k1, t.k2) for t in tr.active.values()] == [(100, 300)]


def test_tracker_accumulates_power_for_bandwidth() -> None:
    tr = Tracker()
    p = row_with([(100, 120)])
    tr.update(0, [(100, 120)], p, 0.0)
    tr.update(1, [(100, 120)], p, 0.0)
    [t] = tr.active.values()
    assert t.noise_sum == pytest.approx(2.0)
    assert t.power_sum[110] == pytest.approx(200.0)
