"""Tracking detected intervals between rows (thesis (3.11)).

A track's bounds are the median of the interval bounds it took, row by row (Track.box):
a frame does not jump with one row (a signal fading out, a skirt bridged in, a weak signal
broken into pieces), and intervals are matched against these bounds.

Neighboring signals whose intervals merge in some rows (the detector bridges gaps of up to
merge_gap bins) are separated first. An interval that contains (holds at least
`contain_share` of the bins of) two or more confirmed tracks, or one and is more than
`max_widen` times its width, is cut: the tracks are continued with their own bounds, the
parts outside them go on as intervals of their own (the neighbor's signal, which gets its
track instead of waiting until the merge ends), the bridges between the tracks are dropped,
and so are parts at least `sidelobe_db` weaker than the track next to them (its side lobes,
as in detector.py).

Then an interval joins the active track with the largest frequency IoU, if that IoU >= rho
(one interval per track, best pairs first). A confirmed track does not take an interval
more than `max_widen` times its width (bounds kept), and a confirmed track left without an
interval is still continued when an interval of the row contains it. An interval that
matched no track opens a new track unless it contains a confirmed track. A track that gets
no interval for more than `max_gap` rows is closed. Tracks seen in fewer than `min_rows`
rows are noise: they are not shown and do not go to the event log.
"""

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np


class TrackState(StrEnum):
    OBSERVING = "observing"
    IDENTIFIED = "identified"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class TrackerConfig:
    rho: float = 0.5
    max_gap: int = 5  # rows (0.25 s at 20 rows/s)
    min_rows: int = 3
    max_widen: float | None = 1.5  # None: a track always takes its interval's bounds
    contain_share: float = 0.9  # share of a track's bins an interval must hold to contain it
    split: bool = True  # cut a merged interval at the confirmed tracks it holds
    median: bool = True  # match against the median bounds (Track.box), not the last row's
    min_bins_piece: int = 3  # narrower parts of a cut interval are dropped
    sidelobe_db: float | None = 10.0  # a part this much weaker than the track next to it is
    # its side lobe (as in detector.py); None: parts are not checked


@dataclass
class Track:
    id: int
    k1: int  # current interval, inclusive bins
    k2: int
    first_row: int
    last_row: int
    rows_seen: int = 1
    missed: int = 0
    state: TrackState = TrackState.OBSERVING
    label: str | None = None  # class name once decided
    confidence: float | None = None
    n_frames: int = 0
    power_sum: np.ndarray | None = field(default=None, repr=False)  # linear, over rows
    noise_sum: float = 0.0  # linear noise level summed over the same rows
    k1s: list[int] = field(default_factory=list, repr=False)  # bounds it took, row by row
    k2s: list[int] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.k1s.append(self.k1)
        self.k2s.append(self.k2)

    def box(self) -> tuple[int, int]:
        """Median bounds over the rows it took an interval's bounds in (drawn and matched)."""
        return int(np.median(self.k1s)), int(np.median(self.k2s))


def iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter
    return inter / union


def contains(outer: tuple[int, int], inner: tuple[int, int], share: float = 1.0) -> bool:
    """At least `share` of the inner interval's bins lie inside the outer one."""
    inter = max(0, min(outer[1], inner[1]) - max(outer[0], inner[0]) + 1)
    return inter >= share * (inner[1] - inner[0] + 1)


class Tracker:
    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        self.active: dict[int, Track] = {}
        self._next_id = 1

    def update(
        self,
        row: int,
        intervals: list[tuple[int, int]],
        p_db: np.ndarray | None = None,
        noise_db: float | None = None,
    ) -> list[Track]:
        """Match the row's intervals; returns the tracks closed in this row."""
        box = {tid: t.box() if self.cfg.median else (t.k1, t.k2)
               for tid, t in self.active.items()}  # fmt: skip
        matched_tracks: set[int] = set()
        if self.cfg.split:
            intervals = self._split(intervals, box, row, p_db, noise_db, matched_tracks)
        pairs = sorted(
            ((iou(box[tid], iv), tid, j) for tid, t in self.active.items()
             for j, iv in enumerate(intervals)),
            reverse=True,
        )  # fmt: skip
        matched_intervals: set[int] = set()
        holders: set[int] = set()  # intervals that hold a confirmed track with its own bounds
        for score, tid, j in pairs:
            if score < self.cfg.rho:
                break
            if tid in matched_tracks or j in matched_intervals:
                continue
            t = self.active[tid]
            k1, k2 = intervals[j]
            if (
                self.cfg.max_widen is not None
                and self.confirmed(t)
                and k2 - k1 + 1 > self.cfg.max_widen * (box[tid][1] - box[tid][0] + 1)
            ):
                # merged with a neighbor in this row: bounds kept, the interval opens nothing
                self._continue(t, row, p_db, noise_db)
                matched_tracks.add(tid)
                holders.add(j)
                continue
            t.k1, t.k2 = k1, k2
            t.k1s.append(k1)
            t.k2s.append(k2)
            self._continue(t, row, p_db, noise_db)
            matched_tracks.add(tid)
            matched_intervals.add(j)
        for tid, t in self.active.items():
            if not self.confirmed(t):  # pieces of a signal still taking shape are not kept
                continue
            inside = [j for j, iv in enumerate(intervals)
                      if contains(iv, box[tid], self.cfg.contain_share)]  # fmt: skip
            holders.update(inside)
            if inside and tid not in matched_tracks:
                self._continue(t, row, p_db, noise_db)  # bounds kept
                matched_tracks.add(tid)
        for j, (k1, k2) in enumerate(intervals):
            if j not in matched_intervals and j not in holders:
                t = Track(self._next_id, k1, k2, row, row)
                self._accumulate(t, p_db, noise_db)
                self.active[t.id] = t
                self._next_id += 1
        closed = []
        for tid in list(self.active):
            t = self.active[tid]
            if tid not in matched_tracks and t.first_row != row:
                t.missed += 1
                if t.missed > self.cfg.max_gap:
                    closed.append(self.active.pop(tid))
        return closed

    def _split(self, intervals: list[tuple[int, int]], box: dict[int, tuple[int, int]], row: int,
               p_db: np.ndarray | None, noise_db: float | None,
               held: set[int]) -> list[tuple[int, int]]:  # fmt: skip
        """Cut intervals that contain two or more confirmed tracks, or one track and much
        more (max_widen times its width).

        Such an interval is those tracks merged with a neighbor: the tracks are continued
        with their own bounds (added to `held`), the parts of the interval outside them
        go on as intervals of their own (a neighbor's signal), the bridges between two
        held tracks are dropped. Parts narrower than min_bins are dropped.
        """
        widen = self.cfg.max_widen or 1.0
        out = []
        for k1, k2 in intervals:
            inside = sorted((t for t in self.active.values() if t.id not in held
                             and self.confirmed(t)
                             and contains((k1, k2), box[t.id], self.cfg.contain_share)),
                            key=lambda t: box[t.id])  # fmt: skip
            covered = sum(box[t.id][1] - box[t.id][0] + 1 for t in inside)
            if not inside or (len(inside) == 1 and k2 - k1 + 1 <= widen * covered):
                out.append((k1, k2))
                continue
            for t in inside:
                self._continue(t, row, p_db, noise_db)  # bounds kept
                held.add(t.id)
            first, last = box[inside[0].id], box[inside[-1].id]
            edges = [(k1, first[0] - 1, first), (last[1] + 1, k2, last)]
            out += [(a, b) for a, b, tb in edges if b - a + 1 >= self.cfg.min_bins_piece
                    and not self._side_lobe(p_db, (a, b), tb)]  # fmt: skip
        return out

    def _side_lobe(self, p_db: np.ndarray | None, part: tuple[int, int],
                   track: tuple[int, int]) -> bool:  # fmt: skip
        if p_db is None or self.cfg.sidelobe_db is None:
            return False
        peak = float(p_db[part[0] : part[1] + 1].max())
        return float(p_db[track[0] : track[1] + 1].max()) - peak >= self.cfg.sidelobe_db

    def confirmed(self, t: Track) -> bool:
        """Seen in enough rows to be a signal rather than a noise spike."""
        return t.rows_seen >= self.cfg.min_rows

    def close_all(self) -> list[Track]:
        closed = list(self.active.values())
        self.active.clear()
        return closed

    def _continue(self, t: Track, row: int, p_db: np.ndarray | None, noise_db: float | None):
        t.last_row, t.missed = row, 0
        t.rows_seen += 1
        self._accumulate(t, p_db, noise_db)

    @staticmethod
    def _accumulate(t: Track, p_db: np.ndarray | None, noise_db: float | None) -> None:
        if p_db is None or noise_db is None:
            return
        p = 10 ** (p_db / 10)
        t.power_sum = p if t.power_sum is None else t.power_sum + p
        t.noise_sum += 10 ** (noise_db / 10)
