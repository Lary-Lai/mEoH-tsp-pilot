"""Common terminal selection from a complete evaluated-candidate history."""
from dataclasses import dataclass
from math import isfinite
from typing import Iterable

import numpy as np

from meoh_adapter import front_indices


@dataclass(frozen=True)
class Evaluation:
    candidate_id: str
    gap: float
    seconds: float


def freeze(history: Iterable[Evaluation], capacity: int = 3) -> dict:
    """Return the full front and up to capacity distinct objective points.

    Both objectives are minimized. A single slot goes to the quality endpoint.
    The history must contain one aggregated objective pair per candidate.
    """
    if capacity < 1:
        raise ValueError('Capacity must be positive')
    by_id = {}
    for row in history:
        if not row.candidate_id or not isfinite(row.gap) or not isfinite(row.seconds) or row.seconds <= 0:
            raise ValueError(f'Invalid evaluation: {row}')
        if by_id.setdefault(row.candidate_id, row) != row:
            raise ValueError(f'Conflicting evaluations: {row.candidate_id}')
    if not by_id:
        return {'front': [], 'quality_endpoint': None, 'speed_endpoint': None, 'selected': []}

    rows = sorted(by_id.values(), key=lambda r: (r.gap, r.seconds, r.candidate_id))
    objectives = np.asarray([(r.gap, r.seconds) for r in rows])
    front = [rows[i] for i in front_indices(objectives)]
    distinct = {}
    for row in front:
        distinct.setdefault((row.gap, row.seconds), row)
    available = list(distinct.values())
    quality = available[0]
    speed = min(available, key=lambda r: (r.seconds, r.gap, r.candidate_id))
    selected = [quality]
    if capacity > 1 and speed != quality:
        selected.append(speed)
    if len(selected) < capacity:
        scales = np.ptp(np.asarray(list(distinct)), axis=0)
        scales[scales == 0] = 1

        def distance(a, b):
            return float(np.hypot((a.gap - b.gap) / scales[0], (a.seconds - b.seconds) / scales[1]))

        remaining = [row for row in available if row not in selected]
        while remaining and len(selected) < capacity:
            winner = min(remaining, key=lambda row: (-min(distance(row, other) for other in selected),
                                                     row.gap, row.seconds, row.candidate_id))
            selected.append(winner)
            remaining.remove(winner)
    return {'front': [row.candidate_id for row in front],
            'quality_endpoint': quality.candidate_id, 'speed_endpoint': speed.candidate_id,
            'selected': [row.candidate_id for row in selected]}
