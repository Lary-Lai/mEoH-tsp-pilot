"""Adapt bounded RoCo scoring configurations to the upstream MEoH population."""
from dataclasses import dataclass

import numpy as np


def front_indices(points):
    points = np.asarray(points)
    no_worse = (points[:, None] <= points[None, :]).all(axis=2)
    strictly_better = (points[:, None] < points[None, :]).any(axis=2)
    return np.flatnonzero(~(no_worse & strictly_better).any(axis=0))


class NonDominatedSorting:
    def do(self, points, *, only_non_dominated_front):
        assert only_non_dominated_front
        return front_indices(points)


@dataclass(frozen=True)
class Function:
    name: str
    score: tuple
    entire_code: frozenset

    def __str__(self):
        return self.name


def calc_syntax_match(references, candidate, language):
    """Evaluate similarity over active operator groups, ignoring numeric magnitudes."""
    assert language == 'python' and len(references) == 1
    reference = references[0]
    return len(reference & candidate) / len(reference | candidate)


def structure(params):
    parts = {'distance', 'rank', params['style']}
    parts.add('min_rank' if not params['rank_blend'] else 'blended_rank')
    if params['density_power']:
        parts.add('density')
    if params['far_floor']:
        parts.add('floor')
    return frozenset(parts)


def select(ids, objectives, structures, size):
    from vendor.meoh_population import Population

    points = np.asarray([objectives[cid] for cid in ids])
    quality = sorted(range(len(ids)), key=lambda i: (points[i, 0], ids[i]))
    normalized = (points - points.min(0)) / np.maximum(np.ptp(points, axis=0), 1e-12)
    remaining, pareto = list(range(len(ids))), []
    while len(pareto) < size:
        front = [remaining[i] for i in front_indices(points[remaining])]
        while front and len(pareto) < size:
            if pareto:
                index = max(front, key=lambda i: (min(np.linalg.norm(normalized[i] - normalized[j])
                                                       for j in pareto), -points[i, 0], ids[i]))
            else:
                index = min(front, key=lambda i: (points[i, 0], ids[i]))
            pareto.append(index)
            front.remove(index)
            remaining.remove(index)
    records = [Function(cid, tuple(-p), structures[cid]) for cid, p in zip(ids, points)]
    population = Population(size, pop=records[:-1])
    population.register_function(records[-1])
    assert len(population) == size
    assert {row.score for row in population.elitist} == {records[i].score for i in front_indices(points)}
    return {'quality_only': [ids[i] for i in quality[:size]], 'pareto': [ids[i] for i in pareto],
            'meoh': [row.name for row in population.population]}


def compatibility_check():
    from vendor.meoh_population import Population

    points = {'a': (1., 4.), 'b': (2., 2.), 'c': (4., 1.), 'dominated': (5., 5.)}
    styles = {cid: frozenset({'common', cid}) for cid in points}
    selected = select(list(points), points, styles, 3)
    assert 'dominated' not in selected['meoh']
    assert calc_syntax_match([styles['a']], styles['a'], 'python') == 1
    assert calc_syntax_match([styles['a']], styles['b'], 'python') < 1
    population = Population(3, pop=[Function(cid, tuple(-x for x in points[cid]), styles[cid])
                                    for cid in ('a', 'b', 'c')])
    state = np.random.get_state()
    np.random.seed(17)
    try:
        assert {population.selection().name for _ in range(100)} == {'a', 'b', 'c'}
    finally:
        np.random.set_state(state)
