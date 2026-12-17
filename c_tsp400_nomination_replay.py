"""Replay the frozen TSP400 nomination rules from complete, paired historical records."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_tsp400_nomination_rule_comparison as study

p, np = study.p, study.p.np
OUT = study.OUT.with_name('20261214_TSP400_提名规则历史回放')
REPETITIONS = 2000
SEED = 2606121401


def load():
    online = study.prior.ROOT / 'online'
    online_plan = online / 'protocol.json'
    frozen_path = online / 'frozen_finalists.json'
    online_summary = p.read(online / 'summary.json')
    development_summary = p.read(study.OUT / 'summary.json')
    development_freeze = p.read(study.OUT / 'frozen_nominees.json')
    archived = p.read(online_plan)
    latest = p.read(study.PLAN)
    assert p.sha(online_plan) == online_summary['protocol_sha256']
    assert p.sha(frozen_path) == online_summary['frozen_sha256']
    assert p.sha(study.PLAN) == development_summary['protocol_sha256']
    assert latest['pair_gates'] == archived['pair_gates']
    frozen = p.read(frozen_path)['configs']
    ids = [study.START, *sorted(frozen)]
    assert ids == latest['ids']
    assert all(latest['configs'][cid] == config for cid, config in frozen.items())
    sources = [('online', online/'holdout_per_seed.csv', online/'cases.npz', archived['maps']['holdout'])]
    for panel in study.PANELS:
        path = study.OUT/panel/'per_seed.csv'
        assert p.sha(path) == development_freeze['panels_sha256'][panel]
        cases = [case for name, batch in latest['maps'].items() if name.startswith(panel) for case in batch]
        sources.append((panel, path, study.DATA, cases))

    provenance, maps, values, source_groups = {}, [], [], defaultdict(list)
    for source, path, archive_path, cases in sources:
        with path.open(encoding='utf-8-sig', newline='') as file:
            records = list(csv.DictReader(file))
        keyed = {(r['candidate'], r['mode'], r['map'], int(r['seed'])): r for r in records}
        assert len(records) == len(keyed) == len(cases)*len(ids)*4
        provenance[str(path)] = {'sha256': p.sha(path), 'records': len(records)}
        with np.load(archive_path, allow_pickle=False) as archive:
            for case in cases:
                name, dist, seeds = (case[x] for x in ('id', 'dist', 'solver_seeds'))
                digest = p.base.fingerprint(archive[name])
                assert digest == case['coordinate_sha256'] and len(set(seeds)) == 2
                source_groups[dist, source].append(len(maps))
                maps.append({'source': source, 'id': name, 'dist': dist, 'sha256': digest})
                vectors = []
                for cid in ids:
                    per_mode = {}
                    for mode in ('fast', 'quality'):
                        rows = [keyed[cid, mode, name, seed] for seed in seeds]
                        assert all(r['dist'] == dist and r['failure'].lower() == 'false' for r in rows)
                        per_mode[mode] = {key: np.mean([float(r[key]) for r in rows])
                                          for key in ('return_seconds', 'Q', 'H')}
                    fast, quality = per_mode['fast'], per_mode['quality']
                    vectors.append([fast['return_seconds'], fast['Q'], fast['H'], quality['Q']])
                values.append(vectors)
    assert len({case['sha256'] for case in maps}) == len(maps) == 48
    assert Counter(case['dist'] for case in maps) == dict.fromkeys(p.base.DIST, 12)
    values = np.asarray(values)
    assert np.isfinite(values).all() and (values[:, :, 0] > 0).all()
    return ids, latest, provenance, maps, values, source_groups, development_freeze['nominees']


def comparisons(ids, values, indices):
    ref, *candidates = values[indices].mean(axis=0)
    return {'comparisons': {cid: {
        'speed_saving': {'estimate': 1-row[0]/ref[0]},
        'fast_quality_loss_pp': {'estimate': row[1]-ref[1]},
        'fast_hit_loss_pp': {'estimate': 100*(ref[2]-row[2])},
        'two_second_quality_loss_pp': {'estimate': row[3]-ref[3]},
    } for cid, row in zip(ids[1:], candidates)}}


def splits(groups, rng, by_source):
    panel_a, panel_b, reserved = [], [], []
    for dist in p.base.DIST:
        bins = [groups[dist, src] for src in ('online', *study.PANELS)]
        for indices in (bins if by_source else [sum(bins, [])]):
            shuffled = rng.sample(indices, len(indices))
            n = 1 if by_source else 3
            panel_a.extend(shuffled[:n])
            panel_b.extend(shuffled[n:2*n])
            reserved.extend(shuffled[2*n:])
    assert len(panel_a) == len(panel_b) == 12 and len(reserved) == 24
    return panel_a, panel_b, reserved


def replay(ids, plan, values, groups, by_source):
    rng = random.Random(SEED + by_source)
    rows = []
    for trial in range(REPETITIONS):
        a, b, reserved = splits(groups, rng, by_source)
        panels = {name: comparisons(ids, values, indices) for name, indices in zip(study.PANELS, (a, b))}
        picks, _ = study.nominate(panels, comparisons(ids, values, a+b), plan)
        holdback = comparisons(ids, values, reserved)['comparisons']
        row = {'trial': trial+1, **picks, 'panel_a': a, 'panel_b': b, 'holdback': reserved}
        for rule, cid in picks.items():
            row.update({f'{rule}_{key}': float(metric['estimate']) for key, metric in holdback.get(cid, {}).items()})
        rows.append(row)
    counts = Counter((row['pooled'], row['consistent']) for row in rows)
    return rows, {'trials': len(rows), 'disagreements': sum(n for (a, b), n in counts.items() if a != b),
                  'different_candidate_pairs': sum(n for (a, b), n in counts.items()
                                                  if a != b and study.START not in (a, b)),
                  'pairs': [{'pooled': a, 'consistent': b, 'count': n} for (a, b), n in counts.most_common()]}


def main():
    ids, plan, provenance, maps, values, groups, original = load()
    OUT.mkdir(exist_ok=True)
    a = [i for i, m in enumerate(maps) if m['source'] == 'panel_a']
    b = [i for i, m in enumerate(maps) if m['source'] == 'panel_b']
    panels = {name: comparisons(ids, values, indices) for name, indices in zip(study.PANELS, (a, b))}
    reconstructed, _ = study.nominate(panels, comparisons(ids, values, a+b), plan)
    assert reconstructed == original
    protocol = {'repetitions_per_design': REPETITIONS, 'seed': SEED, 'ids': ids, 'maps': maps,
                'sources': provenance, 'pair_gates': plan['pair_gates'], 'nomination': plan['nomination'],
                'script_sha256': p.sha(__file__), 'original_pair': original,
                'designs': ['distribution_balanced', 'distribution_and_source_balanced'], 'api_calls': 0}
    if (OUT/'protocol.json').exists():
        assert p.read(OUT/'protocol.json') == protocol
    else:
        p.write(OUT/'protocol.json', protocol)
    report = {}
    for name, by_source in zip(protocol['designs'], (False, True)):
        rows, report[name] = replay(ids, plan, values, groups, by_source)
        p.write(OUT/f'{name}.json', rows)
        print(name, report[name], flush=True)
    p.write(OUT/'summary.json', {**report, 'protocol_sha256': p.sha(OUT/'protocol.json'),
                               'status': 'completed', 'api_calls': 0, 'solver_calls': 0})


if __name__ == '__main__':
    main()
