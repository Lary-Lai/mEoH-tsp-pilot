from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_adaptive_refinement_directed_screen as directed

p = directed.prior
out = directed.OUT.with_name('20261207_质量速度两端独立配对')
out.mkdir(exist_ok=True)
plan_file = out / 'protocol.json'
state = out / 'state.json'
plan = p.read(directed.PLAN)
assert p.read(directed.OUT / 'state.json')['status'] == 'completed'
quality = plan['controls']['double_repair']
speed = plan['controls']['prior_pareto']
ids = [quality, speed]
cases = plan['maps']['holdout']
plan['endpoint_test'] = {'quality': quality, 'speed': speed, 'maps': 24,
                         'quality_min_pp': .25, 'speed_min_saving': .10,
                         'require_paired_ci_direction': True}
for f in (Path(__file__), directed.PLAN, directed.OUT / 'summary.json'):
    plan['files'][str(f)] = p.sha(f)
if not plan_file.exists():
    p.write(plan_file, plan)
assert p.read(plan_file) == plan
p.base.timing.verify(plan)
p.search.OUT, p.search.PLAN = out, plan_file
p.segmented.POLICY = plan_file
p.segmented.pinned.set_process_core(p.CORE)
p.screen.previous.set_highqos()
p.base.previous.engine.source = lambda cid: Path(plan['references'][cid])
solve, aco = p.base.previous.search.old.roco.old.fd.fc.setup()
p.torch.set_num_threads(plan['torch_threads'])
models = {cid:p.base.previous.engine.model(cid) for cid in plan['references']}
p.write(state, {'status':'running','completed_batches':0,'api_calls':0})
try:
    with p.np.load(directed.DATA, allow_pickle=False) as archive:
        meter = directed.Measurements(archive, plan, solve, aco, models)
        records = {cid:[] for cid in ids}
        for i in range(6):
            rows = meter.evaluate(out / 'holdout', cases[4*i:4*i+4], ids, plan['configs'], 8*i)
            for cid in ids:
                records[cid].extend(rows[cid])
            p.write(state, {'status':'running','completed_batches':i+1,'api_calls':0})
            print(f'Batch {i+1}: 16 timings accepted.', flush=True)
    metrics = p.pilot.metric_rows(records, {c['id']:c for c in cases})
    assert len(metrics) == 96
    scores = p.pilot.metrics(metrics, ids)
    assert all(p.pilot.valid(scores[cid]) for cid in ids)
    def values(cid, key):
        return p.np.array([p.np.mean([r[key] for r in metrics
                          if r['candidate']==cid and r['map']==c['id']]) for c in cases])
    draws = p.base.bootstrap(cases, plan)
    q = p.runner.stats(values(speed,'Q')-values(quality,'Q'), draws)
    t = p.runner.stats(values(speed,'T'), draws, values(quality,'T'))
    passed = q['estimate'] >= .25 and q['ci95'][0] > 0 and t['estimate'] <= .90 and t['ci95'][1] < 1
    p.runner.csv_atomic(out/'per_seed.csv', metrics)
    p.write(out/'summary.json', {'quality':quality,'speed':speed,'scores':scores,
            'quality_gain_pp':q,'speed_time_ratio':t,'practical_tradeoff':bool(passed),'api_calls':0})
    p.write(state, {'status':'completed','measurements':96,'practical_tradeoff':bool(passed),'api_calls':0})
except InterruptedError as e:
    p.write(state, {**p.read(state),'status':'paused','reason':str(e)})
