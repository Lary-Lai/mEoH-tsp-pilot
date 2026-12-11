"""Measure disjoint parts of cached ACO selection without changing sampled routes."""
from collections import Counter, defaultdict
from pathlib import Path
import msvcrt
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from torch.distributions import Categorical
import c_constructor_pick_overhead as earlier

p = earlier.p
torch = p.torch
OUT = earlier.OUT.with_name('20261208_构造选点分项计时_零API')
PLAN, STATE = OUT/'protocol.json', OUT/'state.json'
PARTS = ('weights','sample','fallback_lookup','fallback_actual','bookkeeping')
stop = p.bind(p.stop,OUT=OUT)


def profiled(points,seed,spec,aco,ref,plan):
    totals = Counter()
    clock = time.perf_counter_ns

    class ProfileMoves(p.overhead.FastNearMoves):
        def pick_move(self,prev,mask,require_prob):
            start = clock()
            near = self.move_neighbors.index_select(0,prev)
            valid = mask.gather(1,near)
            weights = self.pheromone.flatten()[self.edge_indices.index_select(0,prev)]
            weights *= self.local_heuristic.index_select(0,prev)
            weights *= valid
            no_near = valid.amax(dim=1)==0
            weights[:,0].masked_fill_(no_near,1)
            if not require_prob:
                probabilities = weights / weights.sum(-1,keepdim=True)
            weighted = clock()
            if require_prob:
                distribution = Categorical(weights)
                selection = distribution.sample()
                log_probs = distribution.log_prob(selection)
            else:
                selection = torch.multinomial(probabilities,1,replacement=True).squeeze(1)
                log_probs = None
            sampled = clock()
            actions = near.gather(1,selection[:,None]).squeeze(1)
            gathered = clock()
            fallback = torch.where(no_near)[0]
            count = fallback.numel()
            located = clock()
            if count:
                other,other_probs = super(p.overhead.FastNearMoves,self).pick_move(
                    prev[fallback],mask[fallback],require_prob)
                actions[fallback] = other
                if require_prob:
                    log_probs[fallback] = other_probs
            repaired = clock()
            self.fallback_moves += count
            self.total_moves += len(prev)
            finished = clock()
            totals['weights'] += weighted-start
            totals['sample'] += sampled-weighted
            totals['fallback_lookup'] += located-gathered
            totals['fallback_actual'] += repaired-located if count else 0
            totals['bookkeeping'] += gathered-sampled+finished-repaired
            if not count:
                totals['bookkeeping'] += repaired-located
            totals['calls'] += 1
            totals['fallback_calls'] += bool(count)
            totals['require_prob_calls'] += bool(require_prob)
            return actions,log_probs

    result = earlier.bind_moves(ProfileMoves)(points,seed,spec,aco,ref,plan,fixed=plan['fixed_iterations'])
    assert totals['calls']>0 and totals['require_prob_calls']==0
    assert 0<totals['fallback_calls']<totals['calls']
    return result,dict(totals)


def timed(call):
    start=p.base.monitor.ticks()
    result=call()
    finish=p.base.monitor.ticks()
    busy=1-(finish[0]-start[0])/max(1,finish[1]-start[1])
    return result,busy


def same_trajectory(a,b):
    for key in ('trace','events','repairs'):
        assert p.overhead.without_times(a[key])==p.overhead.without_times(b[key]),key
    for key in ('routes','fallback_moves','total_moves','algorithm_error'):
        assert a[key]==b[key],key


def sample_pair(archive,aco,plan,case,seed,repeat,order):
    coordinates=archive[case['id']]
    assert p.base.fingerprint(coordinates)==case['coordinate_sha256']
    spec=plan['configs'][plan['rescreen_controls']['speed']]
    ref={'baseline':1.,'target':0.}
    records={}
    busy={}
    for arm in order:
        stop()
        if arm=='original':
            records[arm],busy[arm]=timed(lambda: p.trajectory(coordinates,seed,spec,aco,ref,plan,
                                                             fixed=plan['fixed_iterations']))
        else:
            pair,busy[arm]=timed(lambda: profiled(coordinates,seed,spec,aco,ref,plan))
            records[arm],totals=pair
    a,b=records['original'],records['profiled']
    assert len(a['trace'])==len(b['trace'])==plan['fixed_iterations'] and not a['algorithm_error']
    same_trajectory(a,b)
    return {'map':case['id'],'distribution':case['dist'],'seed':seed,'repeat':repeat,'order':order,
            'valid':max(busy.values())<=plan['cpu_limit'],'cpu_busy':busy,'trajectory_equal':True,
            'original_seconds':a['seconds'],'profiled_seconds':b['seconds'],
            'selection_ns':{key:totals[key] for key in PARTS},
            'call_count':totals['calls'],'fallback_calls':totals['fallback_calls'],
            'fallback_moves':a['fallback_moves'],'all_moves':a['total_moves']}


def summarize(rows):
    total={key:sum(row['selection_ns'][key] for row in rows) for key in PARTS}
    selection=sum(total.values())
    calls=sum(row['call_count'] for row in rows)
    fallback_calls=sum(row['fallback_calls'] for row in rows)
    original=sum(row['original_seconds'] for row in rows)
    profiled_seconds=sum(row['profiled_seconds'] for row in rows)
    return {'pairs':len(rows),'original_mean_seconds':original/len(rows),
            'profiled_mean_seconds':profiled_seconds/len(rows),
            'profiled_minus_original_fraction':profiled_seconds/original-1,
            'selection_fraction_of_profiled_solver':selection/1e9/profiled_seconds,
            'unit_microseconds_per_pick':{key:total[key]/calls/1000 for key in PARTS},
            'parts_fraction_of_selection':{key:total[key]/selection for key in PARTS},
            'fallback_total_fraction_of_selection':(total['fallback_lookup']+total['fallback_actual'])/selection,
            'fallback_moves_fraction':sum(r['fallback_moves'] for r in rows)/sum(r['all_moves'] for r in rows),
            'calls_with_fallback_fraction':fallback_calls/calls,
            'fallback_actual_microseconds_when_used':total['fallback_actual']/fallback_calls/1000,
            'mean_seconds_per_run_by_part':{key:total[key]/len(rows)/1e9 for key in PARTS}}


def prepare():
    if PLAN.exists():
        plan=p.read(PLAN)
        p.base.timing.verify(plan)
        return plan
    assert p.read(earlier.STATE)['status']=='completed'
    source=p.read(earlier.PLAN)
    p.base.timing.verify(source)
    files=(Path(__file__),earlier.PLAN,earlier.DATA,earlier.OUT/'fixed_iteration_checks.json')
    plan={**source,'files':{**source['files'],**{str(f):p.sha(f) for f in files}},
          'fixed_iterations':24,'profile_repeats':3,'profile_parts':list(PARTS),'api_calls':0,
          'profile_cpu_gate':source['cpu_limit'],'profile_maps':source['maps']['diagnostic1']}
    p.write(PLAN,plan)
    return plan


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'experiment.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if STATE.exists() and p.read(STATE)['status']=='completed':
                return
            plan=prepare()
            p.search.OUT,p.search.PLAN=OUT,PLAN
            p.segmented.pinned.set_process_core(p.CORE)
            p.screen.previous.set_highqos()
            p.torch.set_num_threads(plan['torch_threads'])
            _,aco=p.base.previous.search.old.roco.old.fd.fc.setup()
            stop()
            print(f'Preparing fixed-iteration profile. Power: {p.segmented.power_status()}',flush=True)
            rows=[]
            for stage in range(1,3):
                p.write(STATE,{'status':'running','stage':'profile','attempt':stage,'api_calls':0})
                folder=OUT/f'attempt_{stage}'
                folder.mkdir(exist_ok=True)
                benchmark={**plan,'controls':plan['timing_controls']}
                with earlier.np.load(p.search.calibration.previous.DATA,allow_pickle=False) as sentinel,                         earlier.np.load(earlier.DATA,allow_pickle=False) as archive:
                    before=folder/'before'
                    before.mkdir(exist_ok=True)
                    if not p.search.sentinel(before,sentinel,aco,benchmark)['passed']:
                        print(f'Attempt {stage}: initial calibration failed.',flush=True)
                        continue
                    local=[]
                    for i,case in enumerate(plan['profile_maps']):
                        for j,seed in enumerate(case['solver_seeds']):
                            for repeat in range(plan['profile_repeats']):
                                order=['original','profiled']
                                if (i+j+repeat)%2:
                                    order.reverse()
                                stem=f'{case["id"]}_{seed}_{repeat}'
                                accepted=None
                                for retry in range(1,4):
                                    stop()
                                    record=folder/f'{stem}_{retry}.json'
                                    if record.exists():
                                        pair=p.read(record)
                                    else:
                                        pair=sample_pair(archive,aco,plan,case,seed,repeat,order)
                                        p.write(record,pair)
                                    if pair['valid']:
                                        accepted=pair
                                        break
                                if accepted is None:
                                    raise InterruptedError(f'Contaminated profile sample: {stem}')
                                local.append(accepted)
                        print(f'{case["dist"]}: {len(local)} valid profile pairs collected.',flush=True)
                    after=folder/'after'
                    after.mkdir(exist_ok=True)
                    if not p.search.sentinel(after,sentinel,aco,benchmark)['passed']:
                        print(f'Attempt {stage}: ending calibration failed.',flush=True)
                        continue
                    rows=local
                    break
            if not rows:
                raise InterruptedError('Both profile segments failed the original calibration')
            assert len(rows)==24
            groups=defaultdict(list)
            for row in rows:
                groups[row['distribution']].append(row)
            result={**summarize(rows),'per_distribution':{dist:summarize(group) for dist,group in groups.items()},
                    'protocol_sha256':p.sha(PLAN),'accepted_attempt':stage,'api_calls':0,
                    'scopes':{'weights':'Gather cached near weights, mask, mark fallback and normalize.',
                              'sample':'Draw local random multinomial and squeeze the result axis.',
                              'fallback_lookup':'Identify rows requiring a global move.',
                              'fallback_actual':'Call the existing global selection and write the returned moves.',
                              'bookkeeping':'Gather local actions and maintain counters.'}}
            p.write(OUT/'summary.json',result)
            p.write(STATE,{'status':'completed','stage':'profile','pairs':len(rows),'api_calls':0})
            print('Selection breakdown complete.',flush=True)
        except InterruptedError as e:
            p.write(STATE,{'status':'paused','stage':'profile','reason':str(e),'api_calls':0})
            print(f'Paused: {e}',flush=True)
        except Exception as e:
            p.write(STATE,{'status':'error','stage':'profile','reason':str(e),'api_calls':0})
            raise
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':
    main()