from pathlib import Path
import csv, json, hashlib
from collections import Counter
import numpy as np

base = Path(__file__).resolve().parents[1]/'实验数据存放（标记时间内容）'
src = base/'20261214_TSP400_提名规则前瞻复验'
out = base/'20261214_TSP400_地图选算法可行性第一阶段'
out.mkdir(exist_ok=True)
def read(path):
    return json.loads(path.read_text(encoding='utf8'))
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name, rows):
    with (out/name).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

plan = read(src/'protocol.json')
summary = read(src/'summary.json')
assert digest(src/'protocol.json') == summary['protocol_sha256']
assert digest(src/'cases.npz') == plan['files'][str(src/'cases.npz')]
assert read(src/'state.json')['status']=='completed'
ids = plan['ids']
assert ids[0]=='ants16_near40' and len(ids)==13
small = [0]+[ids.index(c) for c in summary['holdout']['comparisons']]
maps = [m for batch in plan['maps'].values() for m in batch]
assert len(set(m['coordinate_sha256'] for m in maps))==120
fold = np.array([int(m['id'][4]) if m['id'].startswith('pair') else 5 for m in maps])
dist = np.array([m['dist'] for m in maps])
types = sorted(set(dist))
assert all(sum((fold==i)&(dist==t))==6 for i in range(1,6) for t in types)
data = {}
for file in sorted(src.glob('*/per_seed.csv')):
    panel = file.parent.name
    if panel=='holdout':
        expected=summary['holdout_hash']
    else:
        pair, part=panel.split('_',1)
        receipt=read(src/(pair+'_frozen.json'))
        assert receipt['protocol_sha256']==summary['protocol_sha256']
        expected=receipt['panels_sha256'][part]
    assert digest(file)==expected
    for r in csv.DictReader(file.open(encoding='utf-8-sig')):
        key=(r['map'],int(r['seed']),r['candidate'],r['mode'])
        assert key not in data and r['failure']=='False'
        data[key]=r
assert len(data)==5376
values=np.full((120,13,2,6),np.nan)
features=[]
with np.load(src/'cases.npz') as archive:
    for i,m in enumerate(maps):
        name=m['id']
        points=archive[name].astype('<f8')
        assert hashlib.sha256(points.tobytes()).hexdigest()==m['coordinate_sha256']
        distances=np.linalg.norm(points[:,None]-points[None,:],axis=2)
        nearest=np.partition(distances,[1,10,40],axis=1)[:,[1,10,40]]
        eig=np.linalg.eigvalsh(np.cov(points.T))
        features.append([*nearest.mean(0),*(nearest.std(0)/nearest.mean(0)),eig[0]/eig[1]])
        for j in (small if fold[i]==5 else range(13)):
            for k,seed in enumerate(m['solver_seeds']):
                fast,quality=[data.pop((name,seed,ids[j],mode)) for mode in ('fast','quality')]
                assert fast['dist']==quality['dist']==dist[i]
                values[i,j,k]=[fast['return_seconds'],fast['H'],fast['Q'],quality['Q'],
                               fast['seconds_per_round'] or np.nan,fast['hit_iteration'] or np.nan]
assert not data
features=np.array(features)
dev=np.where(fold<5)[0]
hold=np.where(fold==5)[0]
means=values.mean(axis=2)
def gain(a,b):
    return 100*(1-a.mean()/b.mean())
def choose(train,pool):
    a=means[train][:,pool].mean(0)
    delta=a-a[0]
    eligible=(delta[:,1]>=-.05)&(delta[:,2]<=.25)&(delta[:,3]<=.10)
    return pool[np.argmin(np.where(eligible,a[:,0],np.inf))]

diagnostics=[]
for j in range(1,13):
    for group,indices in [('dev',dev),('holdout',hold)]:
        if group=='holdout' and j not in small:
            continue
        for label in ['all',*types]:
            idx=indices if label=='all' else indices[dist[indices]==label]
            a,b=values[idx,j],values[idx,0]
            paired=(a[:,:,1]==1)&(b[:,:,1]==1)
            by_fold=[]
            period=[]
            rounds=[]
            for f in sorted(set(fold[idx])):
                use=idx[fold[idx]==f]
                by_fold.append(gain(means[use,j,0],means[use,0,0]))
                x,y=values[use,j],values[use,0]
                both=(x[:,:,1]==1)&(y[:,:,1]==1)
                period.append(np.nanmean(x[:,:,4]-y[:,:,4]))
                rounds.append(np.mean((x[:,:,5]-y[:,:,5])[both]))
            diagnostics.append(dict(candidate=ids[j][:10],group=group,distribution=label,maps=len(idx),
                saving_pct=gain(a[:,:,0],b[:,:,0]),positive_batches=sum(x>0 for x in by_fold),
                batch_pct=' / '.join(f'{x:.2f}' for x in by_fold),faster_round_batches=sum(x<0 for x in period),
                fewer_round_batches=sum(x<0 for x in rounds),paired_hits=paired.sum(),
                paired_round_diff=np.mean((a[:,:,5]-b[:,:,5])[paired]),
                period_diff_ms=1000*np.nanmean(a[:,:,4]-b[:,:,4]),hits=int(a[:,:,1].sum()),
                loss_2s_pp=(a[:,:,3]-b[:,:,3]).mean()))
save('candidate_diagnostics.csv',diagnostics)
results=[]
picks=[]
for group,test,pool in [('dev_cv',dev,list(range(13))),('dev_small',dev,small),('holdout_review',hold,small)]:
    selected=[]
    for i in test:
        train=dev[fold[dev]!=fold[i]]
        scale=features[train].std(0)
        distance=np.linalg.norm((features[train]-features[i])/scale,axis=1)
        local=train[np.argsort(distance)[:18]]
        same=train[dist[train]==dist[i]]
        choices={'fixed':choose(train,pool),'known_dist':choose(same,pool),'knn18':choose(local,pool),
                 'oracle':pool[np.argmin(means[i,pool,0])]}
        selected.append(choices)
        picks.append(dict(map=maps[i]['id'],dist=dist[i],group=group,**{k:ids[v][:10] for k,v in choices.items()}))
    rng=np.random.default_rng(261214)
    strata=[np.where((dist[test]==t)&(fold[test]==f))[0] for t in types for f in sorted(set(fold[test]))]
    draws=np.concatenate([rng.choice(s,(10000,len(s))) for s in strata],axis=1)
    ref=means[test,0]
    fixed=means[test,[x['fixed'] for x in selected]]
    for rule in [*selected[0],'other_seed']:
        if rule=='other_seed':
            times=values[test][:,:,:,0][:,pool,:]
            assert times.shape==(len(test),len(pool),2)
            winners=np.array(pool)[np.argmin(times,axis=1)]
            a=values[test[:,None],winners[:,::-1],np.arange(2)].mean(1)
        else:
            a=means[test,[x[rule] for x in selected]]
        def ci(b):
            samples=100*(1-a[draws,0].mean(1)/b[draws,0].mean(1))
            return np.percentile(samples,[2.5,97.5]).round(3).tolist()
        loss=a[:,3]-ref[:,3]
        results.append(dict(group=group,rule=rule,seconds=a[:,0].mean(),saving_pct=gain(a[:,0],ref[:,0]),
            ci95=ci(ref),vs_fixed_pct=gain(a[:,0],fixed[:,0]),vs_fixed_ci95=ci(fixed),
            hit_loss_pp=100*(ref[:,1]-a[:,1]).mean(),fast_loss_pp=(a[:,2]-ref[:,2]).mean(),
            loss_2s_pp=loss.mean(),upper_2s_pp=np.percentile(loss[draws].mean(1),97.5),
            batch_pct=[round(gain(a[fold[test]==f,0],ref[fold[test]==f,0]),2) for f in sorted(set(fold[test]))]))
save('predictions.csv',picks)
save('results.csv',results)
history=[]
for folder,files in [
        ('20261213_TSP400_近邻40四组等预算EoH/online',['holdout_per_seed.csv']),
        ('20261214_TSP400_双开发面板提名规则对照',['panel_a/per_seed.csv','panel_b/per_seed.csv'])]:
    old=[r for f in files for r in csv.DictReader((base/folder/f).open(encoding='utf-8-sig')) if r['mode']=='fast']
    for t in types:
        def paired(cid):
            return {(r['map'],r['seed']):float(r['return_seconds']) for r in old if r['dist']==t and r['candidate']==cid}
        baseline=paired(ids[0])
        for j in small[1:]:
            candidate=paired(ids[j])
            assert len(baseline)==12 and candidate.keys()==baseline.keys()
            history.append(dict(folder=folder,candidate=ids[j][:10],dist=t,
                                saving_pct=100*(1-sum(candidate.values())/sum(baseline.values()))))
save('earlier_panels.csv',history)
for row in results:
    print(row['group'],row['rule'],round(row['saving_pct'],2),row['ci95'],round(row['vs_fixed_pct'],2),row['vs_fixed_ci95'],row['batch_pct'],round(row['upper_2s_pp'],3))
for r in diagnostics:
    if r['group']=='dev' and (r['distribution']=='all' or r['positive_batches']==4 or (r['distribution']=='cluster5' and r['candidate'] in [ids[j][:10] for j in small])):
        print(r['candidate'],r['distribution'],round(r['saving_pct'],2),r['batch_pct'],r['faster_round_batches'],r['fewer_round_batches'])
