"""Recompute all new statistical summaries from the accompanying numerical archive."""
import csv,json,hashlib,sys,io
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
arch=Path(sys.argv[1]) if len(sys.argv)>1 else here.parent
runs=Path(sys.argv[2]) if len(sys.argv)>2 else arch/'Exclusion/runs'
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(name,r):
 with (here/name).open('w',newline='',encoding='utf-8-sig') as fp:
  w=csv.DictWriter(fp,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def metric(y,s):
 order=np.argsort(-s,kind='stable');u=y[order];e=np.r_[np.flatnonzero(np.diff(s[order])),len(u)-1]
 tp=np.cumsum(u)[e];fp=e+1-tp
 assert min(tp[-1],fp[-1])>0 and np.isfinite(s).all()
 recall=np.r_[0,tp/tp[-1]]
 trap=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
 return float(trap(recall,np.r_[0,fp/fp[-1]])),float(trap(np.r_[1,tp/(e+1)],recall))
def stats(x):return [float(np.mean(x)),float(np.std(x,ddof=1))]
def load_record(folder,k):
 path=runs/folder/('fold_%02d.json'%k)
 r=read(path);a=r['audit']
 assert r['driver_sha256']==hashlib.sha256((here/'repeat.py').read_bytes()).hexdigest()
 assert r['replay_error']<1e-5 and r['fold']==k and r['effective']['seed']==42+k
 assert min(r['losses'])==r['best_loss'] and int(np.argmin(r['losses']))+1==r['best_epoch']
 assert all(a[j] for j in ('graph_equals_fitting_positives','finite_inputs','heldout_positives_absent','pair_sets_disjoint'))
 if path.with_suffix('.pt').exists():assert hashlib.sha256(path.with_suffix('.pt').read_bytes()).hexdigest()==r['checkpoint_sha256']
 return r
filters=read(here/'design.json')['filters']
def rows(file):
 with file.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
cross=rows(arch/'Taxonomy/crosswalk.csv')
groups=rows(arch/'Taxonomy/shared_IDs.csv')
assert len(groups)==13 and sum(int(i['all_excluded_in_S26']) for i in groups)==5
summary={};scores=[]
for sc,remove in filters.items():
 ds=sc.split('_')[0]
 title='DrugVirus' if ds=='drugvirus' else 'aBiofilm'
 ids={x for r in groups if r['dataset']==ds and r['all_excluded_in_S26']=='0' for x in r['ids'].split(' / ')}
 rr=[r for r in cross if r['dataset']==ds]
 assert remove==[i for i,r in enumerate(rr) if r['id'] in ids or (sc.endswith('union') and int(r['excluded_S26']))]
 seen=set()
 for k in range(1,11):
  rec=load_record(sc,k);audit=rec['audit']
  assert rec['scenario']==sc and audit['removed_original_indices']==remove and audit['shape'][0]==len(rr)-len(remove)
  with np.load(runs/sc/('fold_%02d.npz'%k),allow_pickle=False) as z:t,y,s,q=[z[v] for v in ['test','y','s','q']]
  assert len(y)==rec['pairs'] and int(y.sum())==rec['positive'] and not np.isin(t[:,0],remove).any()
  assert len(set(map(tuple,t)))==len(t) and not seen.intersection(map(tuple,t));seen.update(map(tuple,t))
  compact=t.copy();compact[:,0]-=np.searchsorted(remove,t[:,0])
  assert digest(compact)==audit['input_hashes']['test'] and digest(y)==audit['input_hashes']['test_y']
  actual=metric(y,s)
  for values,name in [(actual,'complete'),(metric(y,q),'gip')]:
   assert np.allclose(values,[rec[name][v] for v in ['auc','aupr']],rtol=0,atol=1e-9)
  orig,=(arch/'additional_controls_20261120').rglob(title+'_fold_%02d_gip.npz'%k)
  refs=[('original',orig,'test_y','complete_score')]
  if sc=='abiofilm_union':refs.append(('S26',arch/'Followup/runs/abiofilm_drop'/('fold_%02d.npz'%k),'y','s'))
  for ref,path,yk,sk in refs:
   with np.load(path,allow_pickle=False) as z:
    mask=~np.isin(z['test'][:,0],remove)
    assert np.array_equal(z['test'][mask],t) and np.array_equal(z[yk][mask],y)
    base=metric(y,z[sk][mask])
   row=dict(scenario=sc,reference=ref,fold=k,pairs=len(t),positives=int(y.sum()))
   for stat,a,b in zip(('auc','aupr'),base,actual):
    row['reference_'+stat]=a;row['refit_'+stat]=b;row['delta_'+stat]=b-a
   scores.append(row)
 for ref in ['original','S26']:
  block=[r for r in scores if r['scenario']==sc and r['reference']==ref]
  if not block:continue
  assert len(block)==10
  key=sc if ref=='original' else sc+'_vs_S26'
  out=dict(reference=ref,excluded=len(remove),pairs=sum(r['pairs'] for r in block),positives=sum(r['positives'] for r in block))
  for n in list(block[0])[5:]:out[n]=stats([r[n] for r in block])
  out['higher_aupr_folds']=sum(r['delta_aupr']>0 for r in block)
  summary[key]=out
  print(key,out['pairs'],out['positives'],out['reference_aupr'],out['refit_aupr'],out['delta_aupr'],out['higher_aupr_folds'])
assert len(scores)==40
save('scores.csv',scores)
(here/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
