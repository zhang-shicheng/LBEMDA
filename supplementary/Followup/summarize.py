"""Recompute all new statistical summaries from the accompanying numerical archive."""
import csv,json,hashlib,sys,io
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
arch=Path(sys.argv[1]) if len(sys.argv)>1 else here.parent
runs=Path(sys.argv[2]) if len(sys.argv)>2 else arch/'Followup/runs'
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
 assert r['driver_sha256']==hashlib.sha256((here/'followup.py').read_bytes()).hexdigest()
 assert r['replay_error']<1e-5 and r['fold']==k and r['effective']['seed']==42+k
 assert min(r['losses'])==r['best_loss'] and int(np.argmin(r['losses']))+1==r['best_epoch']
 assert all(a[j] for j in ('graph_equals_fitting_positives','finite_inputs','heldout_positives_absent','pair_sets_disjoint'))
 if path.with_suffix('.pt').exists():assert hashlib.sha256(path.with_suffix('.pt').read_bytes()).hexdigest()==r['checkpoint_sha256']
 return r
summary={};scores=[]
for sc in ['mdad_drop','abiofilm_drop','mdad_microbe','mdad_drug']:
 ds='aBiofilm' if sc.startswith('abiofilm') else 'MDAD'
 isdrop=sc.endswith('_drop')
 axis=0 if sc.endswith('_microbe') else 1
 old=[]
 for k in range(1,11):
  f,=(arch/'additional_controls_20261120').rglob(ds+'_fold_%02d_gip.npz'%k)
  with np.load(f,allow_pickle=False) as z:old.append((z['test'],z['test_y'],z['complete_score']))
 allp=np.concatenate([x[0] for x in old]);ally=np.concatenate([x[1] for x in old])
 labels=dict(zip(map(tuple,allp),ally));assert len(labels)==len(ally)
 forbidden=read(here/'filters.json')[ds]['S24_and_shared' if ds=='MDAD' else 'S24'] if isdrop else []
 expected=set(p for p in labels if p[0] not in forbidden)
 tested=set();block=[]
 for k in range(1,11):
  rec=load_record(sc,k);a=rec['audit']
  with np.load(runs/sc/('fold_%02d.npz'%k),allow_pickle=False) as z:t,y,s,q=[z[v] for v in ['test','y','s','q']]
  assert all(labels[tuple(p)]==v for p,v in zip(t,y))
  assert not tested.intersection(map(tuple,t));tested.update(map(tuple,t))
  if isdrop:
   p,ty,s0=old[k-1];sel=~np.isin(p[:,0],forbidden)
   assert np.array_equal(p[sel],t) and np.array_equal(ty[sel],y) and a['removed_original_indices']==forbidden
   cmp=metric(y,s0[sel])
   tag='original_on_retained_pairs'
  else:
   grp=np.array_split(np.random.default_rng(42).permutation(a['shape'][axis]),10)
   te,va=grp[k-1],grp[k%10]
   assert a['test_group']==te.tolist() and a['validation_group']==va.tolist() and a['no_held_fitting_candidates_or_edges']
   assert set(map(tuple,t))==set(map(tuple,allp[np.isin(allp[:,axis],te)]))
   fit=allp[(ally==1)&(~np.isin(allp[:,axis],np.r_[va,te]))]
   b=np.zeros(a['shape'],np.float32);b[tuple(fit.T)]=1
   assert digest(b)==a['input_hashes']['graph'] and not np.take(b,np.r_[te,va],axis=axis).any()
   cmp=metric(y,b.sum(axis=axis)[t[:,1-axis]])
   tag='opposite_endpoint_degree'
  m=metric(y,1/(1+np.exp(-np.clip(s,-700,700))));g=metric(y,1/(1+np.exp(-np.clip(q,-700,700))))
  for v,name in [(m,'complete'),(g,'gip')]:
   assert np.allclose(v,[rec[name]['auc'],rec[name]['aupr']],atol=1e-10,rtol=0),(sc,k,name,v,rec[name])
  row=dict(scenario=sc,fold=k,n=len(y),pos=int(y.sum()),prevalence=float(y.mean()),auc=m[0],aupr=m[1],gip_auc=g[0],gip_aupr=g[1],comparator=tag,cmp_auc=cmp[0],cmp_aupr=cmp[1],delta_aupr=m[1]-cmp[1])
  block.append(row);scores.append(row)
 assert tested==expected
 summary[sc]=dict(n=len(tested),pos=int(sum(x['pos'] for x in block)),wins=sum(x['delta_aupr']>0 for x in block),**{j:stats([x[j] for x in block]) for j in ['auc','aupr','prevalence','gip_auc','gip_aupr','cmp_auc','cmp_aupr','delta_aupr']})
 print(sc,summary[sc])
save('scores.csv',scores)
if '--partial' not in sys.argv:
 logs=[]
 for k in range(1,11):
  versions=[load_record('mdad_lr_'+str(lr),k) for lr in [.0004,.0008,.0016]]
  assert all(v['audit']==versions[0]['audit'] and 'complete' not in v for v in versions)
  for rec in versions:logs.append(dict(fold=k,lr=rec['effective']['lr'],best_loss=rec['best_loss'],best_epoch=rec['best_epoch'],epochs=len(rec['losses']),lowest_in_fold=int(rec['best_loss']==min(v['best_loss'] for v in versions))))
 save('validation.csv',logs)
 summary['lr']={}
 for lr in [.0004,.0008,.0016]:
  a=[x for x in logs if x['lr']==lr];assert len(a)==10
  summary['lr'][str(lr)]=dict(loss=stats([x['best_loss'] for x in a]),median_epoch=float(np.median([x['best_epoch'] for x in a])),wins=sum(x['lowest_in_fold'] for x in a))
 print(summary['lr'])
(here/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
