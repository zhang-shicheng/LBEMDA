"""S31. Usage: python repeat.py PATH_TO_strict_revision --output NEW_FOLDER"""
from pathlib import Path
import sys,os,json,hashlib,time,argparse,gc
sys.dont_write_bytecode=True
ap=argparse.ArgumentParser()
ap.add_argument('code',type=Path)
ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'runs')

ap.add_argument('--scenarios',nargs='+',default=['drugvirus_additional', 'abiofilm_additional', 'abiofilm_union'])
ap.add_argument('--folds',nargs='+',type=int,default=list(range(1,11)))
ap.add_argument('--device',default='cuda')
args=ap.parse_args()
here=Path(__file__).resolve().parent
root=args.code.resolve()
sys.path.insert(0,str(root))
import run_strict as rs
from run_strict import c,np,torch,metrics
assert rs.ROOT==root
if args.device=='cuda':
 torch.cuda.set_per_process_memory_fraction(0.42)
filters=json.loads((here/'design.json').read_text(encoding='utf-8-sig'))['filters']
def data(ds):
 s=c.main.load_dataset(root/'data'/ds)
 maps=c.main.build_index_maps(s)
 a=c.main.build_interaction_matrix(s.associations,maps['microbe_to_idx'],maps['drug_to_idx'])
 return a,s.microbes,json.loads((root/'configs'/(ds+'.json')).read_text())
def prep(sc,f,a,rows,cfg):
 ds,kind=sc.split('_')
 ref=root/'reference_splits'/ds/('fold_%02d.npz'%f)
 with np.load(ref,allow_pickle=False) as z:r={k:z[k] for k in z.files}
 keep=np.arange(len(a));extra={}
 if sc in filters:
  remove=filters[sc]
  keep=np.setdiff1d(keep,remove);assert len(keep)=={'drugvirus_additional':83,'abiofilm_additional':136,'abiofilm_union':128}[sc]
  remap=np.full(len(a),-1,dtype=int);remap[keep]=np.arange(len(keep));a=a[keep]
  def restrict(part):
   p=r[part].copy();p[:,0]=remap[p[:,0]];ok=p[:,0]>=0
   return p[ok],r[part+'_y'][ok]
  fit,fy=restrict('fit');pos=fit[fy>.5];val,vy=restrict('val');test,ty=restrict('test')
  extra['removed_original_indices']=remove
 else:raise ValueError(sc)
 assert all(len(np.unique(y))==2 for y in [vy,ty])
 assert len(pos)+int(vy.sum())+int(ty.sum())==int(a.sum())
 g=c.main.build_genus_prior([rows[i] for i in keep])
 b=np.zeros_like(a,dtype=np.float32);b[tuple(pos.T)]=1
 ms,mf,dsim,df=c.features(b)
 mn,mw=c.main.build_neighbor_graph(ms,mf,cfg['topk'],.8);dn,dw=c.main.build_neighbor_graph(dsim,df,cfg['topk'],.8)
 allowed=a.copy()
 neg,_=c.sample_conflict_negatives(allowed,b,np.vstack([val,test]),len(pos),42+f,.45,6,mn,mw,dn,dw,g,.9)
 fit=np.vstack([pos,neg]).astype(np.int64);fy=np.r_[np.ones(len(pos)),np.zeros(len(neg))].astype(np.float32)
 order=np.random.default_rng(42+f).permutation(len(fit));fit,fy=fit[order],fy[order]
 for p,y in [(fit,fy),(test,ty),(val,vy)]:
  assert np.array_equal(a[tuple(p.T)],y) and len(np.unique(p,axis=0))==len(p)
 fw,_=c.build_conflict_weights(fit,fy,b,mn,mw,dn,dw,g,.3,.7,6.,.9)
 vw,_=c.build_conflict_weights(val,vy,b,mn,mw,dn,dw,g,.3,.7,6.,.9)
 d=dict(graph=b,ms=ms,mf=mf,ds=dsim,df=df,mn=mn,mw=mw,dn=dn,dw=dw,genus=g,low=c.gip_prior(b,ms,dsim),fit=fit,fit_y=fy,fw=fw,val=val,val_y=vy,vw=vw,test=test,test_y=ty)
 extra.update(rs.checks(d))
 extra.update(shape=list(a.shape),input_hashes={k:c.digest(v) for k,v in d.items()},fit_n=len(fit),fit_pos=int(fy.sum()),val_n=len(val),val_pos=int(vy.sum()),reference_split_sha256=rs.sha(ref))
 return d,extra,keep
def run(sc,f,cfg,d,audit,keep):
 start=time.time()
 folder=args.output/sc
 folder.mkdir(exist_ok=True,parents=True)
 base=folder/('fold_%02d'%f);out=base.with_suffix('.json')
 if out.exists():
  prev=json.loads(out.read_text());assert prev['audit']==audit and prev['driver_sha256']==rs.sha(__file__)
  print('Verified previous',sc,f,flush=True);return
 cfg=dict(cfg,seed=42+f,device=args.device)
 model,effective=c.train(d,cfg,'gated')
 losses=list(map(float,model.audit_trace));assert np.isfinite(losses).all()
 rec=dict(scenario=sc,fold=f,audit=audit,driver_sha256=rs.sha(__file__),effective=effective,losses=losses,best_epoch=int(np.argmin(losses))+1,best_loss=min(losses))
 pt=base.with_suffix('.pt');torch.save(model.state_dict(),pt)
 rec['checkpoint_sha256']=rs.sha(pt)
 which='test'
 s=c.predict(model,d,d[which])['total_logits']
 del model
 reloaded=c.restore(d,effective,pt)
 alt=c.predict(reloaded,d,d[which])['total_logits']
 rec['replay_error']=float(np.max(abs(s-alt)));assert rec['replay_error']<1e-5
 test=d['test'];y=d['test_y'];q=d['low'][tuple(test.T)]
 orig=test.copy();orig[:,0]=keep[test[:,0]]
 np.savez_compressed(base.with_suffix('.npz'),test=orig,y=y,s=s,q=q)
 rec.update(pairs=len(y),positive=int(y.sum()),complete=metrics(y,s),gip=metrics(y,q))
 rec.update(seconds=round(time.time()-start,2))
 rs.save(out,rec)
 print(sc,f,rec['seconds'],rec['best_epoch'],rec.get('complete',rec['best_loss']),flush=True)
 del reloaded
for sc in args.scenarios:
 a,rows,cfg=data(sc.split('_')[0])
 for f in args.folds:
  print('Preparing',sc,f,flush=True)
  d,audit,keep=prep(sc,f,a,rows,cfg)
  run(sc,f,cfg,d,audit,keep);gc.collect()
  if torch.cuda.is_available():torch.cuda.empty_cache()
  del d
