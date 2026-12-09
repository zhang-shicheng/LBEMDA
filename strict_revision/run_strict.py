"""Single fitting-only entry point. Never load fixed full-target similarity files."""
import os,sys,json,argparse,hashlib,gc
from pathlib import Path
sys.dont_write_bytecode=True
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='4'
import numpy as np
import torch
from sklearn.metrics import roc_auc_score,precision_recall_curve,auc
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'));import strict_common as c
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def metrics(y,logits):
    s=c.probabilities(logits);pr,re,_=precision_recall_curve(y,s)
    return {'auc':float(roc_auc_score(y,s)),'aupr':float(auc(re,pr))}
def checks(d):
    n=d['graph'].shape[1];ids=lambda p:set((p[:,0]*n+p[:,1]).tolist())
    assert not ids(d['fit'])&ids(d['test']) and not ids(d['fit'])&ids(d['val']) and not ids(d['test'])&ids(d['val'])
    rebuilt=np.zeros_like(d['graph']);p=d['fit'][d['fit_y']>.5];rebuilt[tuple(p.T)]=1
    assert np.array_equal(rebuilt,d['graph'])
    for part in ('val','test'):
        p=d[part][d[part+'_y']>.5];assert not d['graph'][tuple(p.T)].any()
    assert all(np.isfinite(d[k]).all() for k in ('graph','ms','mf','ds','df','low','mw','dw'))
    return dict(pair_sets_disjoint=True,graph_equals_fitting_positives=True,heldout_positives_absent=True,finite_inputs=True)
def prepare(a,pairs,labels,g,fold,tr,te,cfg):
    raw,ry=pairs[tr],labels[tr].astype(np.float32);test,y=pairs[te],labels[te]
    fp,fl,_,val,vy,_=c.mm.stratified_train_val_split(raw,ry,np.ones(len(ry),np.float32),.1,42+fold)
    b=c.main.build_train_interaction(a.shape,fp,fl);ms,mf,ds,df=c.features(b)
    mn,mw=c.main.build_neighbor_graph(ms,mf,cfg['topk'],.8);dn,dw=c.main.build_neighbor_graph(ds,df,cfg['topk'],.8)
    pos=fp[fl>.5]
    neg,_=c.sample_conflict_negatives(a,b,np.vstack([val,test]),len(pos),42+fold,.45,6,mn,mw,dn,dw,g,.9)
    fit=np.vstack([pos,neg]).astype(np.int64);fy=np.r_[np.ones(len(pos)),np.zeros(len(neg))].astype(np.float32)
    fw,_=c.build_conflict_weights(fit,fy,b,mn,mw,dn,dw,g,.3,.7,6.,.9)
    vw,_=c.build_conflict_weights(val,vy,b,mn,mw,dn,dw,g,.3,.7,6.,.9)
    order=np.random.default_rng(42+fold).permutation(len(fit));fit,fy,fw=fit[order],fy[order],fw[order]
    d=dict(graph=b,ms=ms,mf=mf,ds=ds,df=df,mn=mn,mw=mw,dn=dn,dw=dw,genus=g,low=c.gip_prior(b,ms,ds),fit=fit,fit_y=fy,fw=fw,val=val,val_y=vy,vw=vw,test=test,test_y=y)
    checks(d);return d
def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,choices=['mdad','drugvirus','abiofilm'])
    p.add_argument('--mode',required=True,choices=['prepare','check','train','replay','gip']);p.add_argument('--folds',default='1,2,3,4,5,6,7,8,9,10')
    p.add_argument('--variant',default='gated',choices=['gated','fixed','prior','local']);p.add_argument('--seed-offset',type=int,default=0)
    p.add_argument('--device',default='cuda');p.add_argument('--output',type=Path,default=ROOT/'artifacts');args=p.parse_args()
    cfg=json.loads((ROOT/'configs'/(args.dataset+'.json')).read_text());dest=args.output/args.dataset;dest.mkdir(parents=True,exist_ok=True)
    selected=set(map(int,args.folds.split(',')));assert selected and selected<=set(range(1,11))
    if args.mode=='prepare':
        dataset=c.main.load_dataset(ROOT/'data'/args.dataset);maps=c.main.build_index_maps(dataset)
        a=c.main.build_interaction_matrix(dataset.associations,maps['microbe_to_idx'],maps['drug_to_idx'])
        pairs,labels=c.main.sample_balanced_dataset(a,42);genus=c.main.build_genus_prior(dataset.microbes)
        input_sources={name:sha(ROOT/'data'/args.dataset/name) for name in ('microbes.csv','drugs.csv','associations.csv')}
        for fold,(tr,te) in enumerate(c.main.balanced_kfold_splits(len(pairs),10,42),1):
            if fold not in selected:continue
            path=dest/('fold_%02d_inputs.npz'%fold)
            if path.exists():raise FileExistsError('Refusing to overwrite '+str(path))
            d=prepare(a,pairs,labels,genus,fold,tr,te,cfg)
            reference=ROOT/'reference_splits'/args.dataset/('fold_%02d.npz'%fold)
            if reference.exists():
                with np.load(reference,allow_pickle=False) as z:
                    for key in ('fit','fit_y','val','val_y','test','test_y'):assert np.array_equal(d[key],z[key]),(fold,key,'reference split mismatch')
            np.savez_compressed(path,**d)
            save(dest/('fold_%02d_audit.json'%fold),dict(fold=fold,dataset=args.dataset,topk=cfg['topk'],outer_seed=42,split_seed=42+fold,checks=checks(d),input_sha256=sha(path),source_sha256=input_sources,
                numerical_inputs='GIP/RWR/retrieval/weights from fitting positives only',negative_universe='All recorded positives excluded from unlabeled candidates; heldout IDs excluded from fitting sampler'))
            print('PREPARED',args.dataset,fold,flush=True)
        return
    for fold in sorted(selected):
        inp=dest/('fold_%02d_inputs.npz'%fold);audit=json.loads(inp.with_name('fold_%02d_audit.json'%fold).read_text())
        assert sha(inp)==audit['input_sha256']
        for name,h in audit['source_sha256'].items():assert sha(ROOT/'data'/args.dataset/name)==h
        with np.load(inp,allow_pickle=False) as z:d={k:z[k] for k in z.files}
        checks(d)
        if args.mode=='check':
            ms,mf,ds,df=c.features(d['graph'])
            for k,v in [('ms',ms),('mf',mf),('ds',ds),('df',df)]:assert np.allclose(d[k],v,rtol=1e-5,atol=1e-7),(fold,k)
            for sim,attr,ix,w in [(ms,mf,'mn','mw'),(ds,df,'dn','dw')]:
                inds,weights=c.main.build_neighbor_graph(sim,attr,cfg['topk'],.8)
                assert np.array_equal(inds,d[ix]) and np.allclose(weights,d[w],atol=1e-6)
            assert np.allclose(c.gip_prior(d['graph'],ms,ds),d['low'],atol=1e-4)
            print('CHECKED',args.dataset,fold,flush=True);continue
        stem='fold_%02d_%s_offset%d'%(fold,args.variant,args.seed_offset)
        if args.mode=='gip':
            values=d['low'][tuple(d['test'].T)];save(dest/('fold_%02d_gip.json'%fold),dict(metrics=metrics(d['test_y'],values),input_sha256=sha(inp)));continue
        config=cfg.copy();config.update(seed=42+fold+args.seed_offset,device=args.device)
        if args.mode=='train':
            if (dest/(stem+'.json')).exists():raise FileExistsError('Refusing to overwrite '+stem)
            model,effective=c.train(d,config,args.variant);torch.save(model.state_dict(),dest/(stem+'.pt'))
            pred=c.predict(model,d,d['test']);val=c.predict(model,d,d['val'])
            np.savez_compressed(dest/(stem+'_predictions.npz'),test=d['test'],test_y=d['test_y'],test_logits=pred['total_logits'],val=d['val'],val_y=d['val_y'],val_logits=val['total_logits'])
            save(dest/(stem+'.json'),dict(fold=fold,config=effective,metrics=metrics(d['test_y'],pred['total_logits']),validation_losses=model.audit_trace,best_epoch=int(np.argmin(model.audit_trace))+1,input_sha256=sha(inp),checkpoint_sha256=sha(dest/(stem+'.pt'))))
        else:
            record=json.loads((dest/(stem+'.json')).read_text());assert record['input_sha256']==sha(inp)
            assert record['checkpoint_sha256']==sha(dest/(stem+'.pt'))
            model=c.restore(d,record['config'],dest/(stem+'.pt'),args.variant)
            pred=c.predict(model,d,d['test'])
            with np.load(dest/(stem+'_predictions.npz'),allow_pickle=False) as z:err=float(np.max(abs(pred['total_logits']-z['test_logits'])))
            assert err<1e-5;print('REPLAYED',args.dataset,fold,err,flush=True)
        del model;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
if __name__=='__main__':main()
