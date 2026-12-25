"""Verify matched runs and calculate S32 fold means and paired changes."""
import csv
import json
import argparse
import hashlib
from pathlib import Path
import numpy as np

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def metrics(y, score):
    assert np.isfinite(score).all() and y.shape==score.shape
    order=np.argsort(-score,kind="stable")
    ends=np.r_[np.flatnonzero(np.diff(score[order])),len(y)-1]
    tp=np.cumsum(y[order])[ends]
    fp=ends+1-tp
    assert min(tp[-1],fp[-1])>0
    recall=np.r_[0,tp/tp[-1]]
    trap=np.trapezoid if hasattr(np,"trapezoid") else np.trapz
    return dict(auc=float(trap(recall,np.r_[0,fp/fp[-1]])),
                aupr=float(trap(np.r_[1,tp/(ends+1)],recall)))

def stats(values):
    return dict(mean=float(np.mean(values)),sd=float(np.std(values,ddof=1)))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code",type=Path,help="strict_revision directory")
    parser.add_argument("runs",type=Path,help="run.py outputs or archived runs")
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    assert __debug__
    args.destination.mkdir(exist_ok=True,parents=True)
    output={}
    rows=[]
    for ds in ["drugvirus","abiofilm"]:
        cfg=read(args.code/"configs"/(ds+".json"))
        folder=args.runs/ds
        block=[]
        seen=set()
        for fold in range(1,11):
            base="fold_%02d_"%fold
            audit=read(folder/(base+"audit.json"))
            assert all(audit["checks"].values()) and audit["topk"]==cfg["topk"]
            assert audit["dataset"]==ds and audit["fold"]==fold
            for name,h in audit["source_sha256"].items():
                assert sha(args.code/"data"/ds/name)==h
            with np.load(args.code/"reference_splits"/ds/("fold_%02d.npz"%fold),allow_pickle=False) as z:
                ref={n:z[n] for n in z.files}
            raw=folder/(base+"inputs.npz")
            if raw.exists():
                assert sha(raw)==audit["input_sha256"]
                with np.load(raw,allow_pickle=False) as z:
                    for name in ("fit","fit_y","val","val_y","test","test_y"):
                        assert np.array_equal(z[name],ref[name])
                    x=z["low"][tuple(ref["test"].T)]
                    gip=1/(1+np.exp(-np.clip(x,-700,700)))
                    np.savez_compressed(folder/(base+"gip_scores.npz"),score=gip,test=ref["test"],test_y=ref["test_y"])
            with np.load(folder/(base+"gip_scores.npz"),allow_pickle=False) as z:
                assert all(np.array_equal(z[n],ref[n]) for n in ("test","test_y"))
                gip=z["score"]
            y=ref["test_y"]
            pairs=set(map(tuple,ref["test"]))
            assert len(pairs)==len(y) and not seen.intersection(pairs)
            seen.update(pairs)
            row=dict(dataset=ds,fold=fold,pairs=len(y),positives=int(y.sum()))
            for model in ("gip","prior","fixed","gated"):
                stem=base+model+("_offset0" if model!="gip" else "")
                r=read(folder/(stem+".json"))
                assert r["input_sha256"]==audit["input_sha256"]
                score=gip
                if model!="gip":
                    c=r["config"]
                    assert c["batch_size"]==1024 and c["seed"]==42+fold and c["low_rank_prior_weight"]==cfg["low_rank_prior_weight"]
                    assert c.get("use_bipartite_matching",True)==(model!="prior")
                    assert r["best_epoch"]==1+int(np.argmin(r["validation_losses"]))
                    assert np.isfinite(r["validation_losses"]).all()
                    ckpt=folder/(stem+".pt")
                    if ckpt.exists():assert sha(ckpt)==r["checkpoint_sha256"]
                    with np.load(folder/(stem+"_predictions.npz"),allow_pickle=False) as z:
                        assert all(np.array_equal(z[n],ref[n]) for n in ("test","test_y","val","val_y"))
                        score=1/(1+np.exp(-np.clip(z["test_logits"],-700,700)))
                for key,value in metrics(y,score).items():
                    assert abs(r["metrics"][key]-value)<1e-10,(ds,fold,model,key,value,r["metrics"])
                    row[model+"_"+key]=value
            for model in ("gip","prior","fixed"):
                for key in ("auc","aupr"):
                    row["gated_minus_"+model+"_"+key]=row["gated_"+key]-row[model+"_"+key]
            rows.append(row)
            block.append(row)
        out=dict(pairs=len(seen),positives=sum(r["positives"] for r in block))
        for key in list(block[0])[4:]:
            values=np.array([r[key] for r in block])
            out[key]=stats(values)
            if "minus" in key:
                out[key].update(wins=int(sum(values>0)),ties=int(sum(values==0)),losses=int(sum(values<0)))
        output[ds]=out
        print(ds,{k:v for k,v in out.items() if k.endswith("aupr")})
    (args.destination/"summary.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    with (args.destination/"folds.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=="__main__":
    main()
