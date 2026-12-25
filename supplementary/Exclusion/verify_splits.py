"""Verify S31 numerical records against the original splits in the code release."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
runs=Path(sys.argv[2]) if len(sys.argv)>2 else here/'runs'
root=Path(sys.argv[1])/'reference_splits'
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
for sc,remove in json.loads((here/'design.json').read_text(encoding='utf8'))['filters'].items():
 for f in range(1,11):
  file='fold_%02d'%f
  info=json.loads((runs/sc/(file+'.json')).read_text(encoding='utf8'))
  a=info['audit'];h=a['input_hashes']
  ref=root/sc.split('_')[0]/(file+'.npz')
  assert hashlib.sha256(ref.read_bytes()).hexdigest()==a['reference_split_sha256']
  with np.load(ref,allow_pickle=False) as z:
   def cut(k):
    p=z[k];ok=~np.isin(p[:,0],remove);p=p[ok];p[:,0]-=np.searchsorted(remove,p[:,0])
    return p,z[k+'_y'][ok]
   fit,y=cut('fit');pos=fit[y>0];b=np.zeros(a['shape'],np.float32);b[tuple(pos.T)]=1.
   assert digest(b)==h['graph'] and len(pos)==int(b.sum())==a['fit_pos'] and 2*len(pos)==a['fit_n']
   for k in ['val','test']:
    s,t=cut(k)
    assert digest(s)==h[k] and digest(t)==h[k+'_y'] and not b[tuple(s.T)].any()
   assert info['effective']['batch_size']==1024 and info['effective']['seed']==42+f
 print(sc,'10/10 reference folds verified')
