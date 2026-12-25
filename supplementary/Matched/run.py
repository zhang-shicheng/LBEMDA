"""Run all S32 folds using the public strict entry point without changing its code."""
from pathlib import Path
import argparse, subprocess,sys
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("code",type=Path,help="path to strict_revision")
p.add_argument("output",type=Path,help="new directory for runs")
p.add_argument("--device",default="cuda")
a=p.parse_args()
assert __debug__
a.output.mkdir(exist_ok=False,parents=True)
for ds in ("drugvirus","abiofilm"):
    def run(mode,variant="gated"):
        print(ds,mode,variant,flush=True)
        subprocess.run([sys.executable,"-B",str(a.code/"run_strict.py"),"--dataset",ds,"--output",str(a.output),"--device",a.device,"--mode",mode,"--variant",variant],check=True)
    for mode in ("prepare","check","gip"):
        run(mode)
    for v in ("prior","fixed","gated"):
        run("train",v)
        run("replay",v)
