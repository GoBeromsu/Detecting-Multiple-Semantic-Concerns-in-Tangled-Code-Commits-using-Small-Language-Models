"""Validate all outcomes and re-run the legacy dispatcher in a clean directory."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import pandas as pd
from validate import HERE, ROOT, validate, MODELS
from sensitivity import analyze


def run(raw, out, historical=False):
    report=validate(raw, historical=historical)
    out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(report).to_csv(out/'cell_counts.csv', index=False)
    analyze(raw, out/'sensitivity')
    with tempfile.TemporaryDirectory() as td:
        where=Path(td)
        for name in ('RQ','utils'):
            shutil.copytree(ROOT/name, where/name)
        for model in MODELS:
            shutil.copytree(raw/model, where/'results'/model)
        env=dict(os.environ,MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
        env['PYTHONPATH']=os.pathsep.join([str(where),env.get('PYTHONPATH','')])
        for script,args in [('data_aggregation/aggregate_experiments.py',[]),('run.py',['--all'])]:
            res=subprocess.run([sys.executable, 'RQ/analysis/'+script,*args],cwd=where,env=env,
                               capture_output=True,text=True)
            if res.returncode or 'Error processing' in res.stdout or '[FAILED]' in res.stdout:
                print(res.stdout[-2500:],res.stderr[-2500:]);raise RuntimeError(script)
            if args:
                assert res.stdout.count('[SUCCESS]')==17, res.stdout[-500:]
        folder=where/'results/analysis'
        csvs=list(folder.rglob('*.csv'))
        assert len(csvs)==15
        for file in csvs:
            target=out/'legacy'/file.relative_to(folder)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file,target)
        print('All 17 scripts completed; 15 legacy CSVs and 3 sensitivity tables exported.')


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python replication/r2/reproduce.py NEW_OUTPUT_DIR')
    run(HERE/'raw',Path(sys.argv[1]).resolve())
