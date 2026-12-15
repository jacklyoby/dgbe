"""Public baseline interface using isolated, hash-checked author workers."""
from pathlib import Path
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import numpy as np
from paper_config import SPECS,defaults
from paper_source_loader import ROOT,source_root

LEGACY={'REPEN','DevNet','FEAWAD','PReNet'}

def environment_snapshot():
    """Record installed distributions without importing model frameworks."""
    result={}
    for method in SPECS:
        exe=runtime(method)
        if exe in result:continue
        code="import sys,json;\ntry:\n import importlib.metadata as m\nexcept ImportError:\n import importlib_metadata as m\nnames=['numpy','scipy','scikit-learn','torch','pyod','tensorflow','keras','h5py']; out={'python':sys.version};\nfor n in names:\n try:out[n]=m.version(n)\n except m.PackageNotFoundError:pass\nprint(json.dumps(out))"
        p=subprocess.run([exe,'-c',code],capture_output=True,text=True)
        if p.returncode:raise RuntimeError('Cannot fingerprint runtime: '+p.stderr)
        result[exe]=json.loads(p.stdout)
    return result

def runtime(method):
    path=ROOT/'configs'/'paper_runtime_paths.json'
    settings=json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else {}
    executable=settings.get(method,settings.get('legacy_tensorflow_python')) if method in LEGACY else settings.get('modern_python',sys.executable)
    if not executable or not Path(executable).is_file():
        raise RuntimeError(f'{method}: original TensorFlow1/Keras environment is missing; run setup_paper_legacy.cmd and configure configs/paper_runtime_paths.json')
    return executable

def predict(method,p,xtr,semi_y,xv,yv,query,seed,device='cuda'):
    exe=runtime(method)
    with tempfile.TemporaryDirectory(prefix='dgbe_author_') as temp:
        work=Path(temp)
        np.savez(work/'data.npz',xtr=xtr,semi_y=semi_y,xv=xv,yv=yv,query=query)
        request=dict(method=method,parameters=p,seed=int(seed),device=str(device))
        (work/'request.json').write_text(json.dumps(request,allow_nan=False),encoding='utf-8')
        cmd=[exe,'-B','-u',str(ROOT/'paper_author_worker.py'),'--request',str(work/'request.json'),'--data',str(work/'data.npz'),'--output',str(work/'scores.npy')]
        if method in LEGACY:
            cmd=[exe,'-B','-u',str(ROOT/'paper_legacy_bootstrap.py'),'--script']+cmd[3:]
        # Logs are streamed so long original training jobs stay observable.
        prefix=str(Path(exe).parent)
        dll_path=os.pathsep.join([prefix,str(Path(prefix)/'Library/bin'),str(Path(prefix)/'Scripts'),os.environ.get('PATH','')])
        env={**os.environ,'PATH':dll_path,'PYTHONUTF8':'1','MPLBACKEND':'Agg','MPLCONFIGDIR':str(work/'mplconfig'),'CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        if method in LEGACY:env.update(CUDA_VISIBLE_DEVICES='-1',TF_CPP_MIN_LOG_LEVEL='2')
        proc=subprocess.run(cmd,cwd=work,env=env)
        if proc.returncode==3: raise ValueError('INVALID_CANDIDATE: upstream sample/ball count restriction; see worker message')
        if proc.returncode:raise RuntimeError(f'{method} upstream worker exited {proc.returncode}')
        scores=np.load(work/'scores.npy',allow_pickle=False)
    if len(scores)!=len(query) or not np.isfinite(scores).all():raise RuntimeError('Invalid author score vector')
    return scores

def fixed_configs(lite):
    result=defaults();result['DGBE-Lite']=dict(lite)
    audit=[dict(method=m,effective_parameters=result[m],parameter_source='paper_specific_no_Lite_override',section=s['section'],note=s['note']) for m,s in SPECS.items()]
    return result,audit

def preflight(methods=None):
    rows=[]
    for method in methods or SPECS:
        try:
            if method!='IsolationForest': source_root(method)
            exe=runtime(method)
            packages=['numpy','scipy','sklearn']
            packages+=['tensorflow','keras','IPython','matplotlib','pandas'] if method in LEGACY else ['torch','pyod','psutil','tqdm','pandas','matplotlib']
            code="import importlib.util; p="+repr(packages)+"; missing=[s for s in p if importlib.util.find_spec(s) is None]; print(missing); raise SystemExit(bool(missing))"
            proc=subprocess.run([exe,'-c',code],capture_output=True,text=True)
            if proc.returncode: raise RuntimeError(proc.stdout.strip() or proc.stderr.strip())
            rows.append(dict(method=method,status='READY',python=exe))
        except Exception as exc:rows.append(dict(method=method,status='BLOCKED',reason=str(exc)))
    return rows
