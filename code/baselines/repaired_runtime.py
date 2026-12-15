"""Resident method actors and durable, isolated cache namespaces."""

import hashlib

import json

import os

from pathlib import Path

import subprocess

import tempfile

import threading

import time

import numpy as np

from paper_baselines import runtime,LEGACY

from paper_source_loader import ROOT

from fast_paper_runtime import STOP,process_alive

from pipeline_cache import trim_cache



ACTORS={}

LOCK=threading.RLock()

SETTINGS={}

LAST_TRIM=0





def data_digest(path):

    digest=hashlib.sha256()

    # NPZ ZIP timestamps change between invocations; hash actual array contents.

    with np.load(path,allow_pickle=False) as data:

        for name in sorted(data.files):

            value=np.ascontiguousarray(data[name])

            digest.update((name+str(value.dtype)+str(value.shape)).encode())

            digest.update(memoryview(value).cast('B'))

    return digest.hexdigest()





def configure(out,fingerprint,cache_gb=20,max_resident=16):

    STOP.clear()

    SETTINGS.update(out=Path(out),fingerprint=fingerprint,cache_gb=cache_gb,max_resident=max_resident)





class Actor:

    def __init__(self,method):

        self.method=method;self.lock=threading.RLock();self.busy=False;self.last_used=time.monotonic()

        self.temp=tempfile.TemporaryDirectory(prefix='paper_resident_',ignore_cleanup_errors=True)

        self.home=Path(self.temp.name)

        exe=runtime(method);prefix=Path(exe).parent

        command=[exe,'-B','-u',str(ROOT/'repaired_worker.py'),'--inbox',str(self.home)]

        if method in LEGACY:command=[exe,'-B','-u',str(ROOT/'paper_legacy_bootstrap.py'),'--script']+command[3:]

        env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(self.home/'mplconfig'),CUBLAS_WORKSPACE_CONFIG=':4096:8')

        env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2')

        env['PATH']=os.pathsep.join([str(prefix),str(prefix/'Library/bin'),str(prefix/'Scripts'),env.get('PATH','')])

        if method in LEGACY:env.update(CUDA_VISIBLE_DEVICES='-1',TF_CPP_MIN_LOG_LEVEL='3')

        path=SETTINGS['out']/'logs'/'actors'/(method+'_'+self.home.name+'.log');path.parent.mkdir(parents=True,exist_ok=True)

        if path.exists() and path.stat().st_size>20*1024**2:os.replace(path,path.with_suffix('.previous.log'))

        self.log_path=path;self.log=path.open('a',encoding='utf-8')

        self.process=subprocess.Popen(command,cwd=self.home,env=env,stdout=self.log,stderr=subprocess.STDOUT)



    def close(self):

        if self.process.poll() is None:

            (self.home/'stop').touch()

            try:self.process.wait(timeout=2)

            except subprocess.TimeoutExpired:

                if os.name=='nt':

                    subprocess.run(['taskkill','/F','/T','/PID',str(self.process.pid)],capture_output=True)

                else:

                    self.process.terminate()

                try:self.process.wait(timeout=2)

                except Exception:pass

        try:self.log.close()

        except Exception:pass

        try:self.temp.cleanup()

        except Exception:pass





def close_all():

    with LOCK:

        for actor in ACTORS.values():

            try:actor.close()

            except Exception:pass

        ACTORS.clear()





def launch_group(method,items,data_file,seed,device,mgbod_device,log_path,callback,cache=True):

    if STOP.is_set():return

    with LOCK:

        for key,old in list(ACTORS.items()):

            if not old.busy and (old.process.poll() is not None or old.log_path.stat().st_size>20*1024**2):

                old.close();del ACTORS[key]

        actor=next((a for a in ACTORS.values() if a.method==method and not a.busy),None)

        if actor is None:

            if len(ACTORS)>=SETTINGS['max_resident']:

                idle=[(key,a) for key,a in ACTORS.items() if not a.busy]

                if not idle:raise RuntimeError('Resident limit must cover all active resource slots')

                key,victim=min(idle,key=lambda pair:pair[1].last_used)

                victim.close();del ACTORS[key]

            actor=Actor(method);ACTORS[actor.process.pid]=actor

        actor.busy=True

    try:

        return execute(actor,method,items,data_file,seed,device,mgbod_device,log_path,callback,cache)

    finally:

        with LOCK:
            actor.busy=False;actor.last_used=time.monotonic()
            if method in ('GBRAD','MGBOD','CAD','RoSAS','DeepSAD','DeepSVDD','DGBE-Lite'):
                actor.close();ACTORS.pop(actor.process.pid,None)





def execute(actor,method,items,data_file,seed,device,mgbod_device,log_path,callback,cache):

    with actor.lock,tempfile.TemporaryDirectory(prefix='paper_resident_job_') as td:

        if STOP.is_set():return

        work=Path(td);request=work/'request.json'

        request.write_text(json.dumps(dict(method=method,items=items,seed=int(seed),device=device,mgbod_device=mgbod_device,cache=cache)),encoding='utf-8')

        job=dict(work=str(work),request=str(request),data=str(data_file),seed=int(seed),method=method,device=device,mgbod_device=mgbod_device,

                 phase=Path(log_path).parent.parent.name,log=str(log_path),cache_root=str(SETTINGS['out']/'cache'),fingerprint=SETTINGS['fingerprint'],data_sha256=data_digest(data_file))

        tmp=actor.home/'job.tmp';tmp.write_text(json.dumps(job),encoding='utf-8');tmp.replace(actor.home/'job.json')

        seen=set();offset=0

        def consume():

            nonlocal offset

            path=work/'results.jsonl'

            if not path.exists():return

            with path.open('rb') as f:

                f.seek(offset)

                for line in f:

                    if not line.endswith(b'\n'):break

                    row=json.loads(line);offset=f.tell();i=row['index']

                    if i in seen:continue

                    scores=np.load(work/row['score_file'],allow_pickle=False) if row['status']=='OK' else None

                    row['worker_pid']=actor.process.pid

                    callback(row,scores);seen.add(i)

        while actor.process.poll() is None and not (work/'done.json').exists():

            consume()

            if STOP.wait(.1):

                try:actor.process.terminate()

                except OSError:pass

                actor.process.wait();break

        consume()

        stats=json.loads((work/'done.json').read_text(encoding='utf-8')) if (work/'done.json').exists() else {}

        if not STOP.is_set():

            for i,item in enumerate(items):

                if i not in seen:callback(dict(index=i,**item,status='ERROR',elapsed_seconds=0,error=stats.get('error','Resident worker exited: '+str(actor.process.returncode))),None)

        with LOCK:

            events=SETTINGS['out']/'worker_events.jsonl'

            with events.open('a',encoding='utf-8') as f:f.write(json.dumps(dict(time=time.time(),method=method,seed=seed,**stats))+'\n')

            global LAST_TRIM

            if time.monotonic()-LAST_TRIM>60:

                trim_cache(SETTINGS['out']/'cache',int(SETTINGS['cache_gb']*1024**3));LAST_TRIM=time.monotonic()

