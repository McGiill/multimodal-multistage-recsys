"""Isolated real HTTP experiment server; production defaults are never modified."""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np

from src.common.config import ROOT
from src.recommendation.onnx.benchmark import compare_results, stats
from src.recommendation.onnx.distill_suite import write_json
from src.recommendation.onnx.eval_suite import CompactFinal
from src.recommendation.onnx.runtime import UserTower, SessionEncoder, digest
from src.recommendation.session.encoder import SessionModel, model_path
from src.serving.model_loader import RecommendationModels


def serve(folder: Path, experiment: Path, variant: str, cases: Path, port: int) -> None:
    import uvicorn
    from src.recommendation import pipeline
    from src.serving import model_loader
    from src.serving.feature_store import get_feature_store

    saved = json.loads((experiment/'training_complete.json').read_text())
    for name,sha in saved['teacher_sha256'].items():
        if digest(folder/name)!=sha:
            raise ValueError('Teacher changed: '+name)
    for name,sha in saved['student_sha256'].items():
        if digest(experiment/f'{name}.onnx')!=sha:
            raise ValueError('Student changed: '+name)
    base_factory = model_loader.RecommendationModels
    session_override = None

    def factory(folder_arg, backend='torch', distilled_dir=None):
        nonlocal session_override
        model = base_factory(folder_arg,backend,distilled_dir)
        if variant=='user':
            model.tower = UserTower(experiment/'user.onnx',4)
            model.retriever.model = model.tower
        elif variant=='final':
            model.final_ranker = CompactFinal(experiment/'final.onnx',4)
        elif variant=='session':
            if digest(model_path(model.cfg))!=saved['session_sha256']:
                raise ValueError('Session teacher changed')
            session_override = SessionModel.load(model_path(model.cfg))
            session_override.encoder = SessionEncoder(experiment/'session.onnx',4)
        model.serving_version += '-suite-'+variant
        return model

    model_loader.RecommendationModels = factory
    original_session = pipeline._session_model
    def get_session(model,config):
        return session_override if variant=='session' and session_override is not None else original_session(model,config)
    pipeline._session_model = get_session
    store = get_feature_store()
    for i,row in enumerate(json.loads(cases.read_text())):
        store._sessions[f'suite-{i}'] = row['clicks']
    uvicorn.run('src.serving.main:app',host='127.0.0.1',port=port,workers=1,access_log=False)


def run(folder: Path, experiment: Path, output: Path, variants: list[str]) -> dict:
    base = RecommendationModels(folder,'onnx')
    users = np.random.default_rng(42).choice(base.store.users.user_id.to_numpy(),110,replace=False)
    at = float(base.store.metadata['selection_cutoff'])+86400
    date = datetime.fromtimestamp(at,timezone.utc).isoformat()
    cases = []
    for i,uid in enumerate(users):
        history,_,_ = base.store.state(uid,at)
        clicks = [base.store.item_ids[x-1] for x in history if x>0][-3:] if i%2 else []
        cases.append({'uid':uid,'clicks':clicks,'audience':['all','men','women'][i%3]})
    cases[10] = {'uid':'suite-new-user','clicks':[],'audience':'men'}
    output.parent.mkdir(parents=True,exist_ok=True)
    report = {'scope':'Actual loopback HTTP production app with experimental adapters in isolated child processes; half requests replay saved session history',
              'requests':100,'warmup':10,'concurrency':1,'threads':4,'variants':variants,'runs':{},'parity':{}}
    records = {}
    with tempfile.TemporaryDirectory(prefix='suite-http-') as tmp:
        cases_path = Path(tmp)/'cases.json'
        cases_path.write_text(json.dumps(cases),encoding='utf-8')
        for variant in variants:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0))
                port = sock.getsockname()[1]
            env = os.environ.copy()
            for name in ('REDIS_HOST','REC_DISTILLED_MODEL_DIR'):
                env.pop(name,None)
            env.update(REC_MODEL_DIR=str(folder),REC_INFERENCE_BACKEND='onnx',REC_REQUEST_REUSE='1',REC_CATALOG_REUSE='1',
                       PRELOAD_MODELS='0',EVENT_LOG_PATH=str(Path(tmp)/(variant+'.sqlite3')),
                       OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
            with (output.parent/f'suite_http_{variant}.log').open('w',encoding='utf-8') as log:
                proc = subprocess.Popen([sys.executable,'-m','src.recommendation.onnx.bench_suite','--serve','--model-dir',str(folder),
                    '--experiment',str(experiment),'--variant',variant,'--cases',str(cases_path),'--port',str(port)],cwd=ROOT,env=env,
                    stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                try:
                    with httpx.Client(base_url=f'http://127.0.0.1:{port}',timeout=120,trust_env=False) as client:
                        deadline = time.monotonic()+90
                        while True:
                            if proc.poll() is not None:
                                raise RuntimeError('Benchmark server exited; inspect log for '+variant)
                            try:
                                client.get('/health').raise_for_status()
                                break
                            except httpx.TransportError:
                                if time.monotonic()>deadline:
                                    raise TimeoutError('Benchmark startup timeout')
                                time.sleep(.1)
                        elapsed,recs,active = [],[],0
                        for i,case in enumerate(cases):
                            start = time.perf_counter()
                            response = client.get('/api/recommend',params={'user_id':case['uid'],'top_n':50,'at':date,
                                'audience':case['audience'],'session_id':f'suite-{i}'})
                            response.raise_for_status()
                            data = response.json()
                            duration = (time.perf_counter()-start)*1000
                            assert data['model_version'].endswith('-suite-'+variant)
                            if i>=10:
                                elapsed.append(duration)
                                recs.append(data['recommendations'])
                                active += int(bool(case['clicks']))
                        records[variant] = recs
                        report['runs'][variant] = {'http':stats(elapsed),'requests_with_session_input':active}
                        print(variant,json.dumps(report['runs'][variant]),flush=True)
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill(); proc.wait(timeout=10)
    for name in variants:
        if name!='teacher':
            report['parity'][name] = compare_results(records['teacher'],records[name])
    write_json(output,report)
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--output',type=Path)
    p.add_argument('--variants',default='teacher,user,session,final')
    p.add_argument('--serve',action='store_true')
    p.add_argument('--variant',choices=['teacher','user','session','final'])
    p.add_argument('--cases',type=Path)
    p.add_argument('--port',type=int)
    a = p.parse_args()
    if a.serve:
        serve(a.model_dir.resolve(),a.experiment.resolve(),a.variant,a.cases,a.port)
    else:
        print(json.dumps(run(a.model_dir.resolve(),a.experiment.resolve(),a.output,a.variants.split(',')),indent=2))
