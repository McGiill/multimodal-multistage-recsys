"""Fresh-process loading comparison against a saved pre-change source snapshot."""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

START = time.perf_counter()


def memory() -> dict:
    """Windows working set, private committed bytes, and OS lifetime peak RSS."""
    if os.name != 'nt':
        raise RuntimeError('This measurement harness uses Windows process counters')
    class Counters(ctypes.Structure):
        _fields_ = [('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong)]+[(name,ctypes.c_size_t) for name in (
            'PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
            'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage')]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    api = ctypes.WinDLL('psapi',use_last_error=True)
    api.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong]
    if not api.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {'rss_bytes':counters.WorkingSetSize,'private_bytes':counters.PrivateUsage,'lifetime_peak_rss_bytes':counters.PeakWorkingSetSize}


def legacy_modules(snapshot: Path) -> None:
    for name,file in [('src.recommendation.onnx.runtime','runtime.py'),('src.serving.model_loader','model_loader.py')]:
        parent,leaf = name.rsplit('.',1)
        package = __import__(parent,fromlist=[leaf])
        spec = importlib.util.spec_from_file_location(name,snapshot/file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        setattr(package,leaf,module)


def worker(folder: Path, snapshot: Path, variant: str, output: Path, requests: int) -> None:
    if variant=='before':
        legacy_modules(snapshot)
    import pickle
    import numpy as np
    import torch
    from datetime import datetime, timezone
    from src.serving.model_loader import get_recommendation_models
    from src.recommendation.onnx.runtime import get_session
    from src.recommendation.session.encoder import model_path
    from src.recommendation import pipeline

    counts = {'torch_load':0,'pickle_load':0}
    torch_load,pickle_load = torch.load,pickle.load
    def counted_torch(*args,**kwargs):
        counts['torch_load'] += 1
        return torch_load(*args,**kwargs)
    def counted_pickle(*args,**kwargs):
        counts['pickle_load'] += 1
        return pickle_load(*args,**kwargs)
    torch.load,pickle.load = counted_torch,counted_pickle
    os.environ.update(REC_MODEL_DIR=str(folder),REC_INFERENCE_BACKEND='onnx',REC_REQUEST_REUSE='1',REC_CATALOG_REUSE='1')
    os.environ.pop('REC_DISTILLED_MODEL_DIR',None)
    before = memory()
    start = time.perf_counter()
    models = get_recommendation_models()
    session = get_session(str(folder),str(model_path(models.cfg)), 'onnx')
    # Touch the session vectors so memory-mapped data is included in RSS measurements.
    checksum = float(session._items.sum(dtype=np.float64))
    loaded = {'seconds':time.perf_counter()-start,'process_ready_seconds':time.perf_counter()-START,
              'memory':memory(),'before_memory':before,'checkpoint_reads':counts.copy(),'session_checksum':checksum}
    at = float(models.store.metadata['selection_cutoff'])+86400
    uid = models.store.users.user_id.iloc[0]
    h,_,_ = models.store.state(uid,at)
    clicks = [models.store.item_ids[x-1] for x in h if x>0][-3:]
    pipeline.MultiStageStrategy().recommend(uid,50,at=datetime.fromtimestamp(at,timezone.utc),session_clicks=clicks)
    ready = {'process_ready_seconds':time.perf_counter()-START,'memory':memory(),'checkpoint_reads':counts.copy()}
    records=[]
    if requests:
        users=np.random.default_rng(42).choice(models.store.users.user_id.to_numpy(),requests,replace=False).tolist()
        users[0]='loading-new-user'
        for i,uid in enumerate(users):
            h,_,_=models.store.state(uid,at)
            clicks=[models.store.item_ids[x-1] for x in h if x>0][-3:] if i%2 else []
            response=pipeline.MultiStageStrategy().recommend(uid,50,at=datetime.fromtimestamp(at,timezone.utc),
                session_clicks=clicks,audience=['all','men','women'][i%3])
            records.append([x.model_dump() for x in response.recommendations])
            if (i+1)%250==0:
                print(variant,'parity',i+1,flush=True)
        (output.parent/(output.stem+'_records.json')).write_text(json.dumps(records),encoding='utf-8')
    report={'variant':variant,'loaded':loaded,'after_first_recommendation':ready,'parity_requests':len(records)}
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


def run(folder: Path,snapshot: Path,output: Path) -> None:
    output.mkdir(parents=True,exist_ok=True)
    reports={'before':[],'after':[]}
    for trial in range(3):
        variants=['before','after'] if trial%2==0 else ['after','before']
        for variant in variants:
            dest=output/f'{variant}_{trial+1}.json'
            env=os.environ.copy()
            env.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
            proc=subprocess.run([sys.executable,'-m','src.recommendation.onnx.bench_loading','--worker','--model-dir',str(folder),
                '--baseline',str(snapshot),'--variant',variant,'--output',str(dest),'--requests','1000' if trial==0 else '0'],env=env)
            if proc.returncode:
                raise RuntimeError('Loading benchmark failed')
            reports[variant].append(json.loads(dest.read_text()))
    from src.recommendation.onnx.benchmark import compare_results
    before=json.loads((output/'before_1_records.json').read_text())
    after=json.loads((output/'after_1_records.json').read_text())
    summary={'scope':'Three fresh Python processes per variant; OS file cache not cleared; recommend and session loading only, not complete web server startup',
             'threads':4,'parity':compare_results(before,after),'all_recommendation_fields_equal':before==after,'median':{}}
    for name,rows in reports.items():
        summary['median'][name]={'load_seconds':statistics.median(x['loaded']['seconds'] for x in rows),
            'ready_seconds_including_imports':statistics.median(x['after_first_recommendation']['process_ready_seconds'] for x in rows),
            'checkpoint_reads':rows[0]['loaded']['checkpoint_reads'],
            'loaded_memory':{key:statistics.median(x['loaded']['memory'][key] for x in rows) for key in rows[0]['loaded']['memory']},
            'ready_memory':{key:statistics.median(x['after_first_recommendation']['memory'][key] for x in rows) for key in rows[0]['loaded']['memory']}}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--variant',choices=['before','after'])
    parser.add_argument('--requests',type=int,default=0)
    args=parser.parse_args()
    if args.worker:
        worker(args.model_dir.resolve(),args.baseline.resolve(),args.variant,args.output.resolve(),args.requests)
    else:
        run(args.model_dir.resolve(),args.baseline.resolve(),args.output.resolve())
