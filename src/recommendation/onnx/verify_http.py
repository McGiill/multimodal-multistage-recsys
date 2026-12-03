"""Benchmark an isolated verification API, including real Redis session ingestion."""
from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx
import numpy as np

from src.recommendation.onnx.benchmark import stats
from src.recommendation.ranking.features import FeatureStore


def run(url: str, folder: Path, output: Path, label: str) -> dict:
    if urlparse(url).hostname not in {'localhost','127.0.0.1'}:
        raise ValueError('Use an isolated local verification API; this test creates session events')
    store=FeatureStore.load(folder/'features')
    users=np.random.default_rng(42).choice(store.users.user_id.to_numpy(),110,replace=False).tolist()
    users[10]='onnx-verification-new-user'
    at=datetime.fromtimestamp(float(store.metadata['selection_cutoff'])+86400,timezone.utc)
    cases=[]
    for i,uid in enumerate(users):
        history,_,_=store.state(uid,at.timestamp())
        clicks=[store.item_ids[x-1] for x in history if x>0][-3:] if i%2 else []
        cases.append({'user':uid,'session':f'onnx-verify-{label}-{i}','clicks':clicks,'audience':['all','men','women'][i%3]})
    del store
    gc.collect()
    durations,server,records=[],[],[]
    version=None
    with httpx.Client(base_url=url,timeout=180,trust_env=False) as client:
        client.get('/health').raise_for_status()
        for case in cases:
            for j,pid in enumerate(case['clicks']):
                response=client.post('/api/events',json={'event_id':f"{case['session']}-{j}",'user_id':case['user'],
                    'session_id':case['session'],'event_type':'view','product_id':pid,
                    'timestamp':(at-timedelta(seconds=10-j)).isoformat(),'source':'onnx-verification'})
                response.raise_for_status()
        for i,case in enumerate(cases):
            start=time.perf_counter()
            response=client.get('/api/recommend',params={'user_id':case['user'],'session_id':case['session'],
                'audience':case['audience'],'at':at.isoformat(),'top_n':50})
            response.raise_for_status()
            data=response.json()
            duration=(time.perf_counter()-start)*1000
            assert {'user_id','recommendations','pipeline_latency','session_context'} <= data.keys()
            assert len(data['recommendations'])==50
            assert all({'product_id','score','reason','is_exploration'} <= r.keys() for r in data['recommendations'])
            if case['clicks']:
                assert data['session_context']['recent_clicks']==case['clicks']
            version=data.get('model_version')
            if i>=10:
                durations.append(duration)
                server.append(data['pipeline_latency']['total_ms'])
                records.append(data['recommendations'])
    result={'variant':label,'scope':'Real HTTP to isolated Docker API; Redis sessions populated through /api/events; search and external preference API excluded',
        'warmup':10,'requests':100,'concurrency':1,'top_n':50,'at':at.isoformat(),'seed':42,
        'session_requests':sum(bool(c['clicks']) for c in cases[10:]),'model_version':version,
        'http':stats(durations),'server_pipeline':stats(server),'response_schema_validated':True,
        'session_context_validated':True,'passed_100ms_p95':bool(np.percentile(durations,95)<=100)}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    output.with_name(output.stem+'_recommendations.json').write_text(json.dumps(records),encoding='utf-8')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:18000')
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--label',required=True)
    args=parser.parse_args()
    print(json.dumps(run(args.url,args.model_dir.resolve(),args.output,args.label),indent=2))
