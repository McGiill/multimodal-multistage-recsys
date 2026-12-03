"""Held-out component and end-to-end checks; no production model replacement."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.common.config import ROOT
from src.evaluation.metrics import hit_rate_at_k, ndcg_at_k
from src.evaluation.user_targets import load_user_targets
from src.recommendation import pipeline
from src.recommendation.final_rank.train import user_pool
from src.recommendation.onnx.benchmark import compare_results, stats
from src.recommendation.onnx.distill_suite import outputs, session_data, subset, user_data, write_json
from src.recommendation.onnx.runtime import UserTower, SessionEncoder, digest, session
from src.recommendation.reranking.stage2 import get_rerank_service
from src.recommendation.session.encoder import SessionModel, model_path
from src.serving.model_loader import RecommendationModels


class CompactFinal:
    def __init__(self, path: Path, threads: int):
        self.runtime = session(path,threads)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not len(X):
            return np.empty(0,np.float32)
        logit = self.runtime.run(None,{'features':X.astype(np.float32)})[0].ravel()
        return (1/(1+np.exp(-np.clip(logit,-30,30)))).astype(np.float32)


def microbench(teacher, student, data: dict, repeats: int = 100) -> dict:
    elapsed = {'teacher':[],'student':[]}
    for i in range(repeats+10):
        pairs = [('teacher',teacher),('student',student)]
        if i%2:
            pairs.reverse()
        for name,model in pairs:
            start = time.perf_counter()
            model.run(None,data)
            duration = (time.perf_counter()-start)*1000
            if i>=10:
                elapsed[name].append(duration)
    return {k:stats(v) for k,v in elapsed.items()}


def session_metrics(q: np.ndarray, data: dict, sm: SessionModel) -> dict:
    hit, rr = 0,0.
    for start in range(0,len(q),128):
        s = q[start:start+128] @ sm._items.T
        s[:,~sm.trained] = -np.inf
        seq = data['seq'][start:start+128]
        s[np.arange(len(s))[:,None],seq] = -np.inf
        target = data['target'][start:start+128]
        target_score = s[np.arange(len(s)),target]
        rank = (s > target_score[:,None]).sum(1)+1
        good = (rank<=20)&np.isfinite(target_score)
        hit += int(good.sum())
        rr += float(np.sum(good/rank))
    return {'examples':len(q),'hit_rate_at_20':hit/len(q),'mrr_at_20':rr/len(q)}


def run(folder: Path, out: Path) -> dict:
    completed = json.loads((out/'training_complete.json').read_text())
    cfg = completed['config']
    torch.set_num_threads(cfg['threads'])
    for name,sha in completed['teacher_sha256'].items():
        if digest(folder/name)!=sha:
            raise ValueError('Teacher changed: '+name)
    for name,sha in completed['student_sha256'].items():
        if digest(out/f'{name}.onnx')!=sha:
            raise ValueError('Student changed: '+name)
    base = RecommendationModels(folder,'torch')
    source = Path(base.store.metadata['source_data_dir'])
    source = source if source.is_absolute() else ROOT/source
    sm = SessionModel.load(model_path(base.cfg))
    if digest(model_path(base.cfg)) != completed['session_sha256']:
        raise ValueError('Session teacher changed')
    report = {'selection':'Frozen settings; sequence checkpoint uses valid cosine only; final tree fixed 80 iterations; no test tuning',
              'components':{},'user_test':{},'parity':{},'active_session_replay':{},'quality_gates':{}}
    for kind in ('user','session'):
        data = user_data(base,'test',cfg) if kind=='user' else session_data(base,sm,'test',cfg)
        keys = ['profile','history','length'] if kind=='user' else ['seq','length']
        ort_teacher = session(folder/'onnx'/('user_tower.onnx' if kind=='user' else 'session.onnx'),cfg['threads'])
        ort_student = session(out/f'{kind}.onnx',cfg['threads'])
        predicted = {}
        for name,model in [('teacher',ort_teacher),('student',ort_student)]:
            predicted[name] = np.concatenate([model.run(None,{k:data[k][i:i+512] for k in keys})[0] for i in range(0,len(data[keys[0]]),512)])
        metrics = {'examples':len(predicted['teacher']),
                   'cosine':float(np.mean(np.sum(predicted['teacher']*predicted['student'],axis=1))),
                   'rmse':float(np.sqrt(np.mean((predicted['teacher']-predicted['student'])**2))),
                   'microbenchmark_batch_1':microbench(ort_teacher,ort_student,{k:data[k][:1] for k in keys}),
                   'student_bytes':(out/f'{kind}.onnx').stat().st_size,
                   'teacher_bytes':(folder/'onnx'/('user_tower.onnx' if kind=='user' else 'session.onnx')).stat().st_size}
        if kind=='session':
            metrics['next_item'] = {name:session_metrics(q,data,sm) for name,q in predicted.items()}
        report['components'][kind] = metrics
        write_json(out/'evaluation_progress.json',report)
        print(kind,'component',json.dumps(metrics),flush=True)
    targets = load_user_targets(source,'test',base.store.pmap)
    chosen = subset(len(targets),cfg['evaluation']['users'],cfg['seed'])
    truth = [{base.store.item_ids[x-1] for x in targets.truth[i]} for i in chosen]
    report['eligible_users'] = len(targets)
    records = {}
    final_features = None
    for kind in ('teacher','user','final'):
        get_rerank_service.cache_clear()
        models = RecommendationModels(folder,'onnx')
        if kind=='user':
            models.tower = UserTower(out/'user.onnx',cfg['threads'])
            models.retriever.model = models.tower
        if kind=='final':
            models.final_ranker = CompactFinal(out/'final.onnx',cfg['threads'])
        ranked, recs, recalls, durations = [],[],[],[]
        with patch.object(pipeline,'get_recommendation_models',return_value=models):
            strategy = pipeline.MultiStageStrategy()
            for j,i in enumerate(chosen):
                uid,at = targets.users[i],float(targets.at[i])
                start = time.perf_counter()
                response = strategy.recommend(uid,50,at=datetime.fromtimestamp(at,timezone.utc),session_clicks=[])
                durations.append((time.perf_counter()-start)*1000)
                ranked.append([x.product_id for x in response.recommendations])
                recs.append([x.model_dump() for x in response.recommendations])
                if kind in ('teacher','user'):
                    ids,_,_ = models.retriever.retrieve(uid,300,at)
                    recalls.append(len(set(ids)&set(targets.truth[i]))/max(len(targets.truth[i]),1))
                if kind=='teacher' and final_features is None:
                    _,_,final_features = user_pool(models,models.final_context,uid,at)
                if (j+1)%250==0:
                    print('user-test',kind,j+1,flush=True)
        report['user_test'][kind] = {'users':len(chosen),'hit_rate_at_50':hit_rate_at_k(ranked,truth,50),
                                     'ndcg_at_50':ndcg_at_k(ranked,truth,50),
                                     'pipeline_latency_first_load_included':stats(durations)}
        if recalls:
            report['user_test'][kind]['recall_at_300'] = float(np.mean(recalls))
        records[kind] = recs
        if kind!='teacher':
            report['parity'][kind] = compare_results(records['teacher'],recs)
        write_json(out/'evaluation_progress.json',report)
    report['components']['final'] = {
        'teacher_bytes':(folder/'onnx/final_rank_0.onnx').stat().st_size,
        'student_bytes':(out/'final.onnx').stat().st_size,
        'microbenchmark_candidate_pool':microbench(session(folder/'onnx/final_rank_0.onnx',cfg['threads']),session(out/'final.onnx',cfg['threads']),{'features':final_features}),
        'pool_rows':len(final_features)}
    # A replay checks the branch that has actual session input. It is not a new user-level accuracy claim.
    active_records = {}
    for kind in ('teacher','session'):
        get_rerank_service.cache_clear()
        models = RecommendationModels(folder,'onnx')
        sm_replay = SessionModel.load(model_path(models.cfg))
        sm_replay.encoder = SessionEncoder(folder/'onnx/session.onnx' if kind=='teacher' else out/'session.onnx',cfg['threads'])
        recs,durations = [],[]
        with patch.object(pipeline,'get_recommendation_models',return_value=models), patch.object(pipeline,'_session_model',return_value=sm_replay):
            for i in chosen[:200]:
                uid,at = targets.users[i],float(targets.at[i])
                history,_,_ = models.store.state(uid,at)
                clicks = [models.store.item_ids[x-1] for x in history if x>0][-3:]
                start = time.perf_counter()
                response = pipeline.MultiStageStrategy().recommend(uid,50,at=datetime.fromtimestamp(at,timezone.utc),session_clicks=clicks)
                durations.append((time.perf_counter()-start)*1000)
                recs.append([x.model_dump() for x in response.recommendations])
        active_records[kind] = recs
        report['active_session_replay'][kind] = {'requests':len(recs),'scope':'last three saved history items replayed; not fresh test events','pipeline_latency_first_load_included':stats(durations)}
    report['active_session_replay']['parity'] = compare_results(active_records['teacher'],active_records['session'])
    gate = cfg['evaluation']
    teacher = report['user_test']['teacher']
    for kind in ('user','final'):
        student = report['user_test'][kind]
        checks = {'hit_rate':student['hit_rate_at_50']>=teacher['hit_rate_at_50']-gate['max_hit_rate_drop'],
                  'ndcg':student['ndcg_at_50']>=teacher['ndcg_at_50']-gate['max_ndcg_drop'],
                  'overlap':report['parity'][kind]['mean_set_overlap']>=gate['min_top50_overlap']}
        if kind=='user':
            checks['recall300'] = student['recall_at_300']>=teacher['recall_at_300']-gate['max_recall300_drop']
        report['quality_gates'][kind] = {'checks':checks,'passed':all(checks.values())}
    nxt = report['components']['session']['next_item']
    checks = {'next_item_hit20':nxt['student']['hit_rate_at_20']>=nxt['teacher']['hit_rate_at_20']-gate['max_session_hit20_drop'],
              'active_session_overlap':report['active_session_replay']['parity']['mean_set_overlap']>=gate['min_top50_overlap']}
    report['quality_gates']['session'] = {'checks':checks,'passed':all(checks.values())}
    report['default_replacement'] = False
    write_json(out/'evaluation.json',report)
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    with threadpool_limits(limits=4):
        result = run(args.model_dir.resolve(),args.output.resolve())
    print(json.dumps(result,indent=2))
