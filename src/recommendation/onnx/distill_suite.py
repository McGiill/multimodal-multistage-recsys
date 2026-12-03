"""Independent teacher-output distillation experiments; original bundles stay intact."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.common.config import ROOT, load_config
from src.recommendation.onnx.distill import select_rows
from src.recommendation.onnx.export import write_graph
from src.recommendation.onnx.runtime import digest, session
from src.recommendation.session.encoder import SessionModel, model_path
from src.recommendation.session.train import view_sessions, make_examples
from src.serving.model_loader import RecommendationModels


class CompactSequence(nn.Module):
    """Low-rank input table, smaller GRU, unchanged teacher output coordinates."""
    def __init__(self, items: torch.Tensor, rank: int, hidden: int, profile_dim: int = 0):
        super().__init__()
        _, _, vh = torch.linalg.svd(items, full_matrices=False)
        basis = vh[:rank].T
        factors = items @ basis
        factors[0] = 0
        self.embedding = nn.Embedding.from_pretrained(factors, freeze=False, padding_idx=0)
        self.projection = nn.Linear(rank, items.shape[1], bias=False)
        self.projection.weight.data.copy_(basis)
        self.gru = nn.GRU(rank, hidden, batch_first=True)
        self.out = nn.Sequential(nn.Linear(hidden + profile_dim, 64), nn.ReLU(), nn.Linear(64, items.shape[1]))

    def encode(self, seq: torch.Tensor, length: torch.Tensor, profile: torch.Tensor | None = None) -> torch.Tensor:
        x = self.embedding(seq)
        h, _ = self.gru(x)
        idx = (length - 1).view(-1, 1, 1)
        h = h.gather(1, idx.expand(-1, 1, h.shape[-1])).squeeze(1)
        last = x.gather(1, idx.expand(-1, 1, x.shape[-1])).squeeze(1)
        if profile is not None:
            h = torch.cat([h, profile], -1)
        return nn.functional.normalize(self.out(h) + self.projection(last), dim=-1)


class CompactUser(CompactSequence):
    def forward(self, profile: torch.Tensor, history: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        return self.encode(history, length, profile)


class CompactSession(CompactSequence):
    def forward(self, seq: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        return self.encode(seq, length)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def subset(n: int, cap: int, seed: int) -> np.ndarray:
    return np.sort(np.random.default_rng(seed).choice(n, min(n, cap), replace=False))


def user_data(models: RecommendationModels, split: str, cfg: dict) -> dict:
    with np.load(models.folder / 'ranking_examples_ctcvr.npz') as data:
        rows = select_rows({k: data[k] for k in ('split', 'mature')}, {'train':0,'valid':1,'test':2}[split], cfg['sequence'][split+'_rows'], cfg['seed'])
        return {k: data[src][rows] for k, src in [('profile','profile'),('history','history'),('length','length')]}


def session_data(models: RecommendationModels, sm: SessionModel, split: str, cfg: dict) -> dict:
    source = Path(models.store.metadata['source_data_dir'])
    source = source if source.is_absolute() else ROOT / source
    events = pd.read_parquet(source / 'splits' / f'{split}_events.parquet')
    # Keep student training before the ranking validation day as well.
    if split == 'train':
        events = events[events.timestamp < pd.Timestamp('2026-03-20')]
    seqs = [[i for i in sm.index.encode(s) if sm.trained[i]] for s in view_sessions(events)]
    seq, length, target = make_examples([s for s in seqs if len(s) >= 2], sm.config.max_len)
    keep = subset(len(target), cfg['sequence'][split+'_rows'], cfg['seed'])
    return {'seq':seq[keep], 'length':length[keep], 'target':target[keep]}


@torch.inference_mode()
def outputs(fn, data: dict, keys: list[str], batch: int = 512) -> np.ndarray:
    return np.concatenate([fn(*[torch.from_numpy(data[k][i:i+batch]) for k in keys]).numpy()
                           for i in range(0, len(data[keys[0]]), batch)])


def sequence_fit(models: RecommendationModels, sm: SessionModel, out: Path, cfg: dict, kind: str) -> dict:
    tc = cfg['sequence']
    torch.manual_seed(cfg['seed'])
    if kind == 'user':
        with torch.inference_mode():
            items = models.tower.item(torch.arange(len(models.store.item_ids)+1))
        student = CompactUser(items, tc['embedding_rank'], tc['hidden_dim'], models.store.metadata['profile_dim'])
        keys, teacher = ['profile','history','length'], models.tower.user
        data_fn = lambda split: user_data(models, split, cfg)
    else:
        items = sm.encoder.item_emb.weight.detach()
        student = CompactSession(items, tc['embedding_rank'], tc['hidden_dim'])
        keys, teacher = ['seq','length'], sm.encoder
        data_fn = lambda split: session_data(models, sm, split, cfg)
    train, valid = data_fn('train'), data_fn('valid')
    for label, data in [('train',train),('valid',valid)]:
        data['teacher'] = outputs(teacher, data, keys)
        np.savez_compressed(out/f'{kind}_{label}.npz', **data)
    tensors = {k:torch.from_numpy(v) for k,v in train.items()}
    valid_tensor = torch.from_numpy(valid['teacher'])
    opt = torch.optim.Adam(student.parameters(), lr=tc['lr'])
    rng = np.random.default_rng(cfg['seed'])
    best, state, logs = -float('inf'), None, []
    for epoch in range(tc['epochs']):
        student.train()
        order = rng.permutation(len(train[keys[0]]))
        total = 0
        for start in range(0,len(order),tc['batch_size']):
            ix = order[start:start+tc['batch_size']]
            prediction = student(*[tensors[k][ix] for k in keys])
            target = tensors['teacher'][ix]
            loss = (1-(prediction*target).sum(-1)).mean() + .1*nn.functional.mse_loss(prediction,target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(),5)
            opt.step()
            total += loss.item()*len(ix)
        student.eval()
        pred = torch.from_numpy(outputs(student,valid,keys))
        cosine = float((pred*valid_tensor).sum(-1).mean())
        row = {'epoch':epoch+1,'train_loss':total/len(order),'valid_cosine':cosine}
        logs.append(row)
        print(kind,json.dumps(row),flush=True)
        if cosine > best:
            best, state = cosine, copy.deepcopy(student.state_dict())
    student.load_state_dict(state)
    student.eval()
    torch.save({'state_dict':state,'config':cfg,'kind':kind},out/f'{kind}.pt')
    args = tuple(torch.from_numpy(valid[k][:1]) for k in keys)
    write_graph(student,args,keys,out/f'{kind}.onnx',load_config('onnx'),'history' if kind=='user' else 'seq')
    runtime = session(out/f'{kind}.onnx', cfg['threads'])
    for n in (1,17,512):
        feed = {k:valid[k][:n] for k in keys}
        np.testing.assert_allclose(runtime.run(None,feed)[0],outputs(student,feed,keys),atol=1e-5,rtol=1e-5)
    return {'train_rows':len(train[keys[0]]),'valid_rows':len(valid[keys[0]]),'logs':logs,
            'selected_epoch':max(logs,key=lambda x:x['valid_cosine'])['epoch'],
            'parameters':sum(p.numel() for p in student.parameters()),'onnx_bytes':(out/f'{kind}.onnx').stat().st_size}


def final_fit(folder: Path, out: Path, cfg: dict) -> dict:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    from src.recommendation.final_rank.train import user_pool
    models = RecommendationModels(folder,'onnx')
    source = Path(models.store.metadata['source_data_dir'])
    source = source if source.is_absolute() else ROOT/source
    data = {}
    rng = np.random.default_rng(cfg['seed'])
    for split in ('train','valid'):
        events = pd.read_parquet(source/'splits'/f'{split}_events.parquet')
        if split == 'train':
            events = events[events.timestamp < pd.Timestamp('2026-03-20')]
        times = events.groupby('user_id').timestamp.agg('max' if split=='train' else 'min')
        users = sorted(times.index)
        selected = subset(len(users),cfg['final_rank'][split+'_users'],cfg['seed'])
        chunks, targets = [], []
        for j,i in enumerate(selected):
            uid = users[i]
            at = times.loc[uid].timestamp()
            _,_,X = user_pool(models,models.final_context,uid,at)
            if split=='train':
                X = X[rng.choice(len(X),min(len(X),cfg['final_rank']['rows_per_user']),replace=False)]
            p = np.clip(models.final_ranker.predict(X),1e-6,1-1e-6)
            chunks.append(X)
            targets.append(np.log(p/(1-p)))
            if (j+1)%100==0:
                print('final features',split,j+1,flush=True)
        data[split] = (np.concatenate(chunks),np.concatenate(targets))
        np.savez_compressed(out/f'final_{split}.npz',features=data[split][0],teacher_logit=data[split][1])
    fc = cfg['final_rank']
    student = HistGradientBoostingRegressor(max_iter=fc['max_iter'],max_leaf_nodes=fc['max_leaf_nodes'],
        learning_rate=fc['learning_rate'],l2_regularization=1.,early_stopping=False,random_state=cfg['seed'])
    student.fit(*data['train'])
    graph = convert_sklearn(student,initial_types=[('features',FloatTensorType([None,data['train'][0].shape[1]]))],target_opset=load_config('onnx')['opset'])
    (out/'final.onnx').write_bytes(graph.SerializeToString())
    ort = session(out/'final.onnx',cfg['threads'])
    pred = ort.run(None,{'features':data['valid'][0][:1500]})[0].ravel()
    np.testing.assert_allclose(pred,student.predict(data['valid'][0][:1500]),rtol=1e-5,atol=1e-5)
    import pickle
    (out/'final.pkl').write_bytes(pickle.dumps(student))
    return {'train_rows':len(data['train'][1]),'valid_rows':len(data['valid'][1]),
            'valid_logit_rmse':float(np.sqrt(np.mean((student.predict(data['valid'][0])-data['valid'][1])**2))),
            'onnx_bytes':(out/'final.onnx').stat().st_size,'iterations':student.n_iter_}


def train(folder: Path, out: Path) -> None:
    if (out/'training_complete.json').exists():
        raise FileExistsError('Use a new experiment directory')
    out.mkdir(parents=True,exist_ok=True)
    cfg = load_config('distillation_suite')
    torch.set_num_threads(cfg['threads'])
    models = RecommendationModels(folder,'torch')
    sm = SessionModel.load(model_path(models.cfg))
    write_json(out/'frozen_config.json',cfg)
    results = {'config':cfg,'teacher_sha256':{name:digest(folder/name) for name in ('two_tower.pt','ranking_ctcvr.pt','final_ranker.pkl','config.json')},
               'session_sha256':digest(model_path(models.cfg)),'variants':{}}
    for kind in ('user','session'):
        results['variants'][kind] = sequence_fit(models,sm,out,cfg,kind)
        write_json(out/'training_progress.json',results)
    results['variants']['final'] = final_fit(folder,out,cfg)
    results['student_sha256'] = {name:digest(out/f'{name}.onnx') for name in ('user','session','final')}
    write_json(out/'training_complete.json',results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    train(args.model_dir.resolve(),args.output.resolve())
