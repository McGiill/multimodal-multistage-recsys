"""Prepare immutable inference data once; serving never deserializes training models."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from src.recommendation.onnx.runtime import digest


def read_data(folder: Path, session_source: Path | None = None) -> dict:
    root = folder / 'onnx_serving'
    path = root / 'manifest.json'
    if not path.exists():
        raise FileNotFoundError('ONNX serving data missing; run python -m src.recommendation.onnx.serving_data --model-dir "'+str(folder)+'"')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 1:
        raise ValueError('Unsupported ONNX serving data version')
    for name, expected in manifest['source_sha256'].items():
        if digest(folder/name) != expected:
            raise ValueError('ONNX serving data source changed: '+name)
    if session_source is not None and digest(session_source) != manifest['session_source_sha256']:
        raise ValueError('ONNX serving data session checkpoint changed')
    for name, expected in manifest['data_sha256'].items():
        if digest(root/name) != expected:
            raise ValueError('ONNX serving data changed: '+name)
    return json.loads((root/'metadata.json').read_text(encoding='utf-8'))


def prepare(folder: Path, session_source: Path | None = None) -> dict:
    from src.recommendation.final_rank import FinalRanker
    from src.recommendation.session.encoder import SessionModel, model_path

    cfg = json.loads((folder/'config.json').read_text(encoding='utf-8'))
    source = session_source or (folder/'session_encoder.pt' if (folder/'session_encoder.pt').exists() else model_path(cfg))
    root = folder/'onnx_serving'
    if (root/'manifest.json').exists():
        read_data(folder,source)
        return json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    root.mkdir(exist_ok=True)
    sm = SessionModel.load(source)
    original = FinalRanker.load(folder) if (cfg.get('final_rank') or {}).get('enabled',False) else None
    metadata = {'session':{'config':asdict(sm.config),'product_ids':list(sm.index.product_ids),
                           'trained':np.flatnonzero(sm.trained).tolist()},
                'final_rank': {'features':list(original.features),'meta':original.meta} if original is not None else None}
    np.save(root/'session_items.npy',sm._items,allow_pickle=False)
    (root/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    sources = ['config.json','index_ids.json','features/metadata.json']
    if original is not None:
        sources.append('final_ranker.pkl')
    manifest = {'schema_version':1,'source_sha256':{name:digest(folder/name) for name in sources},
                'session_source_sha256':digest(source),
                'data_sha256':{name:digest(root/name) for name in ('metadata.json','session_items.npy')}}
    # Commit marker is written last; partial preparation is never used for serving.
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--session-model',type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.model_dir.resolve(),args.session_model),indent=2))
