"""ONNX inference must not instantiate or deserialize training models."""
import json
from types import SimpleNamespace

import faiss
import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip('onnx')
pytest.importorskip('onnxruntime')

from src.recommendation.onnx import runtime, serving_data
from src.recommendation.onnx.export import SessionExport, write_graph
from src.recommendation.session.encoder import ItemIndex, SessionConfig, SessionEncoder, SessionModel


def forbidden(*args,**kwargs):
    raise AssertionError('Training model was loaded by ONNX serving')


@pytest.mark.parametrize('backend',['onnx','onnx-int8'])
def test_model_loader_skips_training_factories(tmp_path,monkeypatch,backend):
    from src.serving import model_loader
    cfg={'seed':42,'threads':1,'ranking':{},'final_rank':{'enabled':False}}
    (tmp_path/'config.json').write_text(json.dumps(cfg))
    (tmp_path/'index_ids.json').write_text(json.dumps(['A']))
    vectors=np.ones((1,2),np.float32)
    np.save(tmp_path/'item_vectors.npy',vectors)
    index=faiss.IndexFlatIP(2); index.add(vectors)
    faiss.serialize_index(index).tofile(tmp_path/'items.faiss')
    store=SimpleNamespace(item_ids=['A'],products=pd.DataFrame({'product_id':['A'],'category_l1':['Menswear']}))
    monkeypatch.setattr(model_loader.FeatureStore,'load',lambda path:store)
    monkeypatch.setattr(model_loader,'load_bundle',forbidden)
    monkeypatch.setattr(model_loader,'make_model',forbidden)
    monkeypatch.setattr(model_loader.FinalRanker,'load',forbidden)
    monkeypatch.setattr(torch,'load',forbidden)
    # Test constructor routing independently of graph execution (covered by real-model parity).
    def activate(model):
        model.tower=object(); model.ranker=object(); model.retriever.model=model.tower
    monkeypatch.setattr(runtime,'activate',activate)
    model=model_loader.RecommendationModels(tmp_path,backend)
    assert model.retriever.model is model.tower
    assert model.final_ranker is None


@pytest.fixture
def prepared_session(tmp_path):
    (tmp_path/'features').mkdir()
    (tmp_path/'features/metadata.json').write_text('{}')
    (tmp_path/'index_ids.json').write_text(json.dumps(['A','B']))
    (tmp_path/'config.json').write_text(json.dumps({'final_rank':{'enabled':False}}))
    cfg=SessionConfig(embedding_dim=4,hidden_dim=3,max_len=3)
    sm=SessionModel(SessionEncoder(3,4,3),ItemIndex(['A','B']),cfg,np.array([False,True,False]))
    source=tmp_path/'session_encoder.pt'
    sm.save(source)
    serving_data.prepare(tmp_path,source)
    return tmp_path,source,sm


@pytest.mark.parametrize('change',['data','source'])
def test_serving_data_rejects_mismatched_assets(prepared_session,change):
    folder,source,_=prepared_session
    assert serving_data.read_data(folder,source)['final_rank'] is None
    path=folder/'onnx_serving/session_items.npy' if change=='data' else source
    path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='changed'):
        serving_data.read_data(folder,source)


def test_session_onnx_does_not_load_checkpoint(prepared_session,monkeypatch):
    folder,source,original=prepared_session
    root=folder/'onnx'; root.mkdir()
    graph=root/'session.onnx'
    write_graph(SessionExport(original.encoder),(torch.tensor([[1,0,0]]),torch.tensor([1])),
                ['seq','length'],graph,{'opset':17},'seq')
    (root/'manifest.json').write_text(json.dumps({'session_source_sha256':runtime.digest(source),
        'onnx_sha256':{'session.onnx':runtime.digest(graph)}}))
    monkeypatch.setattr(torch,'load',forbidden)
    monkeypatch.setattr(SessionModel,'load',forbidden)
    runtime.get_session.cache_clear()
    loaded=runtime.get_session(str(folder),str(source),'onnx')
    for clicks in ([],['unknown'],['B'],['A'],['A','B','A']):
        np.testing.assert_allclose(loaded.score(clicks,['A','B','unknown']),original.score(clicks,['A','B','unknown']),atol=1e-6)
    assert not loaded._items.flags.writeable
    runtime.get_session.cache_clear()


def test_prepared_session_rejects_nonzero_untrained_rows(prepared_session):
    _,_,original=prepared_session
    items=original._items.copy(); items[2]=1
    with pytest.raises(ValueError,match='untrained'):
        SessionModel.from_inference(object(),original.index,original.config,items,original.trained)


def test_missing_serving_data_has_migration_instruction(tmp_path):
    with pytest.raises(FileNotFoundError,match='python -m src.recommendation.onnx.serving_data'):
        serving_data.read_data(tmp_path)
