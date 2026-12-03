"""Compact encoders preserve output coordinates and length/padding semantics."""
import numpy as np
import pytest
import torch

pytest.importorskip('onnx')
pytest.importorskip('onnxruntime')

from src.recommendation.onnx.distill_suite import CompactUser, CompactSession
from src.recommendation.onnx.export import write_graph
from src.recommendation.onnx.runtime import session


@pytest.mark.parametrize('user', [True, False])
def test_compact_encoder_ignores_tokens_after_length(user):
    torch.manual_seed(42)
    items = torch.randn(20, 8)
    items[0] = 0
    model = (CompactUser(items, 4, 4, 3) if user else CompactSession(items, 4, 4)).eval()
    seq = torch.tensor([[1,2,3],[4,0,0]])
    length = torch.tensor([2,1])
    changed = torch.tensor([[1,2,19],[4,18,17]])
    profile = torch.zeros(2,3)
    with torch.inference_mode():
        a = model(profile,seq,length) if user else model(seq,length)
        b = model(profile,changed,length) if user else model(changed,length)
    torch.testing.assert_close(a,b)
    assert a.shape == (2,8)  # Keep teacher's coordinate dimension, not hidden size.
    torch.testing.assert_close(a.norm(dim=-1),torch.ones(2))


@pytest.mark.parametrize('user', [True, False])
def test_compact_onnx_supports_dynamic_batch_and_history(tmp_path,user):
    torch.manual_seed(42)
    items = torch.randn(20,8)
    items[0] = 0
    model = (CompactUser(items,4,4,3) if user else CompactSession(items,4,4)).eval()
    names = ['profile','history','length'] if user else ['seq','length']
    example = (torch.zeros(1,3),torch.ones(1,5,dtype=torch.long),torch.tensor([5])) if user else (torch.ones(1,5,dtype=torch.long),torch.tensor([5]))
    path = tmp_path/'compact.onnx'
    write_graph(model,example,names,path,{'opset':17},'history' if user else 'seq')
    ort = session(path,1)
    for batch,width in ((1,1),(3,7),(2,20)):
        seq = torch.randint(0,20,(batch,width))
        length = torch.arange(batch)%width+1
        args = (torch.randn(batch,3),seq,length) if user else (seq,length)
        with torch.inference_mode():
            expected = model(*args).numpy()
        actual = ort.run(None,{name:t.numpy() for name,t in zip(names,args)})[0]
        np.testing.assert_allclose(actual,expected,atol=1e-5,rtol=1e-5)
