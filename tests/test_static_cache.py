import pytest
import torch
from inference.model import Config, Decoder, decode
from inference.static_cache import StaticLayerCache, decode_static


@pytest.mark.parametrize('batch,steps', [(1, 1), (2, 5), (3, 8)])
def test_static_greedy_matches(batch, steps):
    torch.manual_seed(7)
    m = Decoder(Config(vocab=31,width=32,heads=4,layers=2,max_seq=32)).eval()
    prompt = torch.randint(31,(batch,7))
    a,_ = decode(m,prompt,steps,False)
    b,_ = decode(m,prompt,steps,True)
    c,past = decode_static(m,prompt,steps,capacity=32)
    assert torch.equal(a,b) and torch.equal(b,c)
    assert all(p.length == 7+steps-1 for p in past)
    assert sum(p.allocated_bytes for p in past) == 2*2*batch*32*32*4
    assert sum(p.used_bytes for p in past) == 2*2*batch*(7+steps-1)*32*4


@torch.inference_mode()
def test_static_chunk_logits():
    torch.manual_seed(8)
    m = Decoder(Config(vocab=31,width=32,heads=4,layers=2,max_seq=32)).eval()
    ids = torch.randint(31,(2,9))
    full,_ = m(ids)
    past = tuple(StaticLayerCache(2,4,16,8,device='cpu',dtype=torch.float32) for _ in range(2))
    pointers = [p.key.data_ptr() for p in past]
    outputs = []
    for chunk in ids.split([3,1,5],dim=1):
        logits,past = m(chunk,past,use_cache=True)
        outputs.append(logits)
    torch.testing.assert_close(torch.cat(outputs,dim=1),full,atol=2e-6,rtol=2e-5)
    assert pointers == [p.key.data_ptr() for p in past]


def test_overflow_is_rejected_without_advancing():
    p = StaticLayerCache(1,2,3,4,device='cpu',dtype=torch.float32)
    x = torch.zeros(1,2,2,4)
    p.append(x,x)
    with pytest.raises(ValueError): p.append(x,x)
    assert p.length == 2
    with pytest.raises(ValueError): p.append(x.double(),x.double())
    assert p.length == 2
