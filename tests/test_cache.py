import pytest
import torch
from inference.model import Config, Decoder, cache_bytes, decode
from inference.device import resolve


def make():
    torch.manual_seed(9)
    return Decoder(Config(vocab=31,width=32,heads=4,layers=2,max_seq=32)).eval()


@pytest.mark.parametrize('chunks', [[1]*8, [3,2,3], [8]])
def test_cached_logits_match_full(chunks):
    model = make(); ids = torch.randint(31,(2,8))
    with torch.inference_mode():
        full,_ = model(ids)
        past=None; start=0; outputs=[]
        for n in chunks:
            logits,past=model(ids[:,start:start+n],past,use_cache=True)
            outputs.append(logits); start+=n
        torch.testing.assert_close(torch.cat(outputs,dim=1),full,atol=2e-6,rtol=2e-5)
        assert cache_bytes(past)==2*2*2*8*32*4


def test_greedy_matches():
    model=make(); prompt=torch.randint(31,(2,5))
    a,_=decode(model,prompt,7,False); b,past=decode(model,prompt,7,True)
    assert torch.equal(a,b)
    assert past[0][0].shape[-2]==11 # last emitted token has not been consumed


def test_causality():
    model=make(); a=torch.randint(31,(1,8)); b=a.clone(); b[:,5:]=(b[:,5:]+1)%31
    with torch.inference_mode():
        x,_=model(a); y,_=model(b)
    torch.testing.assert_close(x[:,:5],y[:,:5])


def test_context_limit():
    with pytest.raises(ValueError): make()(torch.zeros((1,33),dtype=torch.long))


def test_device_cpu():
    assert resolve('cpu').type=='cpu'


def test_last_projection_matches_full():
    m=make(); ids=torch.randint(31,(2,8))
    with torch.inference_mode():
        a,_=m(ids); b,_=m(ids,last_only=True)
    torch.testing.assert_close(a[:,-1:], b)
