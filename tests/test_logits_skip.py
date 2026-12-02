import pytest
import torch
from inference.model import Config, Decoder, decode
from inference.scheduler import Request
from inference.chunked_prefill import schedule_chunked


def model():
    torch.manual_seed(9)
    return Decoder(Config(vocab=64,width=16,heads=4,layers=2,max_seq=64)).eval()


@torch.inference_mode()
def test_cache_only_matches_full():
    m=model();ids=torch.tensor([[1,2,3]])
    _,a=m(ids,use_cache=True,last_only=True)
    logits,b=m(ids,use_cache=True,cache_only=True)
    assert logits is None
    for p,q in zip(a,b):
        for x,y in zip(p,q): torch.testing.assert_close(x,y)
    x,_=m(torch.tensor([[4]]),past=a,use_cache=True,last_only=True)
    y,_=m(torch.tensor([[4]]),past=b,use_cache=True,last_only=True)
    torch.testing.assert_close(x,y)
    with pytest.raises(ValueError): m(ids,cache_only=True)


@pytest.mark.parametrize('specs', [[(9,3),(9,2)],[(9,3),(3,2),(7,1)],[(1,4),(8,2)]])
def test_skip_matches_trace_and_ids(specs):
    m=model();req=[Request(str(i),0,tuple(range(p)),n) for i,(p,n) in enumerate(specs)]
    counts=[];results=[]
    for skip in (False,True):
        projected=[]
        hook=m.lm_head.register_forward_hook(lambda m,i,o:projected.append(o.shape[0]))
        try: results.append(schedule_chunked(m,req,3,64,6,3,skip_unused_logits=skip))
        finally: hook.remove()
        counts.append(sum(projected))
    a,b=results
    assert a['trace']==b['trace'] and a['requests']==b['requests']
    assert {q['id']:q['output'] for q in b['requests']}=={r.id:decode(m,torch.tensor([r.prompt]),r.steps,True)[0][0].tolist() for r in req}
    assert counts[1]<counts[0]


def test_mixed_emitting_group_is_not_skipped():
    m=model();req=[Request('short',0,(1,2,3),1),Request('long',0,(1,2,3,4,5,6),1)]
    counts=[]
    hook=m.lm_head.register_forward_hook(lambda m,i,o:counts.append(o.shape[0]))
    try: r=schedule_chunked(m,req,2,32,6,3,skip_unused_logits=True)
    finally: hook.remove()
    assert counts==[2,1] and r['trace'][0]['forwards']==1
    assert [e['emitted'] for e in r['trace'][0]['events']]==[1,0]
