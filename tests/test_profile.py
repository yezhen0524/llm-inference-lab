import pytest
import torch
from inference.model import Config, Decoder, decode
from inference.scheduler import Request
from inference.budget import schedule_budget


@pytest.mark.parametrize('specs', [[(4,4),(4,4)],[(3,4),(7,3),(2,2)]])
def test_singleton_fastpath_preserves_trace_and_outputs(specs):
    torch.manual_seed(11)
    m=Decoder(Config(vocab=32,width=16,heads=4,layers=2,max_seq=32)).eval()
    req=[Request(str(i),0,tuple(range(p)),n) for i,(p,n) in enumerate(specs)]
    base,fast=[schedule_budget(m,req,4,64,32,singleton_fastpath=v,profile=True) for v in (False,True)]
    assert base['trace']==fast['trace'] and base['requests']==fast['requests']
    assert {r['id']:r['output'] for r in fast['requests']}=={r.id:decode(m,torch.tensor([r.prompt]),r.steps,True)[0][0].tolist() for r in req}
    assert fast['scheduler_kv_copy_bytes']<=base['scheduler_kv_copy_bytes']
    if fast['singleton_groups']:
        assert fast['scheduler_kv_copy_bytes']<base['scheduler_kv_copy_bytes']
    assert all(v>=0 for v in fast['phase_seconds'].values())
    assert sum(fast['phase_seconds'].values())==pytest.approx(fast['elapsed_seconds'])


def test_single_request_copy_elimination():
    m=Decoder(Config(vocab=32,width=16,heads=4,layers=2,max_seq=32)).eval()
    req=[Request('one',0,(1,2),3)]
    r=schedule_budget(m,req,1,16,16,singleton_fastpath=True)
    assert r['singleton_groups']==3 and r['scheduler_kv_copy_bytes']==0
    assert r['phase_seconds'] is None
