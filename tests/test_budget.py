import pytest
import torch
from inference.model import Config, Decoder, decode
from inference.scheduler import Request
from inference.budget import schedule_budget


def make():
    torch.manual_seed(42)
    return Decoder(Config(vocab=32,width=16,heads=4,layers=2,max_seq=32)).eval()


def test_budget_invariants_and_output():
    m=make(); req=[Request('a',0,(1,2,3),4),Request('b',0,(1,2,3,4),2),Request('c',1,(5,6),3)]
    result=schedule_budget(m,req,3,9,5)
    assert {r['id']:r['output'] for r in result['requests']} == {r.id:decode(m,torch.tensor([r.prompt]),r.steps,True)[0][0].tolist() for r in req}
    assert all(t['reserved']<=9 and t['input_tokens']<=5 and t['active']<=3 for t in result['trace'])
    assert result['trace'][0]['admitted']==['a']
    assert result['elapsed_seconds']>0


def test_strict_fcfs_no_bypass_and_release():
    req=[Request('a',0,(1,),3),Request('b',0,(1,2,3,4),1),Request('c',0,(2,),1)]
    r=schedule_budget(make(),req,3,5,5)
    assert r['trace'][0]['admitted']==['a']
    assert r['trace'][1]['admitted']==[]
    assert r['trace'][3]['admitted']==['b','c']


@pytest.mark.parametrize('kv,tokens',[(2,5),(10,2)])
def test_impossible_request_fails(kv,tokens):
    with pytest.raises(ValueError): schedule_budget(make(),[Request('a',0,(1,2,3),2)],1,kv,tokens)
