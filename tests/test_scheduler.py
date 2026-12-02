import pytest
import torch
from inference.model import Config, Decoder, decode
from inference.scheduler import Request, schedule


def model():
    torch.set_num_threads(1)
    torch.manual_seed(4)
    return Decoder(Config(vocab=32,width=16,heads=4,layers=2,max_seq=32)).eval()


@pytest.mark.parametrize('policy',['static','continuous'])
def test_heterogeneous_requests_match_independent_decode(policy):
    m=model(); req=[Request('a',0,(1,2),2),Request('b',0,(3,4),5),Request('c',1,(5,6,7),3),Request('d',2,(9,),1)]
    result=schedule(m,req,2,policy)
    assert {r['id']:r['output'] for r in result['requests']} == {r.id:decode(m,torch.tensor([r.prompt]),r.steps,True)[0][0].tolist() for r in req}
    assert all(len(t['active'])<=2 and sum(t['groups'])==len(t['active']) for t in result['trace'])
    assert all(r['first_tick']>r['arrival'] and r['finish_tick']>=r['first_tick'] for r in result['requests'])
    assert result['trace'][0]['groups']==[2]


def test_continuous_refills_before_long_request_finishes():
    m=model(); req=[Request('a',0,(1,),1),Request('b',0,(2,),5),Request('c',1,(3,),2)]
    static=schedule(m,req,2,'static'); continuous=schedule(m,req,2,'continuous')
    assert static['finish_tick']==7 and continuous['finish_tick']==5
    assert continuous['trace'][1]['admitted']==['c']
    assert static['trace'][1]['admitted']==[]


def test_idle_gap_and_validation():
    m=model(); assert schedule(m,[],2,'continuous')['finish_tick']==0
    result=schedule(m,[Request('a',10,(1,),1)],1,'continuous')
    assert result['trace'][0]['tick']==10 and result['finish_tick']==11
    with pytest.raises(ValueError): schedule(m,[Request('a',0,(1,),0)],1,'continuous')
    with pytest.raises(ValueError): schedule(m,[Request('a',0,(1,),1)]*2,1,'static')
