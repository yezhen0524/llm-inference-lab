import pytest
import torch
from inference.model import Config,Decoder,decode
from inference.scheduler import Request
from inference.budget import schedule_budget
from inference.chunked_prefill import schedule_chunked


def model():
    torch.set_num_threads(1);torch.manual_seed(8)
    return Decoder(Config(vocab=32,width=16,heads=4,layers=2,max_seq=64)).eval()


@pytest.mark.parametrize('chunk',[1,3,8])
def test_heterogeneous_output_and_limits(chunk):
    m=model();req=[Request('a',0,tuple(range(11)),4),Request('b',0,(1,2),3),Request('c',1,tuple(range(7)),2),Request('d',2,(4,5),3)]
    r=schedule_chunked(m,req,3,32,8,chunk)
    assert {x['id']:x['output'] for x in r['requests']}=={q.id:decode(m,torch.tensor([q.prompt]),q.steps,True)[0][0].tolist() for q in req}
    for t in r['trace']:
        assert 0<t['input_tokens']<=8 and t['reserved']<=32 and t['active']<=3
        assert sum(e['input_tokens'] for e in t['events'])==t['input_tokens']
        assert len({e['id'] for e in t['events']})==len(t['events'])
        for e in t['events']:
            if e['phase']=='prefill':
                assert e['input_tokens']<=chunk
                if e['prefilled']<len(next(q.prompt for q in req if q.id==e['id'])): assert e['emitted']==0
            else: assert e['input_tokens']==e['emitted']==1
    with pytest.raises(ValueError): schedule_budget(m,req,3,32,8)


def test_decode_priority_and_first_token():
    req=[Request('a',0,(1,),4),Request('b',1,tuple(range(9)),1)]
    r=schedule_chunked(model(),req,2,16,4,4)
    assert r['finish_tick']==4
    assert next(x for x in r['requests'] if x['id']=='b')['first_tick']==4
    for t in r['trace'][1:]:
        assert sum(e['input_tokens'] for e in t['events'] if e['phase']=='decode')==1
        assert sum(e['input_tokens'] for e in t['events'] if e['phase']=='prefill')==3


def test_grouped_prefill_and_reservation_released():
    req=[Request('a',0,(1,2),1),Request('b',0,(1,2),1),Request('c',0,(2,3),1)]
    r=schedule_chunked(model(),req,3,4,4,2)
    assert r['trace'][0]['admitted']==['a','b'] and r['trace'][0]['forwards']==1
    assert r['trace'][1]['admitted']==['c'] and r['finish_tick']==2


def test_invalid_request_and_empty():
    m=model();assert schedule_chunked(m,[],2,8,4,2)['finish_tick']==0
    with pytest.raises(ValueError): schedule_chunked(m,[Request('a',0,(1,2,3),2)],2,3,4,2)
    with pytest.raises(ValueError): schedule_chunked(m,[Request('a',0,(1,),1)]*2,2,8,4,2)
