import pytest
import torch
from inference.model import Config, Decoder
from inference.token_timing import TokenTimer, timed_generate


class ToyGenerate:
    """Exercise the streamer contract with actual small-decoder forwards, not HF."""
    def __init__(self):
        torch.manual_seed(7)
        self.model=Decoder(Config(vocab=32,width=16,heads=4,layers=2,max_seq=32)).eval()

    def generate(self, input_ids, streamer, use_cache, max_new_tokens, **kwargs):
        streamer.put(input_ids)
        ids=input_ids
        past=None
        for i in range(max_new_tokens):
            chunk=ids[:,-1:] if use_cache and i else ids
            logits,past=self.model(chunk,past=past,use_cache=use_cache,last_only=True)
            nxt=logits[:,-1,:].argmax(dim=-1).reshape(1,1)
            ids=torch.cat((ids,nxt),dim=1)
            streamer.put(nxt)
        streamer.end()
        return ids


def test_actual_toy_decoder_timing():
    torch.set_num_threads(1)
    model=ToyGenerate(); ids=torch.tensor([[1,2,3]])
    a,b=[timed_generate(model,ids,torch.device('cpu'),4,cache,0) for cache in (False,True)]
    assert a['generated_ids']==b['generated_ids']
    for r in (a,b):
        stamps=r['token_timestamps_seconds']
        assert len(stamps)==4 and stamps==sorted(stamps)
        assert 0<stamps[0]<=stamps[-1]<=r['seconds']


def test_prompt_mismatch():
    t=TokenTimer(torch.tensor([[1,2]]),torch.device('cpu'))
    with pytest.raises(ValueError): t.put(torch.tensor([[3]]))


def test_stream_mismatch():
    t=TokenTimer(torch.tensor([[1]]),torch.device('cpu'))
    t.put(torch.tensor([[1]])); t.put(torch.tensor([2])); t.end()
    with pytest.raises(ValueError): t.report(torch.tensor([[3]]))
