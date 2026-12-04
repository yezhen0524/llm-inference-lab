import torch
from inference.model import Config,Decoder


@torch.inference_mode()
def test_noncontiguous_emitting_rows_preserve_logits_and_full_cache():
    torch.manual_seed(18)
    m=Decoder(Config(vocab=64,width=32,heads=4,layers=2,max_seq=32)).eval()
    ids=torch.randint(0,64,(4,8))
    _,past=m(ids[:,:4],use_cache=True)
    full,kvs=m(ids[:,4:],past=past,use_cache=True,last_only=True)
    rows=torch.tensor([1,3])
    small,others=m(ids[:,4:],past=past,use_cache=True,last_only=True,output_rows=rows)
    torch.testing.assert_close(small,full[rows])
    for pairs in zip(kvs,others):
        for a,b in zip(*pairs):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
