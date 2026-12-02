"""Generation streamer for batch-one greedy timing (no text decoding)."""
import time
import torch
from inference.device import synchronize


class TokenTimer:
    def __init__(self, prompt, device):
        self.prompt = prompt.detach().cpu().flatten().tolist()
        self.device = device
        self.seen_prompt = False
        self.ended = False
        self.ids = []
        self.stamps = []
        synchronize(device)
        self.start = time.perf_counter()

    def put(self, value):
        ids = value.detach().cpu().flatten().tolist()
        if not self.seen_prompt:
            if ids != self.prompt: raise ValueError('unexpected prompt callback')
            self.seen_prompt = True
            return
        if self.ended or len(ids) != 1: raise ValueError('requires one generated token per callback')
        synchronize(self.device)
        self.ids.extend(ids)
        self.stamps.append(time.perf_counter()-self.start)

    def end(self):
        self.ended = True

    def report(self, generated):
        expected = generated.detach().cpu().flatten().tolist()
        if not self.ended or not self.stamps or self.ids != expected:
            raise ValueError('streamed tokens do not match returned generation')
        return dict(first_token_seconds=self.stamps[0],
                    token_timestamps_seconds=self.stamps,
                    mean_decode_interval_seconds=(self.stamps[-1]-self.stamps[0])/(len(self.stamps)-1) if len(self.stamps)>1 else None)


@torch.inference_mode()
def timed_generate(model, ids, device, steps, cached, pad_token_id):
    if ids.ndim != 2 or ids.shape[0] != 1 or steps<1:
        raise ValueError('batch-one nonempty generation required')
    timer=TokenTimer(ids,device)
    generated=model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
        num_beams=1, use_cache=cached, max_new_tokens=steps, min_new_tokens=steps,
        pad_token_id=pad_token_id, streamer=timer)
    synchronize(device)
    elapsed=time.perf_counter()-timer.start
    new=generated[:,ids.shape[1]:]
    if new.shape[1]!=steps: raise RuntimeError('unexpected output length')
    return dict(seconds=elapsed,tokens_per_second=new.numel()/elapsed,generated_ids=new.cpu().tolist(),**timer.report(new))
