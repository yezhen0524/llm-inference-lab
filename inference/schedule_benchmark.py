"""Paired scheduling experiment with real CPU forwards and logical-round metrics."""
import argparse
import json
from pathlib import Path
import statistics
import torch
from inference.model import Config, Decoder, decode
from inference.scheduler import Request, schedule


def run():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = Decoder(Config(vocab=64,width=32,heads=4,layers=2,max_seq=64)).eval()
    lengths = [2,12,3,7,4,10,2,6]
    requests = [Request(str(i),i//2,tuple((i+j)%64 for j in range(8+(i%2)*4)),n) for i,n in enumerate(lengths)]
    refs = {r.id:decode(model,torch.tensor([r.prompt]),r.steps,True)[0][0].tolist() for r in requests}
    cases = []
    for capacity in (2,4):
        for policy in ('static','continuous'):
            result = schedule(model,requests,capacity,policy)
            assert {r['id']:r['output'] for r in result['requests']} == refs
            result['summary'] = dict(rounds=result['finish_tick'],forward_calls=sum(len(t['groups']) for t in result['trace']),output_tokens=sum(lengths),mean_first_token_rounds=statistics.mean(r['first_tick']-r['arrival'] for r in result['requests']),mean_completion_rounds=statistics.mean(r['finish_tick']-r['arrival'] for r in result['requests']),slot_utilization=sum(lengths)/(capacity*result['finish_tick']))
            cases.append(result)
    return dict(scope='actual random-weight CPU decoder forwards; logical rounds, not measured GPU latency',torch=torch.__version__,seed=42,requests=[r.__dict__ for r in requests],correctness='all outputs match independent cached decoding',cases=cases)


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='artifacts/schedule.json'); a=p.parse_args()
    result=run(); path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8'); print([(r['policy'],r['capacity'],r['summary']) for r in result['cases']])
