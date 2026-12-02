from inference.operator_benchmark import run


def test_operator_profile_and_separate_trials():
    r=run(1)
    assert len(r['rows'])==2 and all(x['seconds']>0 for x in r['rows'])
    assert len(r['operators'])==2
    base,fast=[{e['name']:e['calls'] for e in x['events']} for x in r['operators']]
    assert base['aten::cat']>fast['aten::cat']>0
    assert base['aten::clone']>fast.get('aten::clone',0)
    assert r['rows'][0]['copy_bytes']>r['rows'][1]['copy_bytes']==0
