"""Recompute the paired task metrics using only the archived item evidence."""
import argparse
import csv
import hashlib
import json
from math import comb, fsum, isfinite
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ID_DIGEST = 'd9ac482b2d7269438b56b2f348963aa5ca6ce92e510f9653afd5ccdf4a9a14f4'


def prediction(labels, lengths, logps):
    if len(labels) != 4 or len(set(labels)) != 4 or len(lengths) != 4 or len(logps) != 4:
        raise ValueError('Expected four distinct labelled choices')
    means = []
    for count, values in zip(lengths, logps, strict=True):
        if count <= 0 or len(values) != count or not all(isfinite(x) and x <= 0 for x in values):
            raise ValueError('Missing or invalid token log probabilities')
        means.append(fsum(values) / count)
    return labels[max(range(4), key=means.__getitem__)], means


def exact_p(fp_only, int_only):
    n = fp_only + int_only
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(fp_only, int_only) + 1)) / 2**n)


def summarize(data):
    rows = data['items']
    ids = [row['id'] for row in rows]
    if len(ids) != 64 or hashlib.sha256(('\n'.join(ids) + '\n').encode()).hexdigest() != ID_DIGEST:
        raise ValueError('IDs differ from the fixed four-choice ARC-Easy sample')
    details = []
    counts = dict(both_correct=0, fp32_only=0, int8_only=0, both_wrong=0)
    agreement = 0
    for row in rows:
        labels, gold = row['labels'], row['gold']
        if gold not in labels:
            raise ValueError('Gold key missing from choices')
        fp32, fp_scores = prediction(labels, row['answer_lengths'], row['fp32'])
        int8, int_scores = prediction(labels, row['answer_lengths'], row['int8'])
        key = {(True, True): 'both_correct', (True, False): 'fp32_only',
               (False, True): 'int8_only', (False, False): 'both_wrong'}[fp32 == gold, int8 == gold]
        counts[key] += 1
        agreement += fp32 == int8
        details.append((row['id'], gold, fp32, int8, *labels, *fp_scores, *int_scores))
    n = len(rows)
    fp_hits = counts['both_correct'] + counts['fp32_only']
    int_hits = counts['both_correct'] + counts['int8_only']
    return {'eligible': data['eligible'], 'n': n, 'fp32_hits': fp_hits, 'int8_hits': int_hits,
            'fp32_accuracy': fp_hits/n, 'int8_accuracy': int_hits/n, 'accuracy_delta': (int_hits-fp_hits)/n,
            'prediction_agreement': agreement, 'prediction_disagreement': n-agreement, 'paired': counts,
            'exact_two_sided_mcnemar_p': exact_p(counts['fp32_only'], counts['int8_only'])}, details


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', nargs='?', default=HERE / 'raw.json', type=Path)
    parser.add_argument('--csv', action='store_true', help='Print each prediction and its four mean scores')
    args = parser.parse_args()
    summary, details = summarize(json.loads(args.raw.read_text()))
    if not args.csv:
        print(json.dumps(summary, indent=2))
    else:
        names = [f'{field}_{i + 1}' for field in ('label', 'fp32_score', 'int8_score') for i in range(4)]
        writer = csv.writer(sys.stdout, lineterminator='\n')
        writer.writerow(['id', 'gold', 'fp32', 'int8', *names])
        writer.writerows(details)
