"""Calculate per-seed gains from the supplied pairs or the full GramVLA archives."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

fields = ['comparison', 'seed', 'step_reference', 'step_candidate',
          'rel_fd_reference', 'rms_fd_reference', 'rel_fd_candidate', 'rms_fd_candidate']

def archived_pairs(runs):
    for file, group in [('v4/decomp/block1_decomp.json', 'comparisons'),
                        ('v4/block2/block2_results.json', 'part1')]:
        for row in json.loads((runs / file).read_text(encoding='utf-8'))[group]:
            for pair in row['pairs']:
                if pair['in_gain']:
                    yield [row['name'], pair['seed'], pair['step_reference'], pair['step_candidate'],
                           *[pair[side+'_metrics'][key] for side in ['reference', 'candidate']
                             for key in ['rel_fd', 'rms_fd']]]

def aggregate(pairs):
    by_seed = defaultdict(list)
    for name, seed, _, _, *metrics in pairs:
        a, scale_a, b, scale_b = map(float, metrics)
        by_seed[name, int(seed)].append((1-b/a, 1-b*scale_b/(a*scale_a)))
    for (name, seed), rows in sorted(by_seed.items()):
        yield name, seed, len(rows), *map(median, zip(*rows))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, help='Use the full runs/ directory')
    args = parser.parse_args()
    if args.runs:
        pairs = archived_pairs(args.runs)
    else:
        with Path(__file__).with_name('pairs.csv').open(encoding='utf-8') as file:
            reader = csv.DictReader(file)
            if not set(fields).issubset(reader.fieldnames or []):
                raise ValueError('Invalid pairs.csv columns')
            pairs = [[row[key] for key in fields] for row in reader]
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['comparison','seed','pairs','relative_gain','rmse_gain'])
    writer.writerows(aggregate(pairs))
