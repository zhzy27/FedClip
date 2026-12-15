"""Compare corresponding client/epoch records from four tail-fill experiments."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


MODES = ('none', 'band_reset', 'band_persistent', 'tail_clip')
COMPARISONS = ((1, 0), (2, 1), (3, 0))


def read(root, name):
    return json.loads((root / f'{name}.json').read_text(encoding='utf-8'))


def run_directory(path):
    if (path / 'cnn_epoch_test.json').is_file():
        return path
    runs = sorted(p.parent for p in path.glob('run_*/cnn_epoch_test.json'))
    if len(runs) != 1:
        raise ValueError(f'{path} needs one completed run, found {len(runs)}; pass its run directory explicitly')
    return runs[0]


def fingerprint(manifest):
    clip = manifest['clip_alignment']
    return (manifest['initial_parameter_sha256'], manifest['grouping']['context']['data_fingerprint'],
            manifest['svd_capacity_protocol'], manifest['loader'], manifest['optimizer'],
            manifest['actual_train_count'], manifest['grouping']['context']['training'],
            clip['cache_sha256'], clip['mapping_sha256'], clip['coefficient'])


def pair(rows_after, rows_before, keys, fields, label, match):
    def index(rows):
        indexed = {tuple(r[k] for k in keys): r for r in rows}
        if len(indexed) != len(rows) or not rows:
            raise ValueError(f'Empty or duplicate matched records for {label}')
        return indexed

    after, before = index(rows_after), index(rows_before)
    if after.keys() != before.keys():
        raise ValueError(f'Runs have different matched keys for {label}')
    output = []
    for key, lhs in after.items():
        rhs = before[key]
        if any(lhs[k] != rhs[k] for k in match):
            raise ValueError(f'Different matched sample sets for {label}: {key}')
        output.append(dict(zip(keys, key), comparison=label, **{k:lhs[k] for k in match},
            **{f'{field}_difference':lhs[field]-rhs[field] for field in fields}))
    return output


def costs(rows, warmup):
    measured = [r for r in rows if r['completed_train_count'] > warmup]
    if not measured:
        raise ValueError('No measured rounds after warm-up')
    fields = ('local_training_seconds', 'extra_evaluation_seconds', 'round_seconds')
    peak_fields = ('cuda_peak_allocated_bytes', 'cuda_peak_reserved_bytes')
    return dict(rounds=[r['completed_train_count'] for r in measured],
                **{k:mean(r[k] for r in measured) for k in fields},
                **{k:max((r[k] for r in measured if r[k] is not None), default=None) for k in peak_fields})


def write_table(root, name, rows):
    path = root / f'{name}.csv'
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(roots, output, warmup=1):
    roots = [run_directory(path) for path in roots]
    manifests = [read(root, 'manifest') for root in roots]
    if tuple(m['cnn_local_strategy']['mode'] for m in manifests) != MODES:
        raise ValueError('Pass run directories in order 01 none, 02 band_reset, 03 band_persistent, 04 tail_clip')
    if any(fingerprint(manifest) != fingerprint(manifests[0]) for manifest in manifests[1:]):
        raise ValueError('Mismatched data, initialization, capacity, core training settings or text anchors')
    tests = [read(root, 'cnn_epoch_test') for root in roots]
    cohorts = [read(root, 'cnn_epoch_cohorts') for root in roots]
    deltas = [read(root, 'cnn_epoch_deltas') for root in roots]
    paired_tests, paired_cohorts, paired_deltas = [], [], []
    round_key = ('completed_train_count',)
    metrics = ('accuracy','test_ce')
    for a, b in COMPARISONS:
        label = f'{a+1:02d}-{b+1:02d}'
        paired_tests.extend(pair(tests[a],tests[b],(*round_key,'client_id','epoch'),metrics,label,
                                 ('capacity_level','rank_rate','test_samples')))
        paired_cohorts.extend(pair(cohorts[a],cohorts[b],(*round_key,'cohort','capacity_level','epoch'),metrics,label,
                                   ('client_ids','rank_rate','test_samples')))
        paired_deltas.extend(pair(deltas[a],deltas[b],(*round_key,'cohort','capacity_level','from_epoch','to_epoch'),
                                  ('accuracy_change','test_ce_change'),label,('client_ids','rank_rate','test_samples')))
    budget = [read(root,'round_budget') for root in roots]
    steps = [[(r['actual_optimizer_steps'], r['actual_sample_visits']) for r in group] for group in budget]
    if any(trace != steps[0] for trace in steps[1:]):
        raise ValueError('Mismatched SGD steps or training sample visits')
    timing = [costs(rows,warmup) for rows in budget]
    if any(r['rounds'] != timing[0]['rounds'] for r in timing[1:]):
        raise ValueError('Mismatched measured rounds')
    summary = dict(
        timing_scope='same-device paired measurement required for cost ratios; see run environments',
        tail_clip_vs_none_training_ratio=timing[3]['local_training_seconds']/timing[0]['local_training_seconds'],
        runs=[dict(mode=mode, path=str(root.resolve()), counts=len(rows), environment=m['environment'],
                   primary=read(root,'primary_summary'), timing=t, late_directions=read(root,'cnn_epoch_directions'))
              for mode,root,rows,m,t in zip(MODES,roots,tests,manifests,timing)])
    output.mkdir(parents=True, exist_ok=False)
    for name, table in (('paired_epoch_clients',paired_tests), ('paired_epoch_cohorts',paired_cohorts),
                        ('paired_epoch_changes',paired_deltas)):
        write_table(output,name,table)
    (output/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
                                      encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', required=True, nargs=4, type=Path, metavar='RUN')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--warmup-rounds', type=int, default=1)
    args = parser.parse_args()
    if args.warmup_rounds < 0:
        parser.error('--warmup-rounds must be nonnegative')
    compare(args.runs, args.output_dir, args.warmup_rounds)


if __name__ == '__main__':
    main()
