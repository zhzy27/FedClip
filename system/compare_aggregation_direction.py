"""Summarize completed aggregation-direction runs without loading any models."""
import argparse
import json
from pathlib import Path
from statistics import mean


WINDOWS = ((1, 40), (41, 70), (71, 100), (51, 100))


def read(root, filename):
    path = root / f'{filename}.json'
    return json.loads(path.read_text(encoding='utf-8'))


def by_window(rows, field, value_fields):
    result = {}
    for first, last in WINDOWS:
        subset = [row for row in rows if first <= row[field] <= last]
        if subset:
            result[f'R{first}-{last}'] = dict(points=len(subset), **{
                key: mean(values) if values else None
                for key in value_fields
                for values in ([r[key] for r in subset if r.get(key) is not None],)})
    return result


def outcomes(deltas):
    return dict(matched_rounds=len(deltas), a_wins=sum(x > 0 for x in deltas),
                ties=sum(x == 0 for x in deltas), b_wins=sum(x < 0 for x in deltas),
                mean_a_minus_b_pp=mean(deltas) if deltas else None)


def run(root):
    primary = read(root, 'primary_metrics')
    capacities = read(root, 'capacity_metrics')
    summary = read(root, 'primary_summary')
    trajectory = primary[0]['server_aggregation']
    manifest = read(root, 'manifest')
    coefficient = manifest['clip_alignment']['coefficient'] if 'clip_alignment' in manifest else 0.
    record = dict(run=str(root), trajectory=trajectory, clip_lambda=coefficient,
                  peak={key: summary[key] for key in ('best', 'best_completed_train_count', 'final')})
    record['capacity_pre_post'] = [dict(capacity_level=r['capacity_level'], rank_rate=r['rank_rate'],
        completed_train_count=r['completed_train_count'], **{k: r.get(k) for k in ('pre_local_accuracy', 'post_local_accuracy')})
        for r in capacities]
    record['training_curve_windows'] = by_window(primary, 'completed_train_count', ('post_local_accuracy',))
    pair_files = (root/'agg_direction.json').is_file()
    if pair_files:
        direction = [r for r in read(root, 'agg_direction') if r['layer']=='all_factorized']
        record['same_upload_direction_windows'] = by_window(direction, 'source_completed_train_count',
            ('normP','normF','alpha','cosine','direction_difference_relative','matched_difference_relative',
             'matched_written_norm_error'))
        comparisons = read(root, 'agg_candidate_comparisons')
        record['same_upload_candidate_comparisons'] = []
        for a, b, scope in sorted({(r['candidate_a'],r['candidate_b'],r['scope']) for r in comparisons if r['scope']!='client'}):
            rows = [r for r in comparisons if (r['candidate_a'],r['candidate_b'],r['scope'])==(a,b,scope)]
            record['same_upload_candidate_comparisons'].append(dict(candidate_a=a, candidate_b=b, scope=scope,
                **outcomes([r['accuracy_a_minus_b_pp'] for r in rows]),
                windows=by_window(rows, 'source_completed_train_count',
                                  ('accuracy_a_minus_b_pp','ce_a_minus_b','clip_mse_a_minus_b'))))
        record['same_upload_effects'] = dict(partition_vs_match='same direction, different magnitude if both updates nonzero',
                                          match_vs_fill='equal global three-layer norm, direction may differ')
    return record, {r['completed_train_count']: r['post_local_accuracy'] for r in primary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+', help='Directories containing each run primary_metrics.json')
    args = parser.parse_args()
    groups = {}
    for path in args.runs:
        report, curve = run(path)
        groups.setdefault(report['clip_lambda'], []).append((report, curve))
    result = []
    for coefficient, runs in sorted(groups.items()):
        comparisons = []
        for i, (a, ca) in enumerate(runs):
            for b, cb in runs[i+1:]:
                comparisons.append(dict(run_a=a['run'], run_b=b['run'], **outcomes(
                    [100*(ca[t]-cb[t]) for t in sorted(ca.keys() & cb.keys())])))
        result.append(dict(clip_lambda=coefficient, trajectories=[r for r,_ in runs],
                           cross_trajectory_post_local_comparisons=comparisons))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
