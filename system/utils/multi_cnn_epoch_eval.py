"""Paired epoch endpoints and online training metrics for K1 CNN tail-fill runs."""
from collections import defaultdict
import time

import torch

from utils import multi_cnn_local_strategy as strategy
from utils.multi_cnn_prefix_eval import _indices


DELTAS = ((0, 5), (1, 5), (3, 5), (4, 5))


def add_arguments(parser):
    parser.add_argument('--multi_cnn_epoch_eval_rounds', default=None)
    parser.add_argument('--multi_cnn_epoch_eval_client_ids', default=None)
    parser.add_argument('--multi_cnn_band_unit_eval', type=int, choices=(0, 1), default=0)


def enabled(args):
    return getattr(args, 'multi_cnn_epoch_eval_rounds', None) is not None


def validate(args):
    ids = getattr(args, 'multi_cnn_epoch_eval_client_ids', None)
    unit = getattr(args, 'multi_cnn_band_unit_eval', 0)
    if not enabled(args):
        if ids is not None or unit:
            raise ValueError('Client selection and unit-band evaluation require multi_cnn_epoch_eval_rounds')
        return
    strategy.validate_scope(args)
    if getattr(args, 'multi_no_pre_eval', False) or args.eval_gap != 1 or args.local_epochs != 5:
        raise ValueError('CNN epoch diagnostics require PRE/POST evaluation each round and five local epochs')
    if getattr(args, 'multi_svd_local_epoch_diagnostics', 0):
        raise ValueError('Use one local epoch diagnostic protocol at a time')
    if unit and strategy.mode(args) not in strategy.BAND_MODES:
        raise ValueError('Unit-band evaluation requires a private rank-band strategy')
    args.multi_cnn_epoch_eval_rounds = _indices(args.multi_cnn_epoch_eval_rounds, 1, args.global_rounds+1,
                                              'multi_cnn_epoch_eval_rounds')
    args.multi_cnn_epoch_eval_client_ids = _indices(range(args.num_clients) if ids is None else ids, 0,
                                                   args.num_clients-1, 'multi_cnn_epoch_eval_client_ids')


def selected(args, loop, client_id=None):
    return (enabled(args) and loop+1 in args.multi_cnn_epoch_eval_rounds
            and (client_id is None or client_id in args.multi_cnn_epoch_eval_client_ids))


def protocol(args):
    return dict(rounds=args.multi_cnn_epoch_eval_rounds, client_ids=args.multi_cnn_epoch_eval_client_ids,
                epochs=list(range(6)), band_unit_eval=bool(getattr(args, 'multi_cnn_band_unit_eval', 0)),
                paired_delta_epochs=DELTAS, extra_test_epochs=[1, 2, 3, 4],
                test_metric='epoch endpoint tests; reuse ordinary PRE at epoch 0 and POST at epoch 5',
                online_training='update-before training logits/loss; sample-visit weighted CE, F, CLIP MSE and total',
                aggregation='test accuracy from summed correct/sample counts; CE weighted by test samples',
                extra_eval_time='intermediate, prefix and optional unit-band tests; PRE/POST wall time also includes prefix work')


def sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def observe(server, stage, evaluated, epoch_enabled):
    from utils.multi_cnn_prefix_eval import observe_endpoints

    observe_ce = server.args.multi_cnn_epoch_eval_client_ids if epoch_enabled else ()
    if not observe_ce:
        return observe_endpoints(server, stage, evaluated)
    sync(server.device)
    start = time.perf_counter()
    records = observe_endpoints(server, stage, evaluated, ce_client_ids=observe_ce)
    sync(server.device)
    server.cnn_endpoint_seconds += time.perf_counter()-start
    by_client = {r['client_id']: r for r in records}
    for client in server.clients:
        if client.id not in observe_ce:
            continue
        main = by_client[client.id]
        if stage == 'pre':
            client.cnn_epoch_tests = [test_row(client, 0, main, 'ordinary_pre')]
            client.cnn_epoch_online = []
        else:
            client.cnn_epoch_tests.append(test_row(client, 5, main, 'ordinary_post'))
            if getattr(server.args, 'multi_cnn_band_unit_eval', 0) and client.cnn_band_state.params:
                sync(client.device)
                tick = time.perf_counter()
                with strategy.unit_bands(client.model_set[0]):
                    [unit] = client.observe_models(test_ce=True)
                sync(client.device)
                elapsed = time.perf_counter()-tick
                server.cnn_unit_seconds += elapsed
                server.cnn_unit_evals.append(dict(test_row(client, 5, unit, 'unit_coefficients_post'),
                    learned_correct=main['correct'], learned_accuracy=main['accuracy'], learned_test_ce=main['test_ce'],
                    learned_minus_unit_accuracy=main['accuracy']-unit['accuracy'],
                    learned_minus_unit_test_ce=main['test_ce']-unit['test_ce'], evaluation_seconds=elapsed))
    return records


def identity(client, epoch):
    return dict(experiment=client.args.exp_name, loop_round=client.download_round,
                completed_train_count=client.download_round+1, client_id=client.id,
                capacity_level=client.capacity_level, rank_rate=client.rank_rate, epoch=epoch)


def test_row(client, epoch, row, source):
    return dict(identity(client, epoch), correct=row['correct'], test_samples=row['test_samples'],
                accuracy=row['accuracy'], test_ce=row['test_ce'], observation=source)


class OnlineEpoch:
    def __init__(self, device):
        self.correct = torch.zeros((), dtype=torch.int64, device=device)
        self.samples = self.steps = 0
        self.sums = [0.] * 5

    @torch.no_grad()
    def record(self, logits, labels, ce, f, clip, weighted_clip, total):
        count = len(labels)
        self.correct.add_((logits.detach().argmax(1) == labels).sum())
        self.samples += count
        self.steps += 1
        for i, value in enumerate((ce, f, clip, weighted_clip, total)):
            self.sums[i] += value*count

    def finish(self, client, epoch):
        ce, f, clip, weighted, total = [s/self.samples for s in self.sums]
        correct = int(self.correct)
        client.cnn_epoch_online.append(dict(identity(client, epoch), correct=correct, sample_visits=self.samples,
            optimizer_steps=self.steps, online_accuracy=correct/self.samples, online_ce=ce, online_weighted_f=f,
            online_raw_clip_mse=clip, online_weighted_clip_mse=weighted, online_total_loss=total,
            observation='training batches before their optimizer step', loss_denominator='training sample visits'))


def intermediate_test(client, epoch):
    sync(client.device)
    tick = time.perf_counter()
    [row] = client.observe_models(test_ce=True)
    sync(client.device)
    elapsed = time.perf_counter()-tick
    client.cnn_epoch_tests.append(dict(test_row(client, epoch, row, 'intermediate_test'), evaluation_seconds=elapsed))
    return elapsed


def aggregate_tests(rows):
    """Reduce only complete sample counts and sample-weighted CE for each cohort."""
    cohorts = defaultdict(list)
    seen = set()
    for r in rows:
        key = r['experiment'], r['completed_train_count'], r['epoch']
        identity_key = (*key, r['client_id'])
        if identity_key in seen:
            raise ValueError(f'Duplicate epoch test record: {identity_key}')
        seen.add(identity_key)
        cohorts[(*key, 'all', -1)].append(r)
        cohorts[(*key, 'capacity', r['capacity_level'])].append(r)
    result = []
    for (name, round_number, epoch, scope, level), cohort in sorted(cohorts.items()):
        samples = sum(r['test_samples'] for r in cohort)
        correct = sum(r['correct'] for r in cohort)
        result.append(dict(experiment=name, completed_train_count=round_number, epoch=epoch,
            cohort=scope, capacity_level=level if scope == 'capacity' else None,
            rank_rate=cohort[0]['rank_rate'] if scope == 'capacity' else None,
            client_ids=sorted(r['client_id'] for r in cohort), correct=correct, test_samples=samples,
            accuracy=correct/samples, test_ce=sum(r['test_ce']*r['test_samples'] for r in cohort)/samples))
    return result


def summarize_deltas(rows):
    rounds = defaultdict(dict)
    for r in rows:
        rounds[(r['experiment'], r['completed_train_count'], r['cohort'], r['capacity_level'])][r['epoch']] = r
    deltas = []
    for endpoints in rounds.values():
        if set(endpoints) != set(range(6)):
            raise ValueError('Expected exactly epoch 0–5 for each observed cohort')
        for start, end in DELTAS:
            before, after = endpoints[start], endpoints[end]
            if before['client_ids'] != after['client_ids'] or before['test_samples'] != after['test_samples']:
                raise ValueError('Mismatched cohort across local epoch comparison')
            keys = ('experiment', 'completed_train_count', 'cohort', 'capacity_level', 'rank_rate', 'client_ids', 'test_samples')
            deltas.append(dict({k: after[k] for k in keys}, from_epoch=start, to_epoch=end,
                accuracy_change=(after['correct']-before['correct'])/after['test_samples'],
                test_ce_change=after['test_ce']-before['test_ce']))
    return deltas


def direction_counts(deltas, *, late_from=50):
    counters = {}
    for r in deltas:
        if r['completed_train_count'] < late_from:
            continue
        keys = ('experiment', 'cohort', 'capacity_level', 'rank_rate', 'from_epoch', 'to_epoch')
        index = tuple(r[k] for k in keys)
        row = counters.setdefault(index, dict({k: r[k] for k in keys}, late_from_round=late_from,
            rounds=[], accuracy_up=0, accuracy_down=0, accuracy_equal=0,
            test_ce_up=0, test_ce_down=0, test_ce_equal=0))
        row['rounds'].append(r['completed_train_count'])
        for metric in ('accuracy', 'test_ce'):
            value = r[metric+'_change']
            row[metric+('_up' if value > 0 else '_down' if value < 0 else '_equal')] += 1
    return list(counters.values())


def tables(server):
    tests = server.cnn_epoch_tests
    expected_rounds = set(server.args.multi_cnn_epoch_eval_rounds).intersection(range(1, server.loop_round+2))
    expected = {(r, cid, e) for r in expected_rounds for cid in server.args.multi_cnn_epoch_eval_client_ids
                for e in range(6)}
    if len(tests) != len(expected) or {(r['completed_train_count'], r['client_id'], r['epoch']) for r in tests} != expected:
        raise RuntimeError('Incomplete or duplicate CNN epoch endpoint observations')
    epochs = aggregate_tests(tests)
    deltas = summarize_deltas(epochs)
    output = dict(cnn_epoch_test=tests, cnn_epoch_training=server.cnn_epoch_training, cnn_epoch_cohorts=epochs,
                  cnn_epoch_deltas=deltas, cnn_epoch_directions=direction_counts(deltas))
    if getattr(server.args, 'multi_cnn_band_unit_eval', 0):
        output['cnn_band_unit_eval'] = server.cnn_unit_evals
    return output
