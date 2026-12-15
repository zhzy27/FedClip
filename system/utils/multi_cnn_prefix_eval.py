"""Read-only full and factor-slot prefix observations for the K1 CNN."""
from contextlib import ExitStack, contextmanager
from functools import partial

from utils.multi_fc1_rank import use_prefix
from utils.multi_group_svd import DEFAULT_FACTORIZED_LAYERS, factorized_layers


FULL_RATE = .90
PREFIX_RATE = .37
DEFAULT_CLIENT_IDS = (0, 5, 10, 15)


def add_arguments(parser):
    parser.add_argument('--multi_cnn_prefix_eval_rounds', default=None,
                        help='Opt in to prefix diagnostics at comma-separated 1-based rounds')
    parser.add_argument('--multi_cnn_prefix_eval_client_ids', default=None,
                        help='Comma-separated .90 client IDs; defaults to 0,5,10,15')


def enabled(args):
    return getattr(args, 'multi_cnn_prefix_eval_rounds', None) is not None


def _indices(value, lower, upper, flag):
    try:
        numbers = [int(x.strip()) for x in value.split(',')] if isinstance(value, str) else list(value)
    except (ValueError, TypeError) as error:
        raise ValueError(f'{flag} expects comma-separated integers') from error
    if (not numbers or any(type(n) is not int or not lower <= n <= upper for n in numbers)
            or len(set(numbers)) != len(numbers)):
        raise ValueError(f'{flag} requires distinct integers in [{lower}, {upper}]')
    return sorted(numbers)


def validate(args):
    ids = getattr(args, 'multi_cnn_prefix_eval_client_ids', None)
    if not enabled(args):
        if ids is not None:
            raise ValueError('multi_cnn_prefix_eval_client_ids requires multi_cnn_prefix_eval_rounds')
        return
    if (args.algorithm != 'FedMultiGroupProj' or args.model_family != 'Decom_CNN-5-512'
            or not getattr(args, 'multi_svd', False) or args.num_server_models != 1
            or not getattr(args, 'multi_avg_proto_ablation', False)
            or factorized_layers(args) != DEFAULT_FACTORIZED_LAYERS):
        raise ValueError('Prefix diagnostics require the K1 low-rank CNN with conv2,fc1,fc2 factorized')
    rounds = _indices(args.multi_cnn_prefix_eval_rounds, 1, args.global_rounds+1, 'multi_cnn_prefix_eval_rounds')
    clients = _indices(DEFAULT_CLIENT_IDS if ids is None else ids, 0, args.num_clients-1,
                       'multi_cnn_prefix_eval_client_ids')
    mismatched = [cid for cid in clients if args.multi_svd_effective_ratios[
        args.multi_svd_effective_assignment[cid]] != FULL_RATE]
    if mismatched:
        raise ValueError(f'Prefix diagnostics require .90 clients; different assigned rate for {mismatched}')
    args.multi_cnn_prefix_eval_rounds = rounds
    args.multi_cnn_prefix_eval_client_ids = clients


def protocol(args):
    return dict(rounds=args.multi_cnn_prefix_eval_rounds, client_ids=args.multi_cnn_prefix_eval_client_ids,
                full_rank_rate=FULL_RATE, prefix_rank_rate=PREFIX_RATE, layers=list(DEFAULT_FACTORIZED_LAYERS),
                stages=['pre', 'post'], unit='fraction', method='same-model factor slots in download order',
                flips='same test batch; counts are stored on the prefix row for each pair')


def prefix_ranks(layers):
    return {name: max(1, round(PREFIX_RATE*layer.max_rank)) for name, layer in layers.items()}


@contextmanager
def use_factor_prefix(layers, ranks):
    if any(hasattr(layer, '_fc1_training_prefix') for layer in layers.values()):
        raise RuntimeError('Prefix observation requires a model outside the local rank schedule')
    with ExitStack() as stack:
        for name, layer in layers.items():
            stack.enter_context(use_prefix(layer, ranks[name], 0))
        yield


def observe_endpoints(server, stage, regular_evaluation, *, ce_client_ids=()):
    args = server.args
    number = server.loop_round+1
    def observe(client, **kwargs):
        if client.id in ce_client_ids:
            kwargs['test_ce'] = True
        return client.observe_models(**kwargs)

    if not enabled(args) or number not in args.multi_cnn_prefix_eval_rounds:
        return [row for client in server.clients for row in observe(client)] if regular_evaluation else None
    endpoints = []
    selected = set(args.multi_cnn_prefix_eval_client_ids)
    for client in server.clients:
        if client.id not in selected:
            if regular_evaluation:
                endpoints.extend(observe(client))
            continue
        layers = {name: client.model_set[0].get_submodule(name) for name in DEFAULT_FACTORIZED_LAYERS}
        full_ranks = {name: layer.rank for name, layer in layers.items()}
        ranks = prefix_ranks(layers)
        [full] = observe(client, prefix_context=partial(use_factor_prefix, layers, ranks))
        paired = full.pop('prefix_pair')
        prefix = dict(full, correct=paired['correct'], accuracy=paired['correct']/full['test_samples'],
                      prefix_correct_full_wrong=paired['prefix_correct_full_wrong'],
                      prefix_wrong_full_correct=paired['prefix_wrong_full_correct'])
        prefix.pop('test_ce', None)
        if 'extra_test_seconds' in paired:
            prefix['extra_test_seconds'] = paired['extra_test_seconds']
            server.cnn_prefix_seconds += paired['extra_test_seconds']
        if regular_evaluation:
            endpoints.append(full)
        for variant, rate, layer_ranks, row in (('full', FULL_RATE, full_ranks, full),
                                                ('prefix', PREFIX_RATE, ranks, prefix)):
            server.cnn_prefix_evaluations.append(dict(row, stage=stage, variant=variant, unit='fraction',
                loop_round=server.loop_round, completed_train_count=number, rank_rate=rate, layer_ranks=layer_ranks))
    return endpoints if regular_evaluation else None
