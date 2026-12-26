"""Fixed-size partial participation for the K1 CNN ABC protocol."""
import math


def partial(args):
    return getattr(args, 'join_ratio', 1.) != 1.


def validate_participation(args):
    if not partial(args):
        return
    from utils.multi_group_svd import factorized_layers, DEFAULT_FACTORIZED_LAYERS
    ratio = args.join_ratio
    if not math.isfinite(ratio) or not 0 < ratio <= 1 or int(args.num_clients * ratio) < 1:
        raise ValueError('join_ratio must be finite in (0,1] and select at least one client')
    required = dict(algorithm='FedMultiGroupProj', model_family='Decom_CNN-5-512',
                    multi_svd=True, multi_avg_proto_ablation=True, num_server_models=1,
                    multi_group_mode='group_avg_only', multi_svd_aggregation='previous_tail_fill',
                    multi_fc1_local_mode='staged_weighted_frozen', multi_cnn_schedule_layers='all_factorized',
                    multi_proto_mode='none', multi_svd_init='low_rank_recovered', eval_gap=1)
    if (any(getattr(args, k, None) != v for k, v in required.items())
            or args.dataset not in ('Cifar100', 'TinyImagenet')
            or getattr(args, 'multi_cnn_local_warmup_rounds', 0) <= 0
            or factorized_layers(args) != DEFAULT_FACTORIZED_LAYERS
            or not getattr(args, 'multi_clip_mse_lambda', 0) > 0
            or any(getattr(args, k, False) for k in (
                'multi_no_pre_eval', 'multi_cnn_prefix_eval_rounds', 'multi_cnn_epoch_eval_rounds',
                'multi_cnn_svd_drift_diagnostics', 'multi_rank_spectrum', 'random_join_ratio',
                'client_drop_rate', 'train_slow_rate', 'send_slow_rate'))):
        raise ValueError('Partial participation requires K1 CNN ABC with previous_tail_fill, CLIP, '
                         'all_factorized staged_weighted_frozen with local warmup, Cifar100 or TinyImagenet, '
                         'every-round PRE/POST, fixed sampling and no drop/slow')


def plan(args):
    warmup = (getattr(args, 'multi_cnn_local_warmup_rounds', 0)
              or getattr(args, 'multi_resnet_local_warmup_rounds', 0))
    count = int(args.num_clients * args.join_ratio)
    staged = (getattr(args, 'multi_fc1_local_mode', 'full').startswith('staged_')
              or getattr(args, 'multi_resnet_local_mode', 'full').startswith('staged_'))
    return dict(registered=args.num_clients, selected_per_round=count, join_ratio=args.join_ratio,
                actual_rate=count/args.num_clients, rounds=args.global_rounds+1,
                rank_rates=getattr(args, 'multi_svd_effective_ratios', None),
                client_level_ids=getattr(args, 'multi_svd_effective_assignment', None),
                local_warmup_global_rounds=warmup, first_staged_round=warmup+1 if staged else None)


METRIC = 'all_registered_latest_local_including_initial_untrained'


def snapshot(server):
    return dict(selected_ids=[c.id for c in server.selected_clients],
                participation_rate=len(server.selected_clients)/server.num_clients,
                last_trained_rounds={c.id: c.last_trained_round for c in server.clients},
                evaluation_source=METRIC)


def observe(server, stage):
    """PRE on this draw only. POST includes unchanged test counts for every other ID."""
    selected = {c.id for c in server.selected_clients}
    rows = []
    for c in (server.selected_clients if stage == 'pre' else server.clients):
        cached = stage == 'post' and c.id not in selected and c.id in server.latest_tests
        if cached:
            row = server.latest_tests[c.id]
        else:
            [row] = c.observe_models()
            if stage == 'post':
                server.latest_tests[c.id] = row
        source = ('current_download' if stage == 'pre' else
                  'initial_untrained' if c.last_trained_round is None else 'latest_post_local')
        rows.append(dict(row, capacity_level=c.capacity_level, rank_rate=c.rank_rate,
                         selected_this_round=c.id in selected, last_trained_round=c.last_trained_round,
                         evaluation_source=source, cached=cached))
    return rows


def record(server, before, after, weighted):
    number = server.loop_round+1
    draw = [c.id for c in server.selected_clients]
    clients = list(range(server.num_clients))
    if [r['client_id'] for r in before] != draw or [r['client_id'] for r in after] != clients:
        raise RuntimeError('PRE must match draw order and POST must cover the entire registration')
    pre = {r['client_id']: r for r in before}
    for stage, records in [('pre', before), ('post', after)]:
        server.endpoint_records.extend(dict(row, loop_round=number-1, completed_train_count=number,
            stage=stage, phase='grouped', membership_status='fixed', assigned_model_id=0,
            selected_by_membership=1) for row in records)

    def metrics(ids):
        chosen = [i for i in draw if i in ids]
        current = [after[i] for i in ids]
        start = weighted([pre[i] for i in chosen]) if chosen else None
        end = weighted([after[i] for i in chosen]) if chosen else None
        return dict(loop_round=number-1, completed_train_count=number, member_ids=ids,
                    registered_count=len(ids), selected_ids=chosen, selected_count=len(chosen),
                    first_trained_count=sum(pre[i]['last_trained_round'] is None for i in chosen),
                    selected_pre_accuracy=start, selected_post_accuracy=end,
                    selected_finetune_gain=end-start if chosen else None,
                    selected_test_samples=sum(pre[i]['test_samples'] for i in chosen),
                    post_local_accuracy=weighted(current),
                    correct=sum(r['correct'] for r in current), test_samples=sum(r['test_samples'] for r in current),
                    unit='fraction', weighted_by='test_samples')

    point = dict(metrics(clients), phase='grouped', aggregation_mode=server.args.multi_group_mode,
                 server_aggregation=server.args.multi_svd_aggregation, spectral_mode='none')
    point.update(snapshot(server))
    server.group_records.append(dict(point, model_id=0, members=clients))
    point['evaluation_object'] = METRIC
    server.primary_records.append(point)
    server.rs_test_acc.append(point['post_local_accuracy'])
    for level, rate in enumerate(server.args.multi_svd_effective_ratios):
        ids = [c.id for c in server.clients if c.capacity_level == level]
        if ids:
            server.capacity_records.append(dict(metrics(ids), capacity_level=level, rank_rate=rate))
    print(f"R{number} all latest={point['post_local_accuracy']:.6f} selected={draw} "
          f"PRE={point['selected_pre_accuracy']:.6f} POST={point['selected_post_accuracy']:.6f}")
