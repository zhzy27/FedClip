"""Collected-count metrics and consistent CSV/JSON/H5 for fixed multi-groups."""
import csv
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

from common.experiment import code_version, environment, jsonable, write_json
from common.metrics import sample_weighted_accuracy, summarize_evaluations
from utils.group_projection import accuracy_statistics
from utils.target_projection import EPS, _delta, _dot, _cosine
from utils.training_logs import mirror_result
from utils import multi_group_svd as svd
from utils import single_avg_proto as avg_proto
from utils import multi_last_epoch_proto as post_proto
from utils import multi_group_head as _heads
from utils import multi_fc1_rank as fc1_rank
from utils import multi_cnn_prefix_eval as cnn_prefix
from utils import multi_cnn_tail_protect as cnn_tail_protect
from utils import multi_cnn_epoch_eval as cnn_epoch
from utils import multi_cnn_local_strategy as cnn_local
from utils import multi_resnet_svd as resnet
from utils import multi_participation as participation


def _weighted(rows):
    return sample_weighted_accuracy([r['correct'] for r in rows], [r['test_samples'] for r in rows],
                                    client_ids=[r['client_id'] for r in rows])


def record_evaluation(server, before, after):
    if getattr(server, 'partial_join', False):
        return participation.record(server, before, after, _weighted)
    loop, k, n = server.loop_round, server.K, server.num_clients
    def index(records):
        lookup = {(r['client_id'], r['model_id']): r for r in records}
        if len(records) != n*k or set(lookup) != {(i, j) for i in range(n) for j in range(k)}:
            raise ValueError('Require exactly N x K endpoint counts')
        for row in records:
            _weighted([row])  # Pure count validation, no model/data access.
        return lookup
    post, pre = index(after), index(before) if before is not None else None
    selected, selected_pre = [], []
    for cid in range(n):
        column = int(server.group_payload['client_to_model'][str(cid)])
        selected.append(post[cid, column])
        if pre is not None:
            selected_pre.append(pre[cid, column])
    point = dict(loop_round=loop, completed_train_count=loop+1,
        phase='grouped',
        evaluation_object='all_clients_fixed_membership_ordinary_post_local', unit='fraction',
        aggregation_mode=server.args.multi_group_mode,
        server_aggregation=getattr(server.args, 'multi_svd_aggregation', 'full_avg'),
        spectral_mode=getattr(server.args, 'multi_svd_spectral_mode', 'none'),
        post_local_accuracy=_weighted(selected),
        pre_local_accuracy=_weighted(selected_pre) if pre else None,
        pre_observed=pre is not None, test_samples=sum(r['test_samples'] for r in selected),
        correct=sum(r['correct'] for r in selected), member_ids=list(range(n)))
    if avg_proto.enabled(server.args):point['evaluation_object']='all_clients_ordinary_post_local_Avg_proto_ablation'
    point['same_round_finetune_gain'] = point['post_local_accuracy']-point['pre_local_accuracy'] if pre else None
    server.primary_records.append(point)
    server.rs_test_acc.append(point['post_local_accuracy'])
    for stage, records in [('pre', before), ('post', after)]:
        if records is not None:
            server.endpoint_records.extend(dict(loop_round=loop, completed_train_count=loop+1, stage=stage,
                phase='grouped', membership_status='fixed',
                assigned_model_id=int(server.group_payload['client_to_model'][str(row['client_id'])]),
                selected_by_membership=int(int(server.group_payload['client_to_model'][str(row['client_id'])]) == row['model_id']),
                **row) for row in records)
    for column, ids in enumerate(server.groups):
        members = [dict(post[cid, column], post_local_acc=post[cid, column]['accuracy'],
                        post_local_correct=post[cid, column]['correct']) for cid in ids]
        stats = accuracy_statistics(members, 'post_local_acc')
        record = dict(loop_round=loop, completed_train_count=loop+1, model_id=column, members=ids,
            phase='grouped',
            post_local_accuracy=_weighted([post[cid, column] for cid in ids]), worst=stats['worst'],
            std=stats['std'], macro_accuracy=stats['macro'], test_samples=sum(post[cid, column]['test_samples'] for cid in ids),
            correct=sum(post[cid, column]['correct'] for cid in ids),
            pre_local_accuracy=_weighted([pre[cid, column] for cid in ids]) if pre else None)
        record['same_round_finetune_gain'] = record['post_local_accuracy']-record['pre_local_accuracy'] if pre else None
        server.group_records.append(record)
    if svd.enabled(server.args):
        for level, ratio in enumerate(server.args.multi_svd_effective_ratios):
            ids = [cid for cid, assigned in enumerate(server.args.multi_svd_effective_assignment) if assigned == level]
            if not ids:
                continue
            rows = [selected[cid] for cid in ids]
            pre_rows = [selected_pre[cid] for cid in ids] if pre else None
            layer_metadata = {}
            if resnet.enabled(server.args):
                layer_metadata = dict(layer_ranks=resnet.actual_layer_ranks(server.clients[ids[0]]),
                                      server_aggregation=server.args.multi_svd_aggregation)
            server.capacity_records.append(dict(loop_round=loop, completed_train_count=loop+1,
                capacity_level=level, rank_rate=ratio, member_ids=ids, unit='fraction', weighted_by='test_samples',
                correct=sum(r['correct'] for r in rows), test_samples=sum(r['test_samples'] for r in rows),
                post_local_accuracy=_weighted(rows), pre_local_accuracy=_weighted(pre_rows) if pre else None,
                same_round_finetune_gain=_weighted(rows)-_weighted(pre_rows) if pre else None, **layer_metadata))
    print(f'Primary all {n} clients, fixed membership, test-sample weighted POST={100*point["post_local_accuracy"]:.6f}% '
          f'PRE={None if pre is None else 100*point["pre_local_accuracy"]}; gain={point["same_round_finetune_gain"]} (fraction)')


def record_warmup_evaluation(server, before, after):
    """No deployment rule exists yet: keep each column, never make a primary."""
    loop, k, n = server.loop_round, server.K, server.num_clients
    def index(records):
        lookup = {(r['client_id'], r['model_id']): r for r in records}
        if len(records) != n*k or set(lookup) != {(i,j) for i in range(n) for j in range(k)}:
            raise ValueError('Require N x K warmup endpoint counts')
        for row in records:
            _weighted([row])
        return lookup
    post, pre = index(after), index(before) if before is not None else None
    for stage, records in [('pre', before), ('post', after)]:
        if records is not None:
            server.endpoint_records.extend(dict(loop_round=loop, completed_train_count=loop+1, stage=stage,
                phase='warmup', assigned_model_id=None, selected_by_membership=None,
                membership_status='undetermined', **row) for row in records)
    for column in range(k):
        members = [post[cid,column] for cid in range(n)]
        record = dict(loop_round=loop, completed_train_count=loop+1, phase='warmup', model_id=column,
            evaluation_object=f'warmup_all_clients_model_{column}', unit='fraction', weighted_by='test_samples',
            post_local_accuracy=_weighted(members), correct=sum(r['correct'] for r in members),
            test_samples=sum(r['test_samples'] for r in members),
            pre_local_accuracy=_weighted([pre[cid,column] for cid in range(n)]) if pre else None)
        record['same_round_finetune_gain'] = record['post_local_accuracy']-record['pre_local_accuracy'] if pre else None
        server.warmup_records.append(record)
        print(f'Warmup model {column}, all {n} clients, sample-weighted post={100*record["post_local_accuracy"]:.6f}%; no assigned deployment/primary')


@torch.no_grad()
def model_geometry(server):
    for left in range(server.K):
        a = dict(server.global_model_set[left].named_parameters())
        for right in range(left+1, server.K):
            b = dict(server.global_model_set[right].named_parameters())
            difference = _delta(b, a)
            server.geometry_records.append(dict(loop_round=server.loop_round, completed_train_count=server.loop_round+1,
                left_model=left, right_model=right, parameter_distance=_dot(difference, difference)**.5,
                parameter_cosine=_cosine(_dot(a, b), _dot(a, a), _dot(b, b))))
            from utils import multi_group_head as multi_heads
            if multi_heads.enabled(server.args):server.geometry_records[-1]['parameter_scope']='full_server_including_actual_aggregated_fc3; not projection scope'


def _csv(path, rows):
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(jsonable(v), ensure_ascii=False, allow_nan=False) if isinstance(v, (list, dict)) else v
                         for key, v in row.items()} for row in rows)


def primary_summary(server):
    result = summarize_evaluations(server.primary_records, value_key='post_local_accuracy', unit='fraction',
        evaluation_object=(participation.METRIC if getattr(server, 'partial_join', False) else
            'all_clients_ordinary_post_local_Avg_proto_ablation' if avg_proto.enabled(server.args)
            else 'all_clients_fixed_membership_ordinary_post_local'))
    if getattr(server, 'partial_join', False):
        result['peak_includes_local_warmup'] = True
    result.update(member_ids=list(range(server.num_clients)), weighted_by='test_samples',
        evaluation_loop_rounds=[p['loop_round'] for p in server.primary_records],
        evaluation_completed_train_counts=[p['completed_train_count'] for p in server.primary_records],
        actual_train_count=server.loop_round+1, evaluation_count=len(server.primary_records),
        phase='grouped', warmup_train_count=min(server.loop_round+1, getattr(server.args,'multi_warmup_rounds',0)),
        grouped_train_count=max(0,server.loop_round+1-getattr(server.args,'multi_warmup_rounds',0)),
        last10_loop_rounds=[p['loop_round'] for p in server.primary_records[-10:]],
        last20_loop_rounds=[p['loop_round'] for p in server.primary_records[-20:]])
    if resnet.enabled(server.args):
        result['resnet_accuracy_windows'] = _resnet_accuracy_windows(server.primary_records)
    return result


def _resnet_accuracy_windows(records):
    points = {row['completed_train_count']: row['post_local_accuracy'] for row in records}

    def peak(first, last):
        rounds = [round_ for round_ in points if first <= round_ <= last]
        best = max(rounds, key=points.__getitem__) if rounds else None
        return dict(best=points.get(best), best_completed_train_count=best, evaluation_count=len(rounds))

    last20 = [value for round_, value in points.items() if 81 <= round_ <= 100]
    return dict(r1_r40=peak(1, 40), r41_r100=peak(41, 100), r40=points.get(40), r41=points.get(41),
                r100=points.get(100), r81_r100_mean=float(np.mean(last20)) if last20 else None,
                r81_r100_evaluation_count=len(last20))


def write_multi_manifest(server, path=None):
    summary = primary_summary(server) if server.primary_records else None
    groups = server.group_payload
    from utils.multi_group_protocol import grouping_protocol
    protocol = grouping_protocol(server.args)
    values = dict(algorithm=server.algorithm, aggregation_mode=server.args.multi_group_mode,
        server_model_count=server.K, client_count=server.num_clients,
        aggregation=dict(kernel='utils.group_projection.aggregate_group_updates',
            effective_group_mass=server.args.multi_group_weight if server.args.multi_group_mode=='group_projection_softmax' else 1.,
            effective_outside_mass=1-server.args.multi_group_weight if server.args.multi_group_mode=='group_projection_softmax' else 0.,
            group_softmax_tau=server.args.group_softmax_tau, epsilon=EPS),
        **svd.model_spec(server.args, model=server.global_model_set[0]), model_family=server.args.model_family,
        parameter_schema=server.initial_schema, initial_parameter_sha256=server.initial_hash,
        requested=server.args.multi_requested_config, effective=vars(server.args),
        grouping=groups, group_source_sha256=getattr(server, 'group_source_sha256', None),
        grouping_protocol=protocol,
        clustering_execution='source_file_reused' if server.args.multi_group_file else 'computed_once_at_formation',
        effective_clustering=groups.get('algorithm') if groups else None,
        group_reuse_verification=getattr(server,'group_reuse_receipt',None),
        data_manifest=server.data_manifest, environment=environment(), code=code_version(Path(__file__).resolve().parents[2]),
        command=sys.argv, primary_summary=summary, checkpoint_dir=server.save_folder_name, metrics_dir=server.report_dir(),
        seed_protocol='public seed-forked initialization; Python/NumPy/Torch streams reset after client construction; local independent clustering Generator',
        final_model_dir=server.final_model_dir(), planned_train_count=server.global_rounds+1,
        actual_train_count=server.loop_round+1, evaluation_count=len(server.primary_records),
        actual_warmup_train_count=min(server.loop_round+1, protocol['warmup_rounds']),
        actual_grouped_train_count=max(0,server.loop_round+1-protocol['warmup_rounds']),
        warmup_evaluation_point_count=len(getattr(server, 'warmup_records', []))//server.K,
        grouped_evaluation_point_count=len(server.primary_records),
        budget=dict(models_trained_per_client=server.K, epochs_per_model=server.local_epochs,
            data_epochs_per_client_per_round=server.K*server.local_epochs,
            actual_sample_visits=sum(r['processed_train_samples'] for r in server.training_records),
            actual_optimizer_steps=sum(r['train_batches'] for r in server.training_records),
            training_seconds=sum(r['train_seconds'] for r in server.training_records)),
        loader=dict(train_batch=server.batch_size, test_batch=server.args.test_batch_size,
                    train_shuffle=True, test_shuffle=False, drop_last=False, workers=0),
        optimizer=dict(name='SGD', lr=server.learning_rate, momentum=0., weight_decay=0.,
                       gradient_norm_cap=server.args.local_grad_clip if server.args.local_grad_clip else None),
        buffers='Not aggregated or downloaded after initialization; local buffers preserved. Current CNN-512 has no buffers.',
        deployment='Client_i_model_g(i).pt is the final ordinary post-local primary model; Server_model_k.pt is AFTER aggregation.',
        loading="m=common.models.create_full_model(args); m.load_state_dict(torch.load(file,map_location='cpu')['state_dict']); m.eval()",
        resume_supported=False, pre_observation_enabled=not server.args.multi_no_pre_eval)
    if avg_proto.enabled(server.args):
        values['loader']['train_shuffle_mode'] = avg_proto.train_shuffle_mode(server.args)
    if cnn_prefix.enabled(server.args):
        values['cnn_prefix_evaluation'] = cnn_prefix.protocol(server.args)
    if cnn_tail_protect.enabled(server.args):
        values['cnn_tail_protection'] = cnn_tail_protect.protocol(server.args)
    if cnn_local.mode(server.args) != 'none' or cnn_epoch.enabled(server.args):
        values['cnn_local_strategy'] = cnn_local.protocol(server.args)
    if cnn_epoch.enabled(server.args):
        values['cnn_epoch_diagnostics'] = cnn_epoch.protocol(server.args)
        values['cnn_epoch_diagnostics']['timing_device'] = (torch.cuda.get_device_name(server.device)
            if torch.device(server.device).type == 'cuda' else 'cpu')
    if svd.enabled(server.args):
        factorized_layers = list(svd.factorized_layers(server.args))
        local_mode = getattr(server.args, 'multi_fc1_local_mode', 'full')
        freeze_scheduled = local_mode.endswith('_frozen')
        freeze_observed = any(stage['frozen_prefix'] for row in server.training_records
                              for stage in row.get('fc1_stages', ()))
        if resnet.enabled(server.args):
            scheduled = list(resnet.scheduled_layers(server.args))
            scheduled_freeze = scheduled
        elif fc1_rank.uses_joint_schedule(server.args):
            scheduled = factorized_layers
            scheduled_freeze = scheduled if freeze_scheduled else []
        else:
            scheduled = ['fc1'] if local_mode != 'full' else []
            scheduled_freeze = scheduled if freeze_scheduled else []
        frozen = {layer for row in server.training_records
                  for key in ('resnet_rank_stages', 'cnn_rank_stages') for stage in row.get(key, ())
                  if stage['batch_count'] for layer, rank in stage['frozen_prefix_ranks'].items() if rank > 0}
        if freeze_observed:
            frozen.add('fc1')
        values.update(svd_capacity_protocol=_heads.capacity_metadata(server.args),
            svd_initialization=svd.initialization_protocol(server.args),
            svd_layer_roles=dict(factorized_layers=factorized_layers,
                scheduled_layers=scheduled, scheduled_freeze_layers=scheduled_freeze,
                frozen_layers=[layer for layer in factorized_layers if layer in frozen],
                frobenius_layers=factorized_layers if server.args.is_regular and server.args.regular_lamda > 0 else []),
            objective='CE_plus_original_Frobenius' if server.args.is_regular else 'CE_only',
            is_regular=server.args.is_regular, regular_lamda=server.args.regular_lamda,
            client_capacity_metadata={str(c.id): c.capacity_metadata for c in server.clients},
            upload_storage='recovered detached CPU named_parameter tensors; not prediction checkpoints',
            prediction_storage='Client_i_model_k.pt: ordinary post-local low-rank state_dict + actual rank metadata',
            loading="m,payload=utils.multi_group_svd.load_checkpoint(path,device); m.eval()",
            buffers='client-local, retained across SVD downloads; no buffers aggregated',
            svd_diagnostics_enabled=bool(server.args.multi_svd_diagnostics))
        if cnn_local.mode(server.args) in cnn_local.BAND_MODES:
            values['prediction_storage'] += '; apply independent private coefficients once through load_checkpoint'
        write_json(Path(server.report_dir())/'capacity_manifest.json', dict(protocol=_heads.capacity_metadata(server.args),
            initialization=svd.initialization_protocol(server.args),
            clients=values['client_capacity_metadata']))
    from utils.multi_group_kd_options import requested,protocol as kd_protocol
    if requested(server.args):
        rows=server.kd_training_records
        values['online_kd']=dict(protocol=kd_protocol(server.args),
            durable_diagnostics=str(Path(server.report_dir())/'online_kd.jsonl'),
            effective_kd_training_tasks=sum(r['kd_enabled'] for r in rows),
            cache_total_seconds=sum(r['kd_cache_seconds'] for r in rows),
            teacher_forward_seconds=sum(r['teacher_forward_seconds'] for r in rows),
            teacher_sample_forwards=sum(r['teacher_sample_forwards'] for r in rows),
            probe_total_seconds=sum(r['observation_seconds'] for r in server.kd_probe_records),
            probe_sample_forwards=sum(r['probe_sample_forwards'] for r in server.kd_probe_records),
            probe_records=len(server.kd_probe_records),cache_persistence='one_client_one_round_memory_only_no_history')
    from utils.multi_group_proto_options import requested as proto_requested
    from utils import multi_fc1_tail_scale as tail_scale
    if avg_proto.enabled(server.args) and svd.enabled(server.args):values['fc1_tail_scale']=tail_scale.manifest(server)
    from utils import multi_svd_spectral as spectral
    if avg_proto.enabled(server.args) and svd.enabled(server.args):values['svd_spectral']=spectral.manifest(server)
    from utils import multi_svd_five_round as five
    if five.enabled(server.args):values['five_round_diagnostics']=five.manifest(server)
    values.update(fc1_rank.schedule_metadata(server.args))
    values.update(fc1_rank.local_warmup_metadata(server.args))
    if hasattr(server, 'cnn_svd_drift'):
        values['cnn_svd_drift_diagnostics'] = server.cnn_svd_drift.manifest()
    if resnet.enabled(server.args):
        values['resnet_rank_experiment'] = dict(resnet.protocol(server.args),
            total_download_svd_calls=sum(row['svd_calls'] for row in server.resnet_download_records),
            total_download_seconds=sum(row['download_seconds'] for row in server.resnet_download_records))
    if avg_proto.enabled(server.args) and svd.enabled(server.args):
        from utils.multi_rank_partition import manifest as rank_manifest
        values['svd_aggregation']=rank_manifest(server)
    if post_proto.enabled(server.args):
        values['last_epoch_prototypes']=post_proto.manifest_value(server)
    elif avg_proto.enabled(server.args):
        from utils import multi_protected_tail as tail
        values['single_model_Avg_prototype_ablation']=avg_proto.manifest_value(server)
        values['single_model_Avg_prototype_ablation']['actual_client_models']=[dict(client_id=c.id,
            rank_rate=c.model_set[0].ratio_LR,trainable_parameter_count=sum(p.numel() for p in c.model_set[0].parameters() if p.requires_grad),
            model_class=svd.model_spec(server.args,model=c.model_set[0])['model_class']) for c in server.clients]
        values.update(svd_initialization=svd.initialization_protocol(server.args),
            is_regular=server.args.is_regular,regular_lamda=server.args.regular_lamda,
            objective='CE + configured original low-rank F + configured previous-round global raw prototype MSE',
            clustering_execution='none_all_clients_Avg',
            loading="m,payload=utils.multi_group_svd.load_checkpoint(path,device); m.eval()",
            deployment='Client_i_model_0.pt: ordinary post-local primary prediction; original classifier; Server_model_0.pt: post-Avg')
        if tail.enabled(server.args):
            values['deployment'] = ('Client_i_model_0.pt: ordinary post-local primary prediction; original classifier; '
                                    f'Server_model_0.pt: complete model after {server.args.multi_svd_aggregation}')
        if avg_proto.extended(server.args):
            values['objective']='CE + configured original low-rank F + configured class-sample raw prototype MSE; source/use phase explicit in protocol'
    elif proto_requested(server.args):
        from utils.multi_group_proto import manifest_value
        values['class_prototypes']=manifest_value(server)
    from utils import multi_group_head as multi_heads
    if multi_heads.enabled(server.args):
        values['multi_head_policy']=server.multi_head_policy
        values['multi_head_policy']['ordinary_prediction']='complete client checkpoint with actual group/shared/reset/private fc3; main metric uses assigned column only'
    if hasattr(server, 'clip_alignment'):
        values['clip_alignment'] = server.clip_alignment
        values['objective'] = 'CE + configured original low-rank F + CLIP text MSE * multi_clip_mse_lambda'
    if getattr(server, 'partial_join', False):
        values.update(participation=dict(participation.plan(server.args),
            evaluation_source=participation.METRIC, rounds=[
                {k:r[k] for k in ('completed_train_count', 'selected_ids', 'last_trained_rounds')}
                for r in server.round_records]),
            deployment='Latest local model at export, including S0 capacity prefixes for never-selected clients',
            prediction_storage='Client_i_model_0.pt with last_trained_round or null',
            clustering_execution='fixed registration, sampled Avg')
        values['budget']['scope'] = 'per selected client per global round'
        values['participation']['registered_layer_ranks'] = server.registered_layer_ranks
    if hasattr(server, 'aggregation_pair'):
        values['aggregation_pair'] = server.aggregation_pair.manifest()
    write_json(path or Path(server.report_dir())/'manifest.json', values)
    return values


def save_multi_reports(server):
    root = Path(server.report_dir())
    summary = primary_summary(server)
    tables = dict(primary_metrics=server.primary_records, client_metrics=server.endpoint_records,
        group_metrics=server.group_records, local_training=server.training_records, round_budget=server.round_records,
        aggregation_metrics=server.aggregation_records, aggregation_weights=server.weight_records,
        server_geometry=server.geometry_records, warmup_metrics=getattr(server,'warmup_records',[]))
    from utils import multi_rank_partition as rank_aggregation
    from utils import multi_protected_tail as tail
    from utils import multi_fc1_tail_scale as tail_scale
    if tail_scale.enabled(server.args):tables['fc1_tail_scale_downloads']=tail_scale.rows(server)
    from utils import multi_svd_spectral as spectral
    if spectral.enabled(server.args) and getattr(server.args, 'multi_svd_spectral_mode', 'none') != fc1_rank.REORDER:
        spectral_records=spectral.rows(server)
        if server.args.multi_svd_spectral_mode in ('all_tail','first_band'):
            # A 600-rank list exceeds common CSV per-field limits. Preserve
            # full nested receipts in JSONL/checkpoints, tabulate each rank here.
            tables['svd_spectral_downloads']=[{k:v for k,v in r.items() if k!='rank_corrections'} for r in spectral_records]
            keys=('loop_round','upcoming_completed_train_count','completed_aggregations_before_download','client_id',
                  'model_id','layer','actual_rank','capacity_level','rank_rate','source_full_spectrum_sha256','corrected_full_spectrum_sha256')
            table_name='svd_first_band_ranks' if server.args.multi_svd_spectral_mode=='first_band' else 'svd_all_tail_ranks'
            tables[table_name]=[dict({k:r[k] for k in keys},**rank,retained=rank['rank']<=r['actual_rank'],
                **(dict(boundary_k=r['k'],boundary_b=r['b']) if server.args.multi_svd_spectral_mode=='first_band' else {}))
                for r in spectral_records for rank in r.get('rank_corrections',[])]
        else:tables['svd_spectral_downloads']=spectral_records
    from utils import multi_svd_five_round as five
    if five.enabled(server.args):tables.update(five.tables(server))
    if avg_proto.enabled(server.args) and svd.enabled(server.args):
        tables['svd_aggregation_protocol']=[rank_aggregation.protocol(server.args)]
    if rank_aggregation.reporting(server.args):
        tables.update(rank_partitions=server.rank_partition_records,rank_spectrum=server.rank_spectrum_records,
                      rank_aggregation=server.rank_aggregation_records)
    if tail.enabled(server.args):
        tables.update(tail_downloads=server.tail_downloads, tail_aggregation=server.tail_layers,
                      tail_segments=server.tail_segments)
    elif fc1_rank.uses_shared_download(server.args):
        tables['fc1_download_spectrum'] = server.fc1_download_records
    if cnn_prefix.enabled(server.args):
        tables['cnn_prefix_evaluation'] = server.cnn_prefix_evaluations
    if hasattr(server, 'cnn_svd_drift'):
        tables.update(server.cnn_svd_drift.tables())
    if cnn_epoch.enabled(server.args):
        tables.update(cnn_epoch.tables(server))
    if cnn_local.mode(server.args) in cnn_local.BAND_MODES or cnn_local.tail_clip_active(server.args):
        tables['cnn_rank_band_coverage'] = server.cnn_band_coverage
    if cnn_local.mode(server.args) in cnn_local.BAND_MODES:
        tables['cnn_rank_band_coefficients'] = server.cnn_band_rows
    if cnn_local.tail_clip_active(server.args):
        tables['cnn_tail_clip_gradient_samples'] = server.cnn_clip_gradient_rows
    if resnet.enabled(server.args):
        tables['resnet_downloads'] = server.resnet_download_records
    from utils import multi_group_head as multi_heads
    if multi_heads.enabled(server.args):tables['head_aggregation']=server.multi_head_records
    if svd.enabled(server.args):
        tables['capacity_metrics'] = server.capacity_records
        tables['svd_diagnostics'] = [{k: v for k, v in row.items() if k in ('loop_round', 'completed_train_count',
            'client_id', 'model_id', 'capacity_level', 'rank_rate','diagnostic_parameter_scope','multi_head_mode','multi_projection_scope') or k.startswith(('svd_truncation_',
            'local_training_recovered_', 'global_delta_'))} for row in server.training_records]
    from utils.multi_group_kd_options import requested,protocol as kd_protocol
    if requested(server.args):
        tables['online_kd_training']=server.kd_training_records
        tables['online_kd_probes']=server.kd_probe_records
    from utils.multi_group_proto_options import requested as proto_requested,protocol as proto_protocol
    if post_proto.enabled(server.args):
        tables.update(last_epoch_training=server.training_records,last_epoch_classes=server.post_proto_classes,
                      last_epoch_rounds=server.post_proto_rounds)
    elif avg_proto.enabled(server.args):
        tables.update(avg_proto_training=server.training_records,avg_proto_classes=server.avg_proto_classes,
                      avg_proto_rounds=server.avg_proto_rounds)
    elif proto_requested(server.args):
        tables.update(prototype_training=server.proto_training_records,prototype_sources=server.proto_source_records,
            prototype_client_directions=server.proto_direction_records,prototype_capacity_directions=server.proto_capacity_records,
            prototype_collection=server.proto_collection_records,prototype_uploads=server.proto_upload_records,
            prototype_rounds=server.proto_round_records)
    if hasattr(server, 'aggregation_pair'):
        tables.update(server.aggregation_pair.tables)
    for name, rows in tables.items():
        _csv(root/f'{name}.csv', rows)
        write_json(root/f'{name}.json', rows)
    write_json(root/'primary_summary.json', summary)
    warmup_summary = dict(phase='warmup', primary_metric=False, deployment='undetermined', models={})
    for column in range(server.K):
        rows = [p for p in getattr(server,'warmup_records',[]) if p['model_id']==column]
        warmup_summary['models'][str(column)] = (summarize_evaluations(rows, value_key='post_local_accuracy', unit='fraction',
            evaluation_object=f'warmup_all_clients_model_{column}') if rows else None)
    write_json(root/'warmup_summary.json', warmup_summary)
    # Same summary logic for each fixed group and each client's assigned endpoint.
    extra = dict(groups={}, clients={})
    for column in range(server.K):
        rows = [p for p in server.group_records if p['model_id'] == column]
        extra['groups'][str(column)] = summarize_evaluations(rows, value_key='post_local_accuracy', unit='fraction', evaluation_object=f'group_{column}')
    for cid in range(server.num_clients):
        rows = [p for p in server.endpoint_records if p['client_id']==cid and p['stage']=='post' and p['selected_by_membership']]
        source = 'latest_local' if getattr(server, 'partial_join', False) else 'assigned_post_local'
        extra['clients'][str(cid)] = summarize_evaluations(rows, value_key='accuracy', unit='fraction',
            evaluation_object=f'client_{cid}_{source}')
    if svd.enabled(server.args):
        extra['capacities'] = {}
        for level in range(len(server.args.multi_svd_effective_ratios)):
            rows = [p for p in server.capacity_records if p['capacity_level'] == level]
            if rows:
                extra['capacities'][str(level)] = summarize_evaluations(rows, value_key='post_local_accuracy',
                    unit='fraction', evaluation_object=f'capacity_level_{level}_fixed_membership_post_local')
    write_json(root/'member_summaries.json', extra)
    directory = Path(server.h5_result_dir())
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/f'FedMultiGroupProj_{server.args.multi_group_mode}_{server.run_id}.h5'
    from utils.multi_group_protocol import grouping_protocol
    with h5py.File(path, 'w') as hf:
        hf.attrs.update(algorithm=server.algorithm, mode=server.args.multi_group_mode,
            model_class=svd.model_spec(server.args)['model_class'], primary_metric='all_clients_fixed_membership_ordinary_post_local',
            accuracy_unit='fraction', tail_unit='evaluation points', summary_json=json.dumps(summary),
            groups_json=json.dumps(server.groups), group_fingerprint=server.group_payload['group_fingerprint'],
            initial_parameter_sha256=server.initial_hash, data_fingerprint=server.context['data_fingerprint'],
            actual_train_count=server.loop_round+1, evaluation_count=len(server.primary_records),
            actual_warmup_train_count=summary['warmup_train_count'], actual_grouped_train_count=summary['grouped_train_count'],
            grouping_protocol_json=json.dumps(grouping_protocol(server.args)),
            source_evidence_sha256=server.group_payload.get('evidence',{}).get('evidence_sha256',''),
            group_reuse_verification_json=json.dumps(getattr(server,'group_reuse_receipt',None)),
            warmup_summary_json=json.dumps(warmup_summary),
            effective_json=json.dumps(jsonable(vars(server.args)), allow_nan=False))
        if svd.enabled(server.args):
            hf.attrs['svd_capacity_protocol_json'] = json.dumps(_heads.capacity_metadata(server.args))
            hf.attrs['svd_initialization_json'] = json.dumps(svd.initialization_protocol(server.args))
            if avg_proto.enabled(server.args):hf.attrs['svd_aggregation_json']=json.dumps(rank_aggregation.manifest(server))
            if avg_proto.enabled(server.args):hf.attrs['fc1_tail_scale_json']=json.dumps(tail_scale.manifest(server))
            if avg_proto.enabled(server.args):hf.attrs['svd_spectral_json']=json.dumps(spectral.manifest(server))
            if five.enabled(server.args):hf.attrs['five_round_diagnostics_json']=json.dumps(five.manifest(server))
            for key, value in fc1_rank.schedule_metadata(server.args).items():
                hf.attrs[key + '_json'] = json.dumps(value)
            warmup = fc1_rank.local_warmup_metadata(server.args)
            if warmup:
                hf.attrs['cnn_local_warmup_json'] = json.dumps(warmup)
            if resnet.enabled(server.args):hf.attrs['resnet_rank_experiment_json']=json.dumps(resnet.protocol(server.args))
        if multi_heads.enabled(server.args):hf.attrs['multi_head_policy_json']=json.dumps(server.multi_head_policy)
        if cnn_local.mode(server.args) != 'none' or cnn_epoch.enabled(server.args):
            hf.attrs['cnn_local_strategy_json'] = json.dumps(cnn_local.protocol(server.args))
        if cnn_epoch.enabled(server.args):
            hf.attrs['cnn_epoch_diagnostics_json'] = json.dumps(cnn_epoch.protocol(server.args))
        if hasattr(server, 'cnn_svd_drift'):
            hf.attrs['cnn_svd_drift_diagnostics_json'] = json.dumps(server.cnn_svd_drift.manifest())
        if requested(server.args):hf.attrs['online_kd_protocol_json']=json.dumps(kd_protocol(server.args))
        if post_proto.enabled(server.args):hf.attrs['last_epoch_prototype_protocol_json']=json.dumps(post_proto.protocol(server.args))
        elif avg_proto.enabled(server.args):
            hf.attrs['avg_proto_protocol_json']=json.dumps(avg_proto.protocol(server.args))
            hf.attrs['svd_initialization_json']=json.dumps(svd.initialization_protocol(server.args))
            hf.attrs['primary_metric']='all_clients_ordinary_post_local_Avg_proto_ablation'
        elif proto_requested(server.args):hf.attrs['class_prototype_protocol_json']=json.dumps(proto_protocol(server.args))
        if getattr(server, 'partial_join', False):
            hf.attrs['primary_metric'] = participation.METRIC
            hf.attrs['participation_rate'] = server.num_join_clients/server.num_clients
        hf.create_dataset('rs_test_acc', data=[r['post_local_accuracy'] for r in server.primary_records])
        for name in ('loop_round', 'completed_train_count', 'correct', 'test_samples', 'post_local_accuracy'):
            hf.create_dataset('primary/'+name, data=[p[name] for p in server.primary_records])
        hf.create_dataset('client_to_model', data=[int(server.group_payload['client_to_model'][str(cid)]) for cid in range(server.num_clients)])
        for name, rows in tables.items():
            hf.create_dataset(name+'_json', data=[json.dumps(jsonable(r), allow_nan=False) for r in rows], dtype=h5py.string_dtype('utf-8'))
    server.args.save_file_paths.append(str(path))
    mirror_result(str(path), server.report_dir())
    write_multi_manifest(server)
    print(f'Primary final={100*summary["final"]:.6f}%, best={100*summary["best"]:.6f}% '
          f'at completed={summary["best_completed_train_count"]}; last10={100*summary["last10"]:.6f}%, '
          f'last20={100*summary["last20"]:.6f}% over evaluation points; metrics={root}')
    print(f'Actual completed training: total={summary["actual_train_count"]}, warmup={summary["warmup_train_count"]}, '
          f'grouped={summary["grouped_train_count"]}; grouped evaluations={summary["evaluation_count"]}')
