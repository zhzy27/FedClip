"""Same-upload comparison of partition, previous-tail fill and norm-matched updates."""
import copy
from contextlib import nullcontext
from functools import partial
import json
import math
from pathlib import Path
import pickle
import time

import torch
from torch.nn import functional as F

from utils import multi_rank_partition as partition
from utils import multi_protected_tail as tail
from utils.group_projection import aggregate_group_updates
from utils.matrix_tail_compensation import matrix_weight, weight_matrix

MATCH = 'rank_partition_match_fill_norm'
PARTITION = 'rank_partition'
MODES = (PARTITION, tail.FILL, MATCH)
LAYERS = ('conv2', 'fc1', 'fc2')
DEFAULT_ROUNDS = (1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
FINE_LABEL_CACHE = 'Cifar100_FineLabels_ViT-B-32_a_photo_of_OBJ.pt'


def add_arguments(parser):
    parser.add_argument('--multi_agg_pair_diagnostics', type=int, choices=(0, 1), default=0)
    parser.add_argument('--multi_agg_pair_eval_rounds', default=None)


def matched(args):
    return getattr(args, 'multi_svd_aggregation', None) == MATCH


def enabled(args):
    return bool(getattr(args, 'multi_agg_pair_diagnostics', False))


def active(args):
    return enabled(args) or matched(args)


def validate(args):
    requested_rounds = getattr(args, 'multi_agg_pair_eval_rounds', None)
    if requested_rounds is not None and not enabled(args):
        raise ValueError('multi_agg_pair_eval_rounds requires multi_agg_pair_diagnostics=1')
    if not active(args):
        return
    required = dict(algorithm='FedMultiGroupProj', model_family='Decom_CNN-5-512', dataset='Cifar100',
                    num_classes=100, num_server_models=1, join_ratio=1., multi_svd=True,
                    multi_avg_proto_ablation=True, multi_group_mode='group_avg_only',
                    target_head_mode='shared', target_local_schedule='joint',
                    multi_proto_mode='none', eval_gap=1)
    for key, expected in required.items():
        if getattr(args, key, None) != expected:
            raise ValueError(f'Aggregation direction comparison requires {key}={expected}')
    for key, expected in dict(multi_fc1_local_mode='full', multi_svd_spectral_mode='none', multi_cnn_local_strategy='none',
                              multi_head_mode='shared').items():
        if getattr(args, key, expected) != expected:
            raise ValueError(f'Aggregation direction comparison requires {key}={expected}')
    for key in ('multi_warmup_rounds', 'multi_cnn_local_warmup_rounds', 'multi_no_pre_eval',
                'multi_svd_five_diagnostics', 'multi_cnn_svd_drift_diagnostics',
                'multi_fc1_tail_scale_strength', 'multi_cnn_tail_protect_lambda',
                'multi_last_epoch_protocol', 'use_asymmetric_lr', 'use_loss_specific_u_scaling'):
        if getattr(args, key, False):
            raise ValueError(f'Aggregation direction comparison does not support {key}')
    if partition.factorized_layers(args) != LAYERS or args.multi_svd_aggregation not in MODES:
        raise ValueError('Aggregation direction comparison requires all three factorized CNN layers and P/F/M aggregation')
    if enabled(args):
        last = args.global_rounds + 1
        rounds = [r for r in DEFAULT_ROUNDS if r <= last] if requested_rounds is None else [
            int(r.strip()) for r in requested_rounds.split(',')]
        if any(not 1 <= r <= last for r in rounds) or len(rounds) != len(set(rounds)):
            raise ValueError('Expected distinct candidate evaluation rounds within the training budget')
        args.multi_agg_pair_effective_rounds = sorted(set(rounds))


def evaluation_cache(args, data):
    from utils.multi_clip_alignment import CACHE_DIR, cache_for_dataset

    config = copy.copy(args)
    config.multi_clip_text_cache = getattr(args, 'multi_clip_text_cache', None) or CACHE_DIR / FINE_LABEL_CACHE
    try:
        table, receipt = cache_for_dataset(config, data)
        if not receipt['label_mapping_verified']:
            raise ValueError('Candidate evaluation requires the verified fine-label order')
        return table, dict(receipt, status='available')
    except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
        return None, dict(status='unavailable', reason=str(error), cache_path=str(config.multi_clip_text_cache))


def preview(args, data):
    _, receipt = evaluation_cache(args, data)
    if args.multi_clip_mse_lambda and receipt['status'] != 'available':
        raise ValueError(f'Paired CLIP training requires a verified cache: {receipt}')
    return dict(candidate_eval_rounds=args.multi_agg_pair_effective_rounds, evaluation_clip_cache=receipt)


def as_double(x):
    return x.detach().to(device='cpu', dtype=torch.float64)


def take_triplet(rank, u, s, vh):
    return tuple(t.detach().to(device='cpu', copy=True) for t in (u[:, :rank], s[:rank], vh[:rank]))


class Download:
    """Copy what actually left the server, without changing either download path."""

    def __init__(self, server):
        self.loop = server.loop_round
        self.factors = {layer: {} for layer in LAYERS}
        self.triplets = {}
        self.download_svd_calls = 0
        self.seconds = 0.

    def capture(self, name, layer, u, s, vh):
        tick = time.perf_counter()
        rank = layer.rank
        if name not in self.triplets or rank > len(self.triplets[name][1]):
            self.triplets[name] = take_triplet(rank, u, s, vh)
        self.download_svd_calls += 1
        self.seconds += time.perf_counter() - tick

    def observers(self):
        return {name: partial(self.capture, name) for name in LAYERS}

    def finish(self, server, shared):
        tick = time.perf_counter()
        for name in LAYERS:
            for client in server.clients:
                entry = partition.factors(client.model_set[0].get_submodule(name))
                self.factors[name][client.id] = (entry['U'].to('cpu', copy=True), entry['V'].to('cpu', copy=True))
            if shared is not None:
                rank = max(u.shape[1] for u, _ in self.factors[name].values())
                self.triplets[name] = take_triplet(rank, *shared.slots[name])
                self.download_svd_calls += shared.records[name]['svd_calls']
        self.seconds += time.perf_counter() - tick


def ratio(numerator, denominator, floor=0.):
    if denominator <= floor:
        return None
    result = numerator / denominator
    return result if math.isfinite(result) else None


def norm_match(norm_p, norm_f, floor):
    if not math.isfinite(norm_p) or not math.isfinite(norm_f):
        return None, 'nonfinite'
    if norm_p == norm_f == 0.:
        return 0., 'both_zero'
    if norm_p == 0.:
        return None, 'zero_partition_nonzero_fill'
    if norm_f == 0.:
        return 0., 'zero_fill'
    if norm_p <= floor:
        return None, 'partition_below_numerical_floor'
    alpha = norm_f / norm_p
    return (alpha, 'matched') if math.isfinite(alpha) else (None, 'nonfinite_alpha')


def compare_vectors(sq_p, sq_f, dot, sq_diff, scaled_diff=None):
    p, f, diff = math.sqrt(sq_p), math.sqrt(sq_f), math.sqrt(sq_diff)
    return dict(normP=p, normF=f, dot=dot, cosine=ratio(dot, p*f),
                direction_difference_norm=diff, direction_difference_relative=ratio(diff, f),
                local_norm_ratio=ratio(f, p),
                matched_difference_relative=None if scaled_diff is None else ratio(math.sqrt(scaled_diff), f))


def vector_terms(p, f):
    return float(p.square().sum()), float(f.square().sum()), float((p*f).sum()), float((p-f).square().sum())


def error_fields(prefix, value, reference):
    absolute = float((value-reference).norm())
    return {prefix+'_abs': absolute, prefix+'_rel': ratio(absolute, float(reference.norm()))}


def add_layer(server, snapshot, average, params, order, samples, name, observer, context):
    """Return candidate matrices and current download baseline for a single layer."""
    mother = server.global_model_set[0].get_submodule(name)
    key = params[id(mother.weight)]
    target = weight_matrix(mother.weight.detach(), mother)
    avg = weight_matrix(average[key], mother)
    entries = [dict(client_id=i, **partition.factors(server.clients[i].model_set[0].get_submodule(name)))
               for i in order]
    ranks = {item['client_id']: item['rank'] for item in entries}
    uniform = len(set(ranks.values())) == 1
    saved = snapshot.factors[name]
    u, s, vh = snapshot.triplets[name]
    # Compare the balanced factors actually sent against the largest actual download.
    biggest = next(i for i in order if ranks[i] == len(s))
    a, b = map(as_double, saved[biggest])
    baseline = a @ b
    p_blocks, weighted_blocks = [], []
    if uniform:
        p, p_rows = avg, []
        f, f_rows = avg, []
    else:
        p, p_rows = partition.partition_product(entries, samples,
            blocks=p_blocks if observer else None, weighted_blocks=weighted_blocks if observer else None)
        triplet = (server.tail_download.slots[name] if getattr(server, 'tail_download', None) is not None
                   else tuple(t.to(target.device) for t in (u, s, vh)))
        f, f_rows = tail.previous_fill(avg, triplet, ranks, samples, registered=ranks)
    gp, gf = as_double(p) - baseline, as_double(f) - baseline
    prefix_rel = 0.
    direct = torch.zeros_like(baseline) if observer else None
    total = sum(samples.values())
    check_clients = observer is not None and observer.sampled(context['source_completed_train_count'])
    if check_clients:
        client_p_sum, client_f_sum = torch.zeros_like(baseline), torch.zeros_like(baseline)
    segment_bounds = sorted(set(ranks.values()))
    masses = {right: sum(samples[i] for i in order if ranks[i] >= right) for right in segment_bounds}
    if set(saved) != set(ranks):
        raise RuntimeError(f'Incomplete layer download snapshots for {name}')
    expected_by_rank = {}
    for entry in entries:
        i, rank = entry['client_id'], entry['rank']
        cu, cv = map(as_double, saved[i])
        if (cu.shape[1], cv.shape[0]) != (rank, rank):
            raise RuntimeError(f'Uploaded {name} rank for C{i} differs from download')
        if rank not in expected_by_rank:
            expected_by_rank[rank] = a[:, :rank] @ b[:rank]
        expected = expected_by_rank[rank]
        equal_factors = torch.equal(cu, a[:, :rank]) and torch.equal(cv, b[:rank])
        actual = expected if equal_factors else cu @ cv
        relative = 0. if equal_factors else ratio(float((actual-expected).norm()), float(expected.norm()))
        prefix_rel = max(prefix_rel, relative if relative is not None else float(actual.norm()))
        if observer:
            x = weight_matrix(server.clients[i].full_uploads[0][key], mother)
            direct.add_((as_double(x)-actual) * (samples[i]/total))
        if check_clients:
            x_u, x_v = as_double(entry['U']), as_double(entry['V'])
            client_p, client_f = torch.zeros_like(baseline), torch.zeros_like(baseline)
            for left, right in zip([0]+segment_bounds[:-1], segment_bounds):
                if right > rank:
                    break
                update = x_u[:, left:right] @ x_v[left:right] - a[:, left:right] @ b[left:right]
                client_f.add_(update * (samples[i]/total))
                client_p.add_(update * (samples[i]/masses[right]))
            client_p_sum.add_(client_p)
            client_f_sum.add_(client_f)
            observer.add('agg_client_updates', context, layer=name, client_id=i, rank=rank,
                capacity_level=server.clients[i].capacity_level, **compare_vectors(*vector_terms(client_p, client_f)))
    info = dict(max_download_prefix_relative_error=prefix_rel,
                prefix_compatible=prefix_rel <= 1e-4,
                outside_download_norm=float((as_double(target)-baseline).norm()),
                partition_minus_server_norm=float((as_double(p)-as_double(target)).norm()),
                fill_minus_server_norm=float((as_double(f)-as_double(target)).norm()))
    if observer:
        info.update(error_fields('fill_update_recheck', gf, direct))
        if check_clients:
            info.update(error_fields('client_partition_sum_recheck', gp, client_p_sum),
                        **error_fields('client_fill_sum_recheck', gf, client_f_sum))
        if uniform:
            p_blocks, weighted_blocks = [avg], [avg]
        for l, h, pk, upload_block in zip([0]+segment_bounds[:-1], segment_bounds, p_blocks, weighted_blocks):
            old = a[:, l:h] @ b[l:h]
            q = masses[h] / total
            p_update = as_double(pk) - old
            f_update = as_double(upload_block) - q*old
            observer.add('agg_segment_updates', context, layer=name, segment_start=l, segment_end=h,
                contributor_ids=[i for i in order if ranks[i] >= h], contributors=sum(r >= h for r in ranks.values()),
                contributor_train_samples=masses[h], q=q, old_segment_norm=float(old.norm()),
                **compare_vectors(*vector_terms(p_update, f_update)),
                **error_fields('segment_identity', f_update, q*p_update))
    return dict(key=key, module=mother, avg=avg, p=p, f=f, gp=gp, gf=gf, baseline=baseline,
                p_rows=p_rows, f_rows=f_rows, uniform=uniform, info=info)


@torch.no_grad()
def aggregate(server):
    snapshot = server.pair_download
    try:
        return aggregate_round(server, snapshot)
    finally:
        snapshot.factors.clear()
        snapshot.triplets.clear()
        server.pair_download = None


def aggregate_round(server, snapshot):
    tick = time.perf_counter()
    args, loop = server.args, server.loop_round
    mother = server.global_model_set[0]
    order = [c.id for c in server.selected_clients]
    ids = list(range(server.num_clients))
    samples = {r['client_id']: r['count'] for r in server.data_manifest['files'] if r['split'] == 'train'}
    if (loop != snapshot.loop or sorted(order) != ids or server.groups != [ids] or set(samples) != set(ids)
            or any(c.download_round != loop or c.upload_round != loop or samples[c.id] <= 0
                   or c.train_samples != samples[c.id] or len(c.full_uploads) != 1 or c.full_uploads[0] is None
                   for c in server.clients)):
        raise RuntimeError('Paired aggregation requires one fresh upload, actual download and audited sample count per registered client')
    total = sum(samples.values())
    fractions = {i: samples[i]/total for i in order}

    def uploads():
        for i in order:
            yield i, fractions[i], server.clients[i].full_upload_parameters(0, server.device)

    params = dict(mother.named_parameters())
    average = aggregate_group_updates(params, uploads, fractions, ids, 'group_avg_only')
    avg = average[0]
    observer = getattr(server, 'aggregation_pair', None)
    context = dict(trajectory=args.multi_svd_aggregation, clip_lambda=args.multi_clip_mse_lambda,
                   source_completed_train_count=loop+1)
    names = {id(param): name for name, param in params.items()}
    layers = {name: add_layer(server, snapshot, avg, names, order, samples, name, observer, context)
              for name in LAYERS}
    terms = {name: vector_terms(row['gp'], row['gf']) for name, row in layers.items()}
    all_terms = [math.fsum(values) for values in zip(*terms.values())]
    norm_p, norm_f = (math.sqrt(x) for x in all_terms[:2])
    floor = math.ulp(1.) * 64 * max(1., *(float(row['baseline'].norm()) for row in layers.values()))
    all_uniform = all(row['uniform'] for row in layers.values())
    alpha, status = norm_match(norm_p, norm_f, floor)
    if all_uniform:
        alpha, status = 1., 'all_ranks_uniform'
    elif not all(row['info']['prefix_compatible'] for row in layers.values()):
        alpha, status = None, 'download_prefix_mismatch'
    squared_write, squared_scaled_diff = [], []
    for name, row in layers.items():
        if alpha is not None:
            target = row['baseline'] + alpha*row['gp']
            row['m'] = row['avg'] if all_uniform else target.to(row['avg'])
            actual_update = as_double(row['m']) - row['baseline']
            squared_write.append(float(actual_update.square().sum()))
            scaled_diff = float((alpha*row['gp']-row['gf']).square().sum())
            squared_scaled_diff.append(scaled_diff)
        else:
            scaled_diff = None
        if observer:
            observer.add('agg_direction', context, layer=name, alpha=alpha, status=status, numerical_floor=floor,
                **compare_vectors(*terms[name], scaled_diff), **row['info'],
                matched_written_norm_error=(None if scaled_diff is None else
                    abs(math.sqrt(squared_write[-1])-abs(alpha)*math.sqrt(terms[name][0]))))
    if observer:
        relative = compare_vectors(*all_terms, math.fsum(squared_scaled_diff) if alpha is not None else None)
        observer.add('agg_direction', context, layer='all_factorized', alpha=alpha, status=status,
            numerical_floor=floor, **relative, matched_written_norm_error=(None if alpha is None else
                abs(math.sqrt(math.fsum(squared_write))-norm_f)),
            matched_cosine_identity_error=(None if relative['cosine'] is None or alpha is None else
                abs(relative['matched_difference_relative']**2 - (2-2*relative['cosine']))),
            train_download_svd_calls=snapshot.download_svd_calls, capture_seconds=snapshot.seconds,
            paired_computation_seconds=time.perf_counter()-tick)
    if matched(args) and alpha is None:
        if observer:
            observer.persist(server, loop+1)
        else:
            Path(server.report_dir(), 'aggregation_match_error.json').write_text(json.dumps(
                dict(context, status=status, normP=norm_p, normF=norm_f, numerical_floor=floor)), encoding='utf-8')
        raise FloatingPointError(f'Cannot match aggregation norm at R{loop+1}: {status}')
    if observer and observer.sampled(loop+1):
        observer.evaluate(server, context, avg, layers)
    if observer:
        observer.persist(server, loop+1)
    if args.multi_svd_aggregation == tail.FILL:
        return tail.aggregate(server, average_result=average, prepared={
            name: (row['f'], row['f_rows']) for name, row in layers.items()})
    branch = 'm' if matched(args) else 'p'
    result = partition.aggregate(server, average=average, prepared={
        name: (row[branch], row['p_rows']) for name, row in layers.items()})
    if matched(args):
        server.aggregation_records[-1].update(norm_match_alpha=alpha, norm_match_status=status,
            norm_partition_update=norm_p, norm_fill_update=norm_f,
            norm_match_written_error=abs(math.sqrt(math.fsum(squared_write))-norm_f))
    return result


def evaluate_client(client, model, anchors):
    from utils.multi_group_proto import Features

    model.eval()
    ce, clip, count = 0., 0., 0
    logits_parts, labels_parts = [], []
    for x, y in client.load_test_data():
        x, y = x.to(client.device), y.to(client.device)
        with Features(model, 'base_output') if anchors is not None else nullcontext() as capture:
            logits = model(x)
            if capture is not None:
                clip += float(F.mse_loss(capture.get(), anchors[y])) * len(y)
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Candidate has nonfinite logits')
        ce += float(F.cross_entropy(logits, y, reduction='sum'))
        count += len(y)
        logits_parts.append(logits.detach().cpu())
        labels_parts.append(y.detach().cpu())
    if not count or count != client.test_samples:
        raise RuntimeError('Candidate evaluation differs from audited test sample count')
    logits, labels = torch.cat(logits_parts), torch.cat(labels_parts)
    ok = logits.argmax(1) == labels
    return dict(correct=int(ok.sum()), test_samples=count, accuracy=float(ok.sum())/count,
                ce=ce/count, clip_mse=None if anchors is None else clip/count), logits, labels


def summarize_candidates(rows):
    count = sum(r['test_samples'] for r in rows)
    correct = sum(r['correct'] for r in rows)
    ce = math.fsum(r['ce']*r['test_samples'] for r in rows)/count
    clip = None if rows[0]['clip_mse'] is None else math.fsum(
        r['clip_mse']*r['test_samples'] for r in rows)/count
    return dict(test_samples=count, correct=correct, accuracy=correct/count, ce=ce, clip_mse=clip)


class Observer:
    def __init__(self, server):
        self.rounds = server.args.multi_agg_pair_effective_rounds
        self.anchors, self.cache_receipt = evaluation_cache(server.args, server.data_manifest)
        if server.args.multi_clip_mse_lambda and self.anchors is None:
            raise ValueError(f'Paired CLIP training requires a verified cache: {self.cache_receipt}')
        self.tables = {key: [] for key in (
            'agg_direction', 'agg_segment_updates', 'agg_client_updates', 'agg_candidate_metrics',
            'agg_candidate_comparisons', 'agg_candidate_cost', 'agg_candidate_real_pre')}
        self.written = dict.fromkeys(self.tables, 0)
        self.pending = None

    def add(self, table, context, **record):
        self.tables[table].append(dict(context, **record))

    def sampled(self, completed):
        return completed in self.rounds

    def manifest(self):
        return dict(evaluation_rounds=self.rounds, evaluation_clip_cache=self.cache_receipt,
                    update_baseline='largest actual download (B), excludes W-B',
                    candidate_formula='M = B + ||F-B|| / ||P-B|| * (P-B), global over conv2/fc1/fc2',
                    candidate_is_virtual=True, prefix_compatibility_rtol=1e-4,
                    trajectory_rows={name: len(rows) for name, rows in self.tables.items()})

    def persist(self, server, completed):
        record = {}
        for table, rows in self.tables.items():
            record[table] = rows[self.written[table]:]
            self.written[table] = len(rows)
        with Path(server.report_dir(), 'aggregation_pair.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(completed_train_count=completed, **record), allow_nan=False) + '\n')

    @torch.no_grad()
    def evaluate(self, server, context, avg, layers):
        from flcore.clients.clientMultiGroupSVD import copy_local_buffers

        mother = server.global_model_set[0]
        cuda = torch.device(server.device).type == 'cuda'
        completed = context['source_completed_train_count']
        context = dict(context, candidate_download_round=completed+1,
                       cache_status=self.cache_receipt['status'], clip_mse_null_reason=self.cache_receipt.get('reason'))
        rows, outputs = {}, {}
        for branch, mode in zip(('p', 'f', 'm'), MODES):
            if not all(branch in r for r in layers.values()):
                continue
            started = time.perf_counter()
            if cuda:
                torch.cuda.synchronize(server.device)
                start_gpu = torch.cuda.memory_allocated(server.device)
                start_peak = torch.cuda.max_memory_allocated(server.device)
            else:
                start_gpu = start_peak = 0
            sampled_gpu = start_gpu
            with partition.protected_rng([mother]):
                candidate = copy.deepcopy(mother)
                tensor_set = dict(avg)
                tensor_set.update({r['key']: matrix_weight(r[branch], r['module']) for r in layers.values()})
                for name, param in candidate.named_parameters():
                    param.copy_(tensor_set[name])
                factors = {name: torch.linalg.svd(weight_matrix(layer.weight, layer), full_matrices=False)
                           for name in LAYERS for layer in (candidate.get_submodule(name),)}
                providers = {name: (lambda _, name=name: factors[name]) for name in LAYERS}
                anchors = self.anchors.to(server.device) if self.anchors is not None else None
                rows[mode], outputs[mode] = {}, {}
                for client in server.clients:
                    model = copy.deepcopy(candidate)
                    model.decom_larger_model(client.rank_rate, svd_providers=providers)
                    model.ratio_LR = client.rank_rate
                    model.to(server.device)
                    copy_local_buffers(client.model_set[0], model)
                    metrics, logits, labels = evaluate_client(client, model, anchors)
                    record = dict(metrics, client_id=client.id, capacity_level=client.capacity_level,
                                  rank_rate=client.rank_rate, scope='client', candidate=mode,
                                  layer_ranks={n: model.get_submodule(n).rank for n in LAYERS})
                    rows[mode][client.id] = record
                    outputs[mode][client.id] = (logits, labels)
                    self.add('agg_candidate_metrics', context, **record)
                    if cuda:
                        sampled_gpu = max(sampled_gpu, torch.cuda.memory_allocated(server.device))
                    del model
                del candidate, anchors, factors, providers, tensor_set
            if cuda:
                torch.cuda.synchronize(server.device)
            self.add('agg_candidate_cost', context, candidate=mode, extra_svd_calls=len(LAYERS),
                     elapsed_seconds=time.perf_counter()-started, sampled_cuda_allocated_increase_bytes=sampled_gpu-start_gpu,
                     run_peak_cuda_allocated_increase_bytes=(
                         torch.cuda.max_memory_allocated(server.device)-start_peak if cuda else 0))
        groups = {f'capacity_{level}': [c.id for c in server.clients if c.capacity_level == level]
                  for level in sorted({c.capacity_level for c in server.clients})}
        scopes = dict(all_clients=list(range(server.num_clients)), **groups)
        by_rate = sorted(server.clients, key=lambda c: c.rank_rate)
        scopes['smallest'] = scopes[f'capacity_{by_rate[0].capacity_level}']
        scopes['largest'] = scopes[f'capacity_{by_rate[-1].capacity_level}']
        for mode, clients in rows.items():
            for scope, ids in scopes.items():
                self.add('agg_candidate_metrics', context, candidate=mode, scope=scope,
                         **summarize_candidates([clients[i] for i in ids]))
        for a, b in ((PARTITION, tail.FILL), (PARTITION, MATCH), (MATCH, tail.FILL)):
            if a not in rows or b not in rows:
                continue
            flips = {}
            for i, (la, ya) in outputs[a].items():
                lb, yb = outputs[b][i]
                if not torch.equal(ya, yb):
                    raise RuntimeError('Candidate test labels/order differ')
                a_ok, b_ok = la.argmax(1) == ya, lb.argmax(1) == ya
                flips[i] = (int((a_ok & ~b_ok).sum()), int((b_ok & ~a_ok).sum()))
            client_scopes = [(dict(scope='client', client_id=i), [i]) for i in rows[a]]
            population_scopes = [(dict(scope=scope), ids) for scope, ids in scopes.items()]
            for record, ids in client_scopes + population_scopes:
                am, bm = (summarize_candidates([rows[mode][i] for i in ids]) for mode in (a, b))
                a_only, b_only = (sum(flips[i][j] for i in ids) for j in (0, 1))
                if a_only-b_only != am['correct']-bm['correct']:
                    raise RuntimeError('Paired candidate flips do not match accuracy difference')
                self.add('agg_candidate_comparisons', context, candidate_a=a, candidate_b=b,
                         **record, a_only_correct=a_only, b_only_correct=b_only,
                         accuracy_a_minus_b_pp=100*(am['correct']-bm['correct'])/am['test_samples'],
                         ce_a_minus_b=am['ce']-bm['ce'],
                         clip_mse_a_minus_b=None if am['clip_mse'] is None else am['clip_mse']-bm['clip_mse'])
        trajectory = context['trajectory']
        if completed <= server.global_rounds and trajectory in outputs:
            self.pending = context, rows[trajectory], outputs[trajectory]

    @torch.no_grad()
    def check_real_pre(self, server, before):
        if self.pending is None:
            return
        tick = time.perf_counter()
        context, metrics, outputs = self.pending
        self.pending = None
        if context['candidate_download_round'] != server.loop_round+1:
            raise RuntimeError('Stale paired prediction')
        observed = {row['client_id']: row['correct'] for row in before}
        with partition.protected_rng([server.global_model_set[0]]):
            for client in server.clients:
                i = client.id
                result, logits, labels = evaluate_client(client, copy.deepcopy(client.model_set[0]), None)
                expected_logits, expected_labels = outputs[i]
                if not torch.equal(labels, expected_labels):
                    raise RuntimeError('Real PRE and candidate test samples differ')
                self.add('agg_candidate_real_pre', context, candidate=context['trajectory'], client_id=i,
                         actual_correct=observed[i], repeated_pre_correct=result['correct'],
                         virtual_correct=metrics[i]['correct'], test_samples=result['test_samples'],
                         ce_real_minus_virtual=result['ce']-metrics[i]['ce'],
                         max_logit_abs_error=float((logits-expected_logits).abs().max()),
                         prediction_changes=int((logits.argmax(1)!=expected_logits.argmax(1)).sum()))
        self.add('agg_candidate_cost', context, candidate='real_pre_recheck', extra_svd_calls=0,
                 elapsed_seconds=time.perf_counter()-tick)
