"""K1 aggregation with protected download positions or previous-tail fill."""
from functools import partial
import json
from pathlib import Path
import time

import torch

from utils.group_projection import aggregate_group_updates
from utils.matrix_tail_compensation import matrix_weight, weight_matrix
from utils import multi_resnet_svd as resnet
from utils.multi_group_svd import factorized_layers
from utils.multi_rank_partition import factors, partition_product


SHARED = 'protected_shared_tail'
SEQUENTIAL = 'protected_sequential_tail'
FILL = 'previous_tail_fill'
MODES = (SHARED, SEQUENTIAL, FILL)
PROTECTED = (SHARED, SEQUENTIAL)
ARTIFACT = 'Ordered_download_factors.pt'


def enabled(args):
    return getattr(args, 'multi_svd_aggregation', 'full_avg') in MODES


def validate(args):
    if not enabled(args):
        return
    if args.model_family != 'Decom_CNN-5-512' and not (
            args.multi_svd_aggregation == FILL and resnet.enabled(args)):
        raise ValueError('Protected tails require the K1 low-rank CNN; previous-tail fill also supports K1 ResNet')
    if (getattr(args, 'multi_svd_spectral_mode', 'none') != 'none'
            or getattr(args, 'multi_fc1_tail_scale_strength', 0.)):
        raise ValueError('Tail aggregation cannot be combined with spectral amplification or fc1 tail scaling')


def protocol(args):
    mode = args.multi_svd_aggregation
    value = dict(method=mode, factorized_layers=list(factorized_layers(args)),
        bounds='distinct actual client layer ranks; independent per layer',
        other_parameters='original all-client train-sample-weighted Avg',
        uniform_rank_fallback='original Avg and ordinary SVD',
        first_download='ordinary mother SVD shared across clients',
        next_download='direct ordered slot prefixes' if mode in PROTECTED else 'ordinary mother SVD shared across clients',
        tail_rule={
            SHARED: 'sample-normalized rank-position product B; project out both ordinary Avg common subspaces',
            SEQUENTIAL: 'full-upload subgroup Avg per segment; project out both earlier selected subspaces',
            FILL: 'add each actually downloaded SVD slot weighted by the sample mass of clients missing that slot',
        }[mode])
    if mode in PROTECTED:
        value['tail_rank_threshold'] = ('unprojected source Frobenius norm * '
                                        'max(upload epsilon, Avg prefix epsilon, max(matrix shape) * FP64 epsilon)')
    return value


def initialize(server):
    server.tail_download = None
    server.tail_ordered = None
    server.tail_layers, server.tail_segments, server.tail_downloads = [], [], []


def _sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


class Download:
    """One shared triplet per layer, bound to the mother used by the current clients."""

    def __init__(self, server):
        self.loop = server.loop_round
        self.mode = server.args.multi_svd_aggregation
        self.mother = server.global_model_set[0]
        self.layers = factorized_layers(server.args)
        self.providers = {name: partial(self.triplet, name) for name in self.layers}
        self.slots = {}
        self.records = {}
        self.ranks = {}
        self.ordered = {}
        if self.loop and self.mode in PROTECTED:
            latest = server.tail_ordered
            if latest is None or latest['source_completed_train_count'] != self.loop or latest['method'] != self.mode:
                raise RuntimeError('Missing ordered download factors from the immediately preceding aggregation')
            self.ordered = latest['layers']

    def triplet(self, name, matrix):
        if name not in self.slots:
            layer = self.mother.get_submodule(name)
            if not torch.equal(matrix, weight_matrix(layer.weight.detach(), layer)):
                raise ValueError(f'Shared tail download must use the current server weight of {name}')
            tick = time.perf_counter()
            cached = self.ordered.get(name)
            result = cached if cached is not None else torch.linalg.svd(matrix, full_matrices=False)
            _sync(matrix.device)
            self.slots[name] = result
            self.records[name] = dict(layer=name, loop_round=self.loop, completed_train_count=self.loop+1,
                source_completed_train_count=self.loop, method=self.mode,
                matrix_shape=list(matrix.shape),
                source='ordered_tail_slots' if cached is not None else 'ordinary_svd',
                svd_calls=int(cached is None), shared_factor_seconds=time.perf_counter()-tick)
        return self.slots[name]

    def finish(self, server, elapsed):
        for name in self.layers:
            ranks = {c.id: c.model_set[0].get_submodule(name).rank for c in server.clients}
            if max(ranks.values()) > self.slots[name][1].numel():
                raise RuntimeError(f'Download for {name} does not cover the largest actual client rank')
            if self.loop and self.mode in PROTECTED and ((len(set(ranks.values())) > 1) != (name in self.ordered)):
                raise RuntimeError(f'Ordered factor availability does not match the actual rank tiers of {name}')
            self.ranks[name] = ranks
            server.tail_downloads.append(dict(self.records[name], actual_client_ranks=ranks, round_download_seconds=elapsed))

    def release(self):
        self.providers.clear()
        self.slots.clear()
        self.ordered = {}


def _owners(ranks, samples, end):
    ids = [cid for cid, rank in ranks.items() if rank >= end]
    return dict(contributor_ids=ids, contributor_count=len(ids), contributor_train_samples=sum(samples[cid] for cid in ids))


def subgroup_means(ranks, samples, read_matrix):
    """Return each high-to-low subgroup mean and its coarsest upload epsilon."""
    buckets, masses, epsilons = {}, {}, {}
    for cid, rank in ranks.items():
        matrix = read_matrix(cid)
        if rank not in buckets:
            buckets[rank] = torch.zeros_like(matrix, dtype=torch.float64)
            masses[rank] = 0
            epsilons[rank] = 0.
        buckets[rank].add_(matrix, alpha=samples[cid])
        masses[rank] += samples[cid]
        epsilons[rank] = max(epsilons[rank], torch.finfo(matrix.dtype).eps)
    running = torch.zeros_like(next(iter(buckets.values())))
    mass, epsilon = 0, 0.
    means = {}
    for rank in sorted(buckets, reverse=True):
        running.add_(buckets.pop(rank))
        mass += masses[rank]
        epsilon = max(epsilon, epsilons[rank])
        means[rank] = (running / mass, epsilon)
    return means


def _projection_basis(left, right):
    return torch.linalg.qr(left, mode='reduced').Q, torch.linalg.qr(right, mode='reduced').Q


def _residual_slots(matrix, left, right, width, *, upload_epsilon, prefix_epsilon):
    source = matrix.to(torch.float64)
    residual = source - left @ (left.T @ source)
    residual = residual - (residual @ right) @ right.T
    u, s, vh = torch.linalg.svd(residual, full_matrices=False)
    # Use separate floors for upstream representation and FP64 projection/SVD.
    # Applying the shape multiplier to upstream epsilon erases genuine weak large-layer tails.
    compute_epsilon = torch.finfo(source.dtype).eps
    source_norm = float(source.norm())
    input_floor = max(upload_epsilon, prefix_epsilon)*source_norm
    compute_floor = max(source.shape)*compute_epsilon*source_norm
    tol = max(input_floor, compute_floor)
    rank = int((s > tol).sum())
    used = min(width, rank)
    return (u[:, :used], s[:used], vh[:used]), dict(effective_rank=used, numerical_rank=rank,
        missing_slots=width-used, rank_threshold=tol, rank_upload_epsilon=upload_epsilon,
        rank_prefix_epsilon=prefix_epsilon, rank_compute_epsilon=compute_epsilon,
        rank_input_precision_floor=input_floor, rank_computation_floor=compute_floor,
        rank_reference_frobenius_norm=source_norm, projected_frobenius_norm=float(residual.norm()))


@torch.no_grad()
def protected_slots(average, entries, samples, mode, read_matrix=None):
    """Return ordered U, S, Vh without reordering or re-SVD'ing the concatenation."""
    ranks = {e['client_id']: e['rank'] for e in entries}
    tiers = sorted(set(ranks.values()))
    if len(tiers) == 1:
        return None, []
    if mode not in PROTECTED:
        raise ValueError(f'Unknown protected slot method {mode}')
    low, high = tiers[0], tiers[-1]
    u, s, vh = torch.linalg.svd(average, full_matrices=False)
    prefix_epsilon = torch.finfo(average.dtype).eps
    # Keep the exact native-precision ordinary Avg prefix. QR is only for projectors.
    slots = (u.new_zeros((u.shape[0], high)), s.new_zeros(high), vh.new_zeros((high, vh.shape[1])))
    slots[0][:, :low], slots[1][:low], slots[2][:low] = u[:, :low], s[:low], vh[:low]
    basis_u, basis_v = u[:, :low].double(), vh[:low].T.double()
    projector = _projection_basis(basis_u, basis_v)
    rows = [dict(segment_start=0, segment_end=low, effective_rank=int((s[:low] > 0).sum()),
                 missing_slots=0, svd_calls=1, **_owners(ranks, samples, low))]
    if mode == SHARED:
        product, blocks = partition_product(entries, samples)
        sources = {high: (product, torch.finfo(product.dtype).eps)}
        ends = [high]
    else:
        sources = subgroup_means(ranks, samples, read_matrix)
        ends = tiers[1:]
    for end in ends:
        matrix, upload_epsilon = sources[end]
        (tail_u, tail_s, tail_vh), row = _residual_slots(matrix, *projector, end-low,
            upload_epsilon=upload_epsilon, prefix_epsilon=prefix_epsilon)
        used = row['effective_rank']
        slots[0][:, low:low+used], slots[1][low:low+used], slots[2][low:low+used] = tail_u, tail_s, tail_vh
        if end != high and used:
            basis_u, basis_v = torch.cat((basis_u, tail_u), dim=1), torch.cat((basis_v, tail_vh.T), dim=1)
            projector = _projection_basis(basis_u, basis_v)
        owners = (_owners(ranks, samples, end) if mode == SEQUENTIAL else
                  dict(contributor_ids=None, contributor_count=None, contributor_train_samples=None,
                       partition_contributors=[dict(start=b['partition_start'], end=b['partition_end'],
                           contributor_ids=b['contributor_ids'], contributor_count=b['contributor_count'],
                           contributor_train_samples=b['contributor_train_samples_total'])
                           for b in blocks]))
        rows.append(dict(segment_start=low, segment_end=end, svd_calls=1, **row, **owners))
        low = end
    return slots, rows


@torch.no_grad()
def previous_fill(average, triplet, ranks, samples):
    tiers = sorted(set(ranks.values()))
    if len(tiers) == 1:
        return average, []
    u, s, vh = triplet
    maximum = tiers[-1]
    if not 0 < tiers[0] <= maximum <= len(s):
        raise ValueError('Previous-tail fill requires the actual download triplet through the largest rank')
    total = sum(samples.values())
    coefficient = torch.zeros_like(s[:maximum])
    rows = []
    for low, high in zip([0]+tiers[:-1], tiers):
        owners = _owners(ranks, samples, high)
        missing = total-owners['contributor_train_samples']
        coefficient[low:high] = missing/total
        rows.append(dict(segment_start=low, segment_end=high, svd_calls=0, fill_sample_mass=missing/total,
            effective_rank=int((s[low:high] > 0).sum()), missing_slots=0, **owners))
    return average+(u[:, :maximum]*(s[:maximum]*coefficient))@vh[:maximum], rows


@torch.no_grad()
def aggregate(server):
    download = server.tail_download
    mother = server.global_model_set[0]
    if download is None or download.mother is not mother or download.loop != server.loop_round or server.K != 1:
        raise RuntimeError('Tail aggregation requires the current round download, before replacing the mother')
    order = [c.id for c in server.selected_clients]
    ids = list(range(server.num_clients))
    if (server.groups != [ids] or sorted(order) != ids or any(
            c.download_round != download.loop or c.upload_round != download.loop for c in server.clients)):
        raise RuntimeError('Tail aggregation requires complete fresh K1 uploads')
    start = time.perf_counter()
    mode = download.mode
    params = dict(mother.named_parameters())
    samples = {c.id: c.train_samples for c in server.clients}
    total = sum(samples.values())
    fractions = {cid: n/total for cid, n in samples.items()}

    def uploads():
        for cid in order:
            yield cid, fractions[cid], server.clients[cid].full_upload_parameters(0, server.device)

    result, metrics, weights, matrices = aggregate_group_updates(params, uploads, fractions, ids, 'group_avg_only')
    names = {id(param): name for name, param in params.items()}
    next_slots = {}
    layer_rows, segments = [], []
    common = dict(loop_round=download.loop, completed_train_count=download.loop+1, server_aggregation=mode)
    for name in download.layers:
        tick = time.perf_counter()
        layer = mother.get_submodule(name)
        key = names[id(layer.weight)]
        local_layers = {cid: server.clients[cid].model_set[0].get_submodule(name) for cid in order}
        ranks = {cid: local.rank for cid, local in local_layers.items()}
        if ranks != download.ranks[name]:
            raise RuntimeError(f'Local ranks for {name} changed since download')
        average = weight_matrix(result[key], layer)
        uniform = len(set(ranks.values())) == 1
        rows = []
        if not uniform:
            if mode in PROTECTED:
                entries = [dict(client_id=cid, **factors(local)) for cid, local in local_layers.items()]
                def read_matrix(cid):
                    weight = server.clients[cid].full_upload_parameters(0)[key].to(average.device)
                    return weight_matrix(weight, layer)

                slots, rows = protected_slots(average, entries, samples, mode, read_matrix)
                next_slots[name] = slots
                u, s, vh = slots
                result[key] = matrix_weight((u*s)@vh, layer)
            else:
                updated, rows = previous_fill(average, download.slots[name], ranks, samples)
                result[key] = matrix_weight(updated, layer)
        if not torch.isfinite(result[key]).all():
            raise FloatingPointError(f'Nonfinite tail aggregation result for {name}')
        layer_rows.append(dict(common, layer=name, matrix_shape=list(average.shape), uniform_rank_legacy_fallback=uniform,
            aggregation_svd_calls=sum(row['svd_calls'] for row in rows), actual_client_ranks=ranks,
            aggregation_seconds=time.perf_counter()-tick))
        segments.extend(dict(common, layer=name, **row) for row in rows)
    for name, param in params.items():
        param.copy_(result[name])
    if mode in PROTECTED:
        server.tail_ordered = dict(method=mode, source_completed_train_count=download.loop+1, layers=next_slots)
    download.release()
    server.tail_download = None
    server.tail_layers.extend(layer_rows)
    server.tail_segments.extend(segments)
    _sync(server.device)
    timing = dict(common, model_id=0, phase='grouped', aggregation_mode=mode, aggregation_seconds=time.perf_counter()-start)
    matrices.update(reference_diagnostic_scope='ordinary Avg upload reference', scalar_weight_scope='ordinary Avg base and unmodified parameters')
    server.uploaded_ids = order
    server.aggregation_records.append(dict(timing, **metrics, matrices=matrices))
    server.weight_records.extend(dict(timing, **row, weight_scope=matrices['scalar_weight_scope']) for row in weights)
    server.last_aggregation = [dict(metrics=metrics, rows=weights, matrices=matrices)]
    with (Path(server.report_dir())/'tail_aggregation.jsonl').open('a', encoding='utf-8') as stream:
        json.dump(dict(downloads=server.tail_downloads[-len(download.layers):], layers=layer_rows, segments=segments),
                  stream, allow_nan=False)
        stream.write('\n')
    return server.last_aggregation


def manifest(server):
    saved = server.tail_ordered
    return dict(download_svd_calls=sum(row['svd_calls'] for row in server.tail_downloads),
        aggregation_svd_calls=sum(row['aggregation_svd_calls'] for row in server.tail_layers),
        ordered_download_artifact=ARTIFACT if saved is not None else None,
        ordered_source_completed_train_count=saved['source_completed_train_count'] if saved is not None else None)


def save_ordered(server, root):
    saved = server.tail_ordered
    if saved is None:
        return {}
    layers = {name: tuple(t.detach().cpu() for t in slots) for name, slots in saved['layers'].items()}
    torch.save(dict(saved, layers=layers, schema_version=1, model_id=0,
                    initial_parameter_sha256=server.initial_hash), root/ARTIFACT)
    return dict(ordered_download_artifact=ARTIFACT, ordered_source_completed_train_count=saved['source_completed_train_count'])
