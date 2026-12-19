"""Read-only comparisons of consecutive CNN server download decompositions."""
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import torch

from utils.matrix_tail_compensation import weight_matrix
from utils.multi_fc1_rank import effective_local_mode
from utils.multi_group_svd import DEFAULT_FACTORIZED_LAYERS, factorized_layers


TABLES = ('layers', 'prefix', 'transfer', 'energy')
PRECISION_TABLES = ('layers', 'prefix', 'transfer')
FILENAME = 'cnn_svd_drift'


def add_arguments(parser):
    parser.add_argument('--multi_cnn_svd_drift_diagnostics', type=int, choices=(0, 1), default=0,
                        help='Read-only drift between actual previous-tail-fill downloads')
    parser.add_argument('--multi_cnn_svd_drift_fp64_reference', type=int, choices=(0, 1), default=0,
                        help='Recompute a CPU FP64 SVD of each mother layer for drift diagnostics')


def enabled(args):
    return bool(getattr(args, 'multi_cnn_svd_drift_diagnostics', 0))


def reference_enabled(args):
    return bool(getattr(args, 'multi_cnn_svd_drift_fp64_reference', 0))


def validate(args):
    value = getattr(args, 'multi_cnn_svd_drift_diagnostics', 0)
    if type(value) is not int or value not in (0, 1):
        raise ValueError('multi_cnn_svd_drift_diagnostics must be 0 or 1')
    reference = getattr(args, 'multi_cnn_svd_drift_fp64_reference', 0)
    if type(reference) is not int or reference not in (0, 1):
        raise ValueError('multi_cnn_svd_drift_fp64_reference must be 0 or 1')
    if reference and not value:
        raise ValueError('multi_cnn_svd_drift_fp64_reference requires multi_cnn_svd_drift_diagnostics=1')
    if value and (args.algorithm != 'FedMultiGroupProj' or args.model_family != 'Decom_CNN-5-512'
                  or not getattr(args, 'multi_svd', False) or not getattr(args, 'multi_avg_proto_ablation', False)
                  or args.num_server_models != 1 or args.join_ratio != 1.
                  or args.multi_svd_aggregation != 'previous_tail_fill'
                  or factorized_layers(args) != DEFAULT_FACTORIZED_LAYERS
                  or getattr(args, 'multi_fc1_local_mode', 'full') not in ('full', 'staged_weighted_frozen')):
        raise ValueError('SVD drift requires K1 full-participation CNN previous_tail_fill, all three factorized layers, '
                         'and full or staged_weighted_frozen local training')


def round_context(args, loop, aggregation):
    return dict(loop_round=loop, download_round=loop+1, previous_download_round=loop if loop else None,
                source_completed_train_count=loop,
                source_local_mode=effective_local_mode(args, loop-1) if loop else None,
                current_local_mode=effective_local_mode(args, loop),
                local_warmup_rounds=getattr(args, 'multi_cnn_local_warmup_rounds', 0),
                aggregation_mode=aggregation, factorized_layers=list(DEFAULT_FACTORIZED_LAYERS))


@dataclass(frozen=True)
class Snapshot:
    matrix: torch.Tensor
    u: torch.Tensor
    singular: torch.Tensor
    vh: torch.Tensor
    left_orth: torch.Tensor
    right_orth: torch.Tensor
    quality: dict
    input_dtype: str
    relative_floor: float
    rank_threshold: float
    effective_rank: int

    @property
    def nbytes(self):
        return self.factor_bytes+self.matrix.numel()*self.matrix.element_size()

    @property
    def factor_bytes(self):
        return sum(t.numel()*t.element_size() for t in (
            self.u,self.singular,self.vh,self.left_orth,self.right_orth))


def _orthogonality_error(basis):
    error = basis.T@basis
    error.diagonal().sub_(1.)
    return _norm(error), float(error.abs().max())


def _ordered_qr(basis, side, tolerance, effective_rank, relative_floor):
    before_fro, before_max = _orthogonality_error(basis)
    orthogonal, triangular = torch.linalg.qr(basis,mode='reduced')
    min_valid_diagonal = None
    if effective_rank:
        valid = basis[:, :effective_rank]
        scale = float(torch.linalg.vector_norm(valid,dim=0).max())
        min_diagonal = float(triangular.diagonal()[:effective_rank].abs().min())
        min_valid_diagonal = _ratio(min_diagonal,scale)
        if min_valid_diagonal is None or not min_valid_diagonal > relative_floor:
            raise FloatingPointError(f'{side} QR input has dependent or degenerate valid directions: '
                                     f'rank={effective_rank}, relative min |R_ii|={min_valid_diagonal}, '
                                     f'floor={relative_floor:g}')
    after_fro, after_max = _orthogonality_error(orthogonal)
    if not after_fro <= tolerance or not after_max <= tolerance:
        raise FloatingPointError(f'{side} FP64 QR orthogonality error exceeds {tolerance:g}: '
                                 f'Frobenius={after_fro:g}, max_abs={after_max:g}')
    return orthogonal, {
        f'{side}_orthogonality_fro_before':before_fro,
        f'{side}_orthogonality_max_abs_before':before_max,
        f'{side}_orthogonality_fro_after':after_fro,
        f'{side}_orthogonality_max_abs_after':after_max,
        f'{side}_qr_min_valid_diagonal_relative':min_valid_diagonal,
    }


@torch.no_grad()
def snapshot(weight, layer, triplet):
    """Copy onto CPU before upcasting, leaving the train device and SVD inputs untouched."""
    u, singular, vh = (t.detach().to(device='cpu', copy=True).to(torch.float64) for t in triplet)
    matrix = weight_matrix(weight.detach().to(device='cpu', copy=True).to(torch.float64), layer)
    return _snapshot_from_triplet(matrix,u,singular,vh,triplet[1].dtype)


@torch.no_grad()
def reference_snapshot(matrix):
    """The input is the original mother matrix already copied to CPU FP64."""
    if matrix.device.type != 'cpu' or matrix.dtype != torch.float64:
        raise ValueError('Reference SVD requires the CPU FP64 mother matrix')
    start = time.perf_counter()
    u, singular, vh = torch.linalg.svd(matrix,full_matrices=False)
    svd_seconds = time.perf_counter()-start
    return _snapshot_from_triplet(matrix,u,singular,vh,matrix.dtype), svd_seconds


def _snapshot_from_triplet(matrix, u, singular, vh, input_dtype):
    m, n = matrix.shape
    count = min(m, n)
    if (singular.shape != (count,) or u.shape != (m, count) or vh.shape != (count, n)
            or not all(torch.isfinite(t).all() for t in (matrix, u, singular, vh))
            or (singular < 0).any() or (singular[1:] > singular[:-1]).any()):
        raise ValueError('Drift observation requires a finite, sorted economy-sized download triplet')
    relative_floor = max(8*torch.finfo(input_dtype).eps, max(m,n)*torch.finfo(torch.float64).eps)
    threshold = relative_floor*float(singular[0])
    effective_rank = int((singular > threshold).sum())
    qr_tolerance = 32*torch.finfo(torch.float64).eps*max(m,n)
    left_orth, left_quality = _ordered_qr(u,'left',qr_tolerance,effective_rank,relative_floor)
    right_orth, right_quality = _ordered_qr(vh.T,'right',qr_tolerance,effective_rank,relative_floor)
    reconstructed = (u*singular)@vh
    reconstructed.sub_(matrix)
    reconstruction_error = _norm(reconstructed)
    quality = dict(left_quality, **right_quality, direction_roundoff_tolerance=qr_tolerance,
                   svd_reconstruction_absolute_error=reconstruction_error,
                   svd_reconstruction_relative_error=_ratio(reconstruction_error,_norm(matrix)))
    return Snapshot(matrix, u, singular, vh, left_orth, right_orth, quality,
                    str(input_dtype), relative_floor, threshold,effective_rank)


def _ratio(numerator, denominator, floor=0.):
    return numerator/denominator if denominator > floor else None


def _norm(tensor):
    return float(torch.linalg.vector_norm(tensor))


def _dot(left, right):
    return float(torch.dot(left.reshape(-1), right.reshape(-1)))


def _boundary(singular, rank):
    sigma = float(singular[rank-1])
    following = float(singular[rank]) if rank < singular.numel() else None
    gap = sigma-following if following is not None else None
    lo = max(0,rank-5)
    return dict(sigma_at_rank=sigma, sigma_next=following, gap=gap,
                gap_relative=_ratio(gap,sigma) if gap is not None else None,
                neighbor_first_rank=lo+1, neighboring_singular_values=singular[lo:rank+5].tolist())


def _prefix_change(old, new, value_delta, full, floor):
    delta = new-old
    direction_delta = delta-value_delta
    magnitude, old_norm, new_norm = _norm(delta), _norm(old), _norm(new)
    relative = _ratio(magnitude,old_norm,floor)
    value, direction, cross = _norm(value_delta), _norm(direction_delta), 2*_dot(value_delta,direction_delta)
    cosine = (_dot(old,new)/(old_norm*new_norm) if min(old_norm,new_norm)>floor else None)
    return dict(prefix_absolute_change=magnitude, prefix_relative_change=relative,
                previous_prefix_norm=old_norm, current_prefix_norm=new_norm,
                absolute_amplification=_ratio(magnitude,full['full_absolute_change'],floor),
                relative_amplification=(_ratio(relative,full['full_relative_change'],
                    floor/full['previous_full_norm']) if relative is not None and full['full_relative_change'] is not None else None),
                prefix_cosine=max(-1.,min(1.,cosine)) if cosine is not None else None,
                spectral_value_change=value, spectral_direction_change=direction,
                twice_value_direction_inner_product=cross,
                squared_change_identity_residual=magnitude**2-(value**2+direction**2+cross))


PREFIX_CHANGES = ('prefix_absolute_change', 'prefix_relative_change', 'previous_prefix_norm',
                  'current_prefix_norm', 'absolute_amplification', 'relative_amplification', 'prefix_cosine',
                  'spectral_value_change', 'spectral_direction_change', 'twice_value_direction_inner_product',
                  'squared_change_identity_residual')


def _unit_interval(value, tolerance, metric):
    if not -tolerance <= value <= 1.+tolerance:
        raise FloatingPointError(f'{metric}={value:.17g} outside [0,1] by more than {tolerance:g}')
    return min(1.,max(0.,value))


def _direction_cross(previous, current):
    return dict(left=(previous.left_orth.T@current.left_orth).square_(),
                right=(previous.right_orth.T@current.right_orth).square_())


def _overlap_fields(crosses, rank, valid, tolerance):
    fields = {}
    for side in ('left','right'):
        raw = float(crosses[side][:rank,:rank].sum())/rank if valid else None
        overlap = _unit_interval(raw,tolerance,f'{side} prefix {rank}') if valid else None
        fields.update({f'{side}_prefix_overlap_raw':raw, f'{side}_prefix_overlap':overlap,
                       f'{side}_prefix_loss_dimensions':rank*(1.-overlap) if overlap is not None else None})
    return fields


def _transfer(crosses, bands, previous_rank, current_rank, tolerance):
    rows = []
    for source, (lo, hi) in enumerate(bands,1):
        size = hi-lo
        valid = max(0,min(hi,previous_rank)-lo)
        rows_from = slice(lo,lo+valid)
        fraction = valid/size
        remainder = {}
        for side, cross in crosses.items():
            outside = fraction-float(cross[rows_from,:].sum())/size if valid else None
            zero_space = float(cross[rows_from,current_rank:].sum())/size if valid else None
            remainder[f'{side}_outside_economy_raw'] = outside
            remainder[f'{side}_outside_economy'] = (_unit_interval(outside,tolerance,f'{side} outside economy')
                                                    if valid else None)
            remainder[f'{side}_current_zero_space'] = (_unit_interval(zero_space,tolerance,f'{side} zero space')
                                                       if valid else None)
        band_rows = []
        for target, (start,end) in enumerate(bands,1):
            valid_target = max(0,min(end,current_rank)-start)
            current_slots = slice(start,start+valid_target)
            band_rows.append(dict(previous_band=source, current_band=target, previous_start_rank=lo+1,
                previous_end_rank=hi, current_start_rank=start+1, current_end_rank=end,
                previous_band_size=size, previous_band_valid_rank=valid, current_band_valid_rank=valid_target,
                previous_invalid_fraction=1.-fraction, valid_source=bool(valid),
                **{f'{side}_transfer':_unit_interval(float(cross[rows_from,current_slots].sum())/size,tolerance,
                                                     f'{side} transfer band {source}->{target}') if valid else None
                   for side,cross in crosses.items()}))
        for side in crosses:
            mass_error = (math.fsum([r[f'{side}_transfer'] for r in band_rows] +
                                    [remainder[f'{side}_outside_economy'],
                                     remainder[f'{side}_current_zero_space']])-fraction) if valid else None
            if mass_error is not None and abs(mass_error)>tolerance:
                raise FloatingPointError(f'{side} transfer band {source} mass residual {mass_error:.17g}')
            remainder[f'{side}_row_mass_residual'] = mass_error
        rows.extend(dict(row,**remainder) for row in band_rows)
    return rows


@torch.no_grad()
def compare_layer(current, previous, capacities, *, comparable_ranks=None):
    """One calculation per distinct actual rank in this layer."""
    count = current.singular.numel()
    if not capacities or any(type(rank) is not int or not 1 <= rank <= count for rank in capacities):
        raise ValueError('Expected the actual client ranks for this download layer')
    if previous is not None and current.matrix.shape != previous.matrix.shape:
        raise ValueError('Download layer shape changed across rounds')
    bounds = sorted(set(capacities) | {0,count})
    bands = list(zip(bounds,bounds[1:]))
    current_norm = _norm(current.matrix)
    previous_norm = _norm(previous.matrix) if previous is not None else None
    absolute = _norm(current.matrix-previous.matrix) if previous is not None else None
    reference_norm = max(current_norm,previous_norm) if previous is not None else current_norm
    scale = max(current.relative_floor,previous.relative_floor) if previous is not None else current.relative_floor
    floor = scale*reference_norm
    full = dict(matrix_shape=list(current.matrix.shape), economy_rank=count,
                input_dtype=current.input_dtype, current_effective_rank=current.effective_rank,
                previous_effective_rank=previous.effective_rank if previous is not None else None,
                current_rank_threshold=current.rank_threshold,
                previous_rank_threshold=previous.rank_threshold if previous is not None else None,
                current_rank_relative_floor=current.relative_floor,
                previous_rank_relative_floor=previous.relative_floor if previous is not None else None,
                change_denominator_floor=floor, previous_full_norm=previous_norm, current_full_norm=current_norm,
                full_absolute_change=absolute,
                full_relative_change=_ratio(absolute,previous_norm,floor) if previous is not None else None,
                **current.quality)
    current_energy = current.singular.square()
    current_total = float(current_energy.sum())
    old_energy = previous.singular.square() if previous is not None else None
    old_total = float(old_energy.sum()) if old_energy is not None else None
    energy = []
    prefixes = []
    crosses = None
    tolerance = current.quality['direction_roundoff_tolerance']
    if previous is not None:
        tolerance = max(tolerance,previous.quality['direction_roundoff_tolerance'])
        crosses = _direction_cross(previous,current)
        old_prefix, new_prefix, value_delta = (torch.zeros_like(current.matrix) for _ in range(3))
    for i, (lo, hi) in enumerate(bands,1):
        portion = _ratio(float(current_energy[lo:hi].sum()),current_total)
        old_portion = _ratio(float(old_energy[lo:hi].sum()),old_total) if old_energy is not None else None
        energy.append(dict(band=i, start_rank=lo+1, end_rank=hi, band_size=hi-lo,
                           client_retained=hi in capacities, energy_fraction=portion,
                           previous_energy_fraction=old_portion,
                           energy_fraction_change=portion-old_portion if portion is not None and old_portion is not None else None,
                           cumulative_energy_fraction=_ratio(float(current_energy[:hi].sum()),current_total)))
        if hi not in capacities:
            continue
        boundary = _boundary(current.singular,hi)
        earlier = (_boundary(previous.singular,hi) if previous is not None else dict.fromkeys(boundary))
        valid = (hi <= min(current.effective_rank,previous.effective_rank) if previous is not None else None)
        row = dict(actual_rank=hi, capacity_levels=capacities[hi], prefix_overlap_valid=valid,
                   cumulative_energy_fraction=energy[-1]['cumulative_energy_fraction'],
                   previous_cumulative_energy_fraction=(_ratio(float(old_energy[:hi].sum()),old_total)
                                                        if old_energy is not None else None),
                   **boundary, **{f'previous_{key}':value for key,value in earlier.items()})
        if previous is not None:
            slot = slice(lo,hi)
            prev_u, prev_vh = previous.u[:,slot], previous.vh[slot]
            old_prefix.add_((prev_u*previous.singular[slot])@prev_vh)
            new_prefix.add_((current.u[:,slot]*current.singular[slot])@current.vh[slot])
            value_delta.add_((prev_u*(current.singular[slot]-previous.singular[slot]))@prev_vh)
            row.update(_prefix_change(old_prefix,new_prefix,value_delta,full,floor))
        else:
            row.update(dict.fromkeys(PREFIX_CHANGES))
        row.update(_overlap_fields(crosses,hi,valid,tolerance))
        prefixes.append(row)
    transfer = []
    if crosses is not None:
        native_ranks = (previous.effective_rank,current.effective_rank)
        transfer = _transfer(crosses,bands,*native_ranks,tolerance)
    rows = dict(layers=[full], prefix=prefixes, transfer=transfer, energy=energy)
    if comparable_ranks is not None:
        rows['comparable_transfer'] = (
            _transfer(crosses,bands,*comparable_ranks,tolerance)
            if crosses is not None and comparable_ranks != native_ranks else transfer)
    return rows


def common_ranks(actual, reference):
    """Apply the same absolute threshold, then use the common available slot count."""
    threshold = max(actual.rank_threshold,reference.rank_threshold)
    actual_rank = int((actual.singular>threshold).sum())
    reference_rank = int((reference.singular>threshold).sum())
    return dict(comparable_rank_threshold=threshold, actual_rank_at_common_threshold=actual_rank,
                reference_rank_at_common_threshold=reference_rank, comparable_effective_rank=min(actual_rank,reference_rank))


def _block(snapshot, slots):
    return (snapshot.u[:,slots]*snapshot.singular[slots])@snapshot.vh[slots]


def _transfer_differences(actual_rows, reference_rows):
    rows = []
    for actual,reference in zip(actual_rows,reference_rows,strict=True):
        row = dict(actual)
        for side in ('left','right'):
            for suffix in ('transfer','outside_economy','outside_economy_raw','current_zero_space','row_mass_residual'):
                key = f'{side}_{suffix}'
                a,r = row.pop(key),reference[key]
                row[f'actual_{key}'] = a
                row[f'reference_{key}'] = r
                row[f'{key}_difference'] = a-r if a is not None else None
        rows.append(row)
    return rows


@torch.no_grad()
def compare_precision(actual, reference, previous_actual, previous_reference,
                      actual_rows, reference_rows, current_ranks, previous_ranks):
    """Use raw triplets for same-round errors and differences of consecutive errors."""
    afull,rfull = actual_rows['layers'][0],reference_rows['layers'][0]
    floor = max(afull['change_denominator_floor'],rfull['change_denominator_floor'])
    comparable_rank = current_ranks['comparable_effective_rank']
    comparable_across_rounds = (min(comparable_rank,previous_ranks['comparable_effective_rank'])
                                if previous_ranks is not None else None)
    full_change = afull['full_absolute_change']
    layer = dict(current_ranks, **{f'previous_{k}':previous_ranks[k] if previous_ranks is not None else None
                                  for k in current_ranks},
                 actual_effective_rank=actual.effective_rank, reference_effective_rank=reference.effective_rank,
                 full_absolute_change=full_change, full_relative_change=afull['full_relative_change'],
                 denominator_floor=floor)
    for label, full in (('actual',afull),('reference',rfull)):
        error = full['svd_reconstruction_absolute_error']
        layer.update({f'{label}_reconstruction_absolute_error':error,
                      f'{label}_reconstruction_relative_error':full['svd_reconstruction_relative_error'],
                      f'{label}_reconstruction_to_full_change':_ratio(error,full_change,floor) if full_change is not None else None})
    crosses = _direction_cross(actual,reference)
    tolerance = max(actual.quality['direction_roundoff_tolerance'],reference.quality['direction_roundoff_tolerance'])
    error, ref_prefix = (torch.zeros_like(actual.matrix) for _ in range(2))
    old_error = torch.zeros_like(error) if previous_reference is not None else None
    prefixes, lo = [], 0
    for a,r in zip(actual_rows['prefix'],reference_rows['prefix'],strict=True):
        rank = a['actual_rank']
        slots = slice(lo,rank)
        current_ref_block = _block(reference,slots)
        ref_prefix.add_(current_ref_block)
        error.add_(_block(actual,slots).sub_(current_ref_block))
        difference = _norm(error)
        temporal_difference = None
        if old_error is not None:
            old_error.add_(_block(previous_actual,slots).sub_(_block(previous_reference,slots)))
            temporal_difference = _norm(error-old_error)
        change = r['prefix_absolute_change']
        row = dict(actual_rank=rank,capacity_levels=a['capacity_levels'],comparable_effective_rank=comparable_rank,
                   same_round_overlap_valid=rank<=comparable_rank,
                   actual_prefix_absolute_change=a['prefix_absolute_change'], reference_prefix_absolute_change=change,
                   actual_prefix_relative_change=a['prefix_relative_change'],
                   reference_prefix_relative_change=r['prefix_relative_change'],
                   actual_absolute_amplification=a['absolute_amplification'], reference_absolute_amplification=r['absolute_amplification'],
                   actual_relative_amplification=a['relative_amplification'], reference_relative_amplification=r['relative_amplification'],
                   prefix_absolute_error=difference, prefix_relative_error=_ratio(difference,_norm(ref_prefix),floor),
                   prefix_error_to_reference_change=_ratio(difference,change,floor) if change is not None else None,
                   cross_round_prefix_delta_error=temporal_difference,
                   cross_round_prefix_delta_error_to_reference_change=(
                       _ratio(temporal_difference,change,floor) if change is not None else None),
                   singular_prefix_l2_error=_norm(actual.singular[:rank]-reference.singular[:rank]),
                   singular_at_rank_error=a['sigma_at_rank']-r['sigma_at_rank'],
                   singular_next_error=a['sigma_next']-r['sigma_next'] if a['sigma_next'] is not None else None,
                   actual_gap=a['gap'], reference_gap=r['gap'])
        row.update(_overlap_fields(crosses,rank,rank<=comparable_rank,tolerance))
        comparable = comparable_across_rounds is not None and rank<=comparable_across_rounds
        for side in ('left','right'):
            key = f'{side}_prefix_overlap'
            row[f'actual_cross_round_{key}_comparable'] = a[key] if comparable else None
            row[f'reference_cross_round_{key}_comparable'] = r[key] if comparable else None
        prefixes.append(row)
        lo = rank
    return dict(layers=[layer],prefix=prefixes,
                transfer=_transfer_differences(actual_rows['comparable_transfer'],reference_rows['comparable_transfer']))


def _append_tables(destination, rows, shared):
    for name in destination:
        for row in rows[name]:
            combined = dict(shared,**row)
            if name=='prefix':
                mapping = row['capacity_levels']
                combined['capacity_level'] = mapping[0]['capacity_level'] if len(mapping)==1 else None
                combined['rank_rate'] = mapping[0]['rank_rate'] if len(mapping)==1 else None
                if 'full_absolute_change' in rows['layers'][0] and 'prefix_absolute_change' in row:
                    combined['full_absolute_change'] = rows['layers'][0]['full_absolute_change']
                    combined['full_relative_change'] = rows['layers'][0]['full_relative_change']
            destination[name].append(combined)


class Observer:
    def __init__(self, directory, *, fp64_reference=False):
        self.path = Path(directory)/f'{FILENAME}.jsonl'
        self.previous = {}
        self.last_loop = None
        self.rows = {key:[] for key in TABLES}
        self.fp64_reference = fp64_reference
        self.previous_reference = {}
        self.reference_rows = {key:[] for key in TABLES} if fp64_reference else {}
        self.precision_rows = {key:[] for key in PRECISION_TABLES} if fp64_reference else {}

    def tables(self):
        tables = {f'{FILENAME}_{key}':rows for key,rows in self.rows.items()}
        tables.update({f'{FILENAME}_reference_{key}':rows for key,rows in self.reference_rows.items()})
        tables.update({f'{FILENAME}_precision_{key}':rows for key,rows in self.precision_rows.items()})
        return tables

    def manifest(self):
        layers = self.rows['layers']
        manifest = dict(enabled=True, device='cpu', arithmetic='float64',
                    history='one independent matrix, raw economy triplet and both ordered QR bases per layer',
                    direction_bases='unpivoted reduced CPU FP64 QR; ordered increments between nested prefix spaces',
                    direction_roundoff_tolerance='32 * eps(FP64) * max(matrix shape); fail outside tolerance',
                    reconstruction_and_weight_changes='original downloaded SVD triplet',
                    comparison_time='actual download R(t) vs R(t-1); source mode from training R(t-1)',
                    numerical_rank_threshold='sigma_max * max(8 * eps(input SVD dtype), max(shape) * eps(float64))',
                    ratio_denominator_floor='max of both rank-relative floors times max of both full matrix norms',
                    transfer='valid directions only, divided by the full previous band width; source zero slots, '
                             'projection into current zero slots and outside current economy basis reported separately',
                    index_convention='download rounds and rank slots are 1-based, band endpoints inclusive',
                    jsonl=str(self.path), rounds_recorded=len({r['loop_round'] for r in layers}),
                    total_diagnostic_seconds=sum(r['diagnostic_seconds'] for r in layers),
                    cpu_history_bytes=sum(s.nbytes for s in self.previous.values()))
        if self.fp64_reference:
            precision = self.precision_rows['layers']
            manifest['fp64_reference'] = dict(enabled=True, source='CPU FP64 copy of the actual mother before decomposition',
                reference_svd_calls=sum(row['reference_svd_calls'] for row in precision),
                reference_svd_seconds=sum(row['reference_svd_seconds'] for row in precision),
                additional_diagnostic_seconds=sum(row['additional_diagnostic_seconds'] for row in precision),
                native_rank_threshold='calculated independently from each SVD dtype and leading singular value',
                comparable_rank_rule='maximum native absolute threshold at each download; minimum rank at that threshold',
                temporal_error='Frobenius norm of the difference of same-round Actual minus Reference truncation errors',
                cpu_additional_history_bytes=self._reference_history_bytes(),
                cpu_explicit_tensor_peak_estimate_bytes=max(
                    (row['cpu_combined_tensor_peak_bytes_estimate'] for row in precision),default=0))
        return manifest

    def _reference_history_bytes(self):
        # Both snapshots share a single read-only CPU FP64 copy of the mother.
        return sum(s.factor_bytes for s in self.previous_reference.values())

    @torch.no_grad()
    def record(self, server, download):
        loop = download.loop
        if loop != (0 if self.last_loop is None else self.last_loop+1):
            raise RuntimeError('SVD drift requires consecutive downloads')
        context = round_context(server.args,loop,download.mode)
        round_rows = {key:[] for key in TABLES}
        reference_round = {key:[] for key in self.reference_rows}
        precision_round = {key:[] for key in self.precision_rows}
        for name in download.layers:
            start = time.perf_counter()
            layer = download.mother.get_submodule(name)
            current = snapshot(layer.weight,layer,download.slots[name])
            previous = self.previous.get(name)
            by_rank = defaultdict(dict)
            for client in server.clients:
                rank = download.ranks[name][client.id]
                by_rank[rank][client.capacity_level] = client.rank_rate
            capacities = {rank:[dict(capacity_level=level, rank_rate=rate) for level,rate in sorted(levels.items())]
                          for rank,levels in by_rank.items()}
            comparable = None
            reference_setup_seconds = 0.
            if self.fp64_reference:
                reference_start = time.perf_counter()
                reference, reference_svd_seconds = reference_snapshot(current.matrix)
                previous_reference = self.previous_reference.get(name)
                current_ranks = common_ranks(current,reference)
                previous_ranks = common_ranks(previous,previous_reference) if previous is not None else None
                comparable = (previous_ranks['comparable_effective_rank'] if previous_ranks is not None else None,
                              current_ranks['comparable_effective_rank'])
                reference_setup_seconds = time.perf_counter()-reference_start
            rows = compare_layer(current,previous,capacities,comparable_ranks=comparable)
            history_before = sum(s.nbytes for s in self.previous.values())
            self.previous[name] = current
            layer_row = rows['layers'][0]
            m,n = current.matrix.shape
            k = min(m,n)
            # Bound explicit tensor work during snapshot creation and comparison separately.
            # Allocator and BLAS/LAPACK internals are excluded.
            snapshot_workspace = 8*(m*n+k*k+max(m,n)*k)
            comparison_workspace = 8*(6*m*n+2*k*k+max(m,n)*k) if previous is not None else 0
            layer_row.update(cpu_history_bytes=sum(s.nbytes for s in self.previous.values()),
                             cpu_snapshot_bytes=current.nbytes,
                             cpu_tensor_peak_bytes_estimate=history_before+current.nbytes+
                             max(snapshot_workspace,comparison_workspace),
                             diagnostic_cuda_tensor_bytes=0)
            shared = dict(context, layer=name, matrix_shape=layer_row['matrix_shape'],
                          current_effective_rank=layer_row['current_effective_rank'],
                          previous_effective_rank=layer_row['previous_effective_rank'],
                          diagnostic_seconds=time.perf_counter()-start-reference_setup_seconds)
            _append_tables(round_rows,rows,shared)
            if self.fp64_reference:
                reference_start = time.perf_counter()
                ref_rows = compare_layer(reference,previous_reference,capacities,comparable_ranks=comparable)
                precision = compare_precision(current,reference,previous,previous_reference,
                                              rows,ref_rows,current_ranks,previous_ranks)
                ref_history_before = self._reference_history_bytes()
                self.previous_reference[name] = reference
                added_seconds = reference_setup_seconds+time.perf_counter()-reference_start
                precision['layers'][0].update(
                    reference_svd_calls=1, reference_svd_seconds=reference_svd_seconds,
                    additional_diagnostic_seconds=added_seconds,
                    cpu_reference_history_bytes=self._reference_history_bytes(),
                    cpu_combined_history_bytes=layer_row['cpu_history_bytes']+self._reference_history_bytes(),
                    cpu_combined_tensor_peak_bytes_estimate=history_before+current.nbytes+ref_history_before+
                    reference.factor_bytes+8*(6*m*n+2*k*k+max(m,n)*k))
                _append_tables(reference_round,ref_rows,dict(shared,current_effective_rank=reference.effective_rank,
                    previous_effective_rank=previous_reference.effective_rank if previous_reference is not None else None,
                    diagnostic_seconds=added_seconds))
                _append_tables(precision_round,precision,dict(shared,diagnostic_seconds=added_seconds))
        record = dict(context,**round_rows)
        if self.fp64_reference:
            record.update(reference=reference_round, precision=precision_round)
        with self.path.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(record,allow_nan=False)+'\n')
        for key in TABLES:
            self.rows[key].extend(round_rows[key])
        for key in reference_round:
            self.reference_rows[key].extend(reference_round[key])
        for key in precision_round:
            self.precision_rows[key].extend(precision_round[key])
        self.last_loop = loop
