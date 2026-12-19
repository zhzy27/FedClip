from dataclasses import replace
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_multi_cnn_local_warmup import warmup_config
from test_multi_cnn_prefix_eval import config
from utils import multi_cnn_svd_drift as drift


def make_snapshot(u, values, vh, *, dtype=torch.float64):
    u = torch.as_tensor(u,dtype=dtype)
    s = torch.as_tensor(values,dtype=dtype)
    vh = torch.as_tensor(vh,dtype=dtype)
    matrix = (u*s)@vh
    return drift.snapshot(matrix, SimpleNamespace(), (u,s,vh))


def compare(previous, current, *ranks):
    return drift.compare_layer(current,previous,{r:[] for r in ranks})


def precision(actual, reference, ranks, *, old_actual=None, old_reference=None):
    capacities = {rank:[] for rank in ranks}
    current_ranks = drift.common_ranks(actual,reference)
    previous_ranks = drift.common_ranks(old_actual,old_reference) if old_actual is not None else None
    common = (previous_ranks['comparable_effective_rank'] if previous_ranks is not None else None,
              current_ranks['comparable_effective_rank'])
    actual_rows = drift.compare_layer(actual,old_actual,capacities,comparable_ranks=common)
    reference_rows = drift.compare_layer(reference,old_reference,capacities,comparable_ranks=common)
    return drift.compare_precision(actual,reference,old_actual,old_reference,
                                   actual_rows,reference_rows,current_ranks,previous_ranks)


class CNNSVDDriftTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.eye = torch.eye(3,dtype=torch.float64)

    def test_identical_and_first_download(self):
        current = make_snapshot(self.eye,[3,2,1],self.eye)
        first = compare(None,current,1,2,3)
        self.assertEqual(first['transfer'],[])
        self.assertIsNone(first['layers'][0]['full_absolute_change'])
        self.assertIsNone(first['prefix'][0]['prefix_overlap_valid'])
        self.assertIsNone(first['prefix'][0]['previous_gap'])
        with patch('torch.linalg.svd', side_effect=AssertionError('must reuse download factors')):
            same = compare(current,current,1,2,3)
        self.assertEqual(same['layers'][0]['full_absolute_change'],0.)
        self.assertEqual(same['layers'][0]['full_relative_change'],0.)
        self.assertIsNone(same['prefix'][-1]['gap'])
        self.assertIsNone(same['prefix'][-1]['sigma_next'])
        for row in same['prefix']:
            self.assertEqual(row['left_prefix_overlap'],1.)
            self.assertEqual(row['right_prefix_overlap'],1.)
            self.assertEqual(row['prefix_absolute_change'],0.)
            self.assertEqual(row['prefix_cosine'],1.)
            self.assertIsNone(row['absolute_amplification'])
            self.assertIsNone(row['relative_amplification'])
        for row in same['transfer']:
            expected = float(row['previous_band']==row['current_band'])
            self.assertEqual(row['left_transfer'],expected)
            self.assertEqual(row['right_transfer'],expected)

    def test_signs_and_rotation_within_equal_singular_band(self):
        before = make_snapshot(self.eye,[2,2,1],self.eye)
        signs = torch.diag(torch.tensor([-1.,1.,-1.],dtype=torch.float64))
        rotation = torch.tensor([[.6,-.8,0.],[.8,.6,0.],[0.,0.,1.]],dtype=torch.float64)
        for transform in (signs,rotation):
            after = make_snapshot(transform,[2,2,1],transform.T)
            rows = compare(before,after,2,3)
            self.assertAlmostEqual(rows['layers'][0]['full_absolute_change'],0.,places=13)
            for row in rows['prefix']:
                self.assertAlmostEqual(row['left_prefix_overlap'],1.,places=13)
                self.assertAlmostEqual(row['right_prefix_overlap'],1.,places=13)
                self.assertAlmostEqual(row['spectral_direction_change'],0.,places=13)
            self.assertAlmostEqual(rows['transfer'][0]['left_transfer'],1.,places=13)
            self.assertAlmostEqual(rows['transfer'][1]['right_transfer'],0.,places=13)

    def test_ordered_qr_removes_scale_error_without_hiding_small_rotation(self):
        angle = .02
        c, s = math.cos(angle), math.sin(angle)
        rotation = torch.tensor([[c,-s,0.],[s,c,0.],[0.,0.,1.]],dtype=torch.float64)
        scale = torch.tensor([1.0002,1.0002,1.],dtype=torch.float64)
        before = make_snapshot(self.eye*scale,[3,2,1],self.eye/scale[:,None])
        after = make_snapshot(rotation*scale,[3,2,1],rotation.T/scale[:,None])
        self.assertGreater(float((before.u[:,:1].T@after.u[:,:1]).square().sum()),1.)
        with patch('torch.linalg.svd',side_effect=AssertionError('use the downloaded triplet')):
            rows = compare(before,after,1,2,3)
        first = rows['prefix'][0]
        for side in ('left','right'):
            self.assertAlmostEqual(first[f'{side}_prefix_overlap_raw'],c*c,places=14)
            self.assertAlmostEqual(first[f'{side}_prefix_overlap'],c*c,places=14)
            self.assertAlmostEqual(first[f'{side}_prefix_loss_dimensions'],s*s,places=14)
            self.assertAlmostEqual(rows['transfer'][0][f'{side}_transfer'],c*c,places=14)
            self.assertAlmostEqual(rows['transfer'][1][f'{side}_transfer'],s*s,places=14)
            self.assertGreater(rows['layers'][0][f'{side}_orthogonality_fro_before'],1e-4)
            self.assertLess(rows['layers'][0][f'{side}_orthogonality_fro_after'],1e-14)
            self.assertLess(rows['layers'][0][f'{side}_orthogonality_max_abs_after'],1e-14)
        self.assertAlmostEqual(rows['prefix'][1]['left_prefix_overlap_raw'],1.,places=14)
        clean_before = make_snapshot(self.eye,[3,2,1],self.eye)
        clean_after = make_snapshot(rotation,[3,2,1],rotation.T)
        reference = compare(clean_before,clean_after,1,2,3)
        for row, clean in zip(rows['prefix'],reference['prefix']):
            self.assertAlmostEqual(row['prefix_absolute_change'],clean['prefix_absolute_change'],places=13)
            self.assertAlmostEqual(row['spectral_direction_change'],clean['spectral_direction_change'],places=13)

    def test_reconstruction_uses_raw_factors_and_zero_norm_is_safe(self):
        singular = torch.tensor([3.,2.,1.],dtype=torch.float64)
        matrix = torch.diag(singular)
        scaled = self.eye*torch.tensor([1.0002,1.,1.],dtype=torch.float64)
        after = drift.snapshot(matrix,SimpleNamespace(),(scaled,singular,self.eye))
        base = make_snapshot(self.eye,[3,2,1],self.eye)
        rows = compare(base,after,1)
        [quality] = rows['layers']
        self.assertAlmostEqual(quality['svd_reconstruction_absolute_error'],.0006,places=14)
        self.assertAlmostEqual(quality['svd_reconstruction_relative_error'],.0006/math.sqrt(14),places=14)
        self.assertAlmostEqual(rows['prefix'][0]['prefix_absolute_change'],.0006,places=14)
        self.assertEqual(rows['prefix'][0]['left_prefix_overlap_raw'],1.)
        zero = make_snapshot(self.eye,[0,0,0],self.eye)
        self.assertEqual(zero.quality['svd_reconstruction_absolute_error'],0.)
        self.assertIsNone(zero.quality['svd_reconstruction_relative_error'])

    def test_significant_projection_violation_is_reported(self):
        current = make_snapshot(self.eye,[3,2,1],self.eye)
        invalid = replace(current,left_orth=current.left_orth*1.0001)
        with self.assertRaisesRegex(FloatingPointError,'left prefix 1'):
            compare(current,invalid,1)
        with self.assertRaisesRegex(FloatingPointError,'left outside economy'):
            drift._transfer({'left':torch.tensor([[.6,.6],[.4,.4]],dtype=torch.float64)},[(0,1),(1,2)],2,2,1e-13)

    def test_fp64_reference_uses_real_mother_and_runs_one_economy_svd(self):
        weight = torch.tensor([[2.125,1.,0.],[0.,2.,1.],[.375,0.,1.]],dtype=torch.float32)
        with self.assertRaisesRegex(ValueError,'CPU FP64'):
            drift.reference_snapshot(weight)
        saved = weight.clone()
        u, s, vh = torch.linalg.svd(weight,full_matrices=False)
        actual = drift.snapshot(weight,SimpleNamespace(),(u,s+.125,vh))
        with patch('torch.linalg.svd',wraps=torch.linalg.svd) as solver:
            reference, _ = drift.reference_snapshot(actual.matrix)
        [argument] = solver.call_args.args
        self.assertEqual(solver.call_count,1)
        self.assertEqual(solver.call_args.kwargs,{'full_matrices':False})
        self.assertEqual(argument.dtype,torch.float64)
        self.assertEqual(argument.device.type,'cpu')
        self.assertTrue(torch.equal(argument,saved.double()))
        self.assertTrue(torch.equal(weight,saved))
        self.assertIs(reference.matrix,actual.matrix)
        self.assertLess(reference.quality['svd_reconstruction_absolute_error'],1e-13)
        self.assertGreater(actual.quality['svd_reconstruction_absolute_error'],.2)
        rows = precision(actual,reference,(1,2,3))
        self.assertGreater(rows['prefix'][-1]['prefix_absolute_error'],.2)
        self.assertIsNone(rows['prefix'][-1]['cross_round_prefix_delta_error'])
        self.assertIsNone(rows['layers'][0]['actual_reconstruction_to_full_change'])

    def test_identical_decompositions_have_zero_precision_discrepancies(self):
        previous = make_snapshot(self.eye,[3,2,1],self.eye)
        current = make_snapshot(self.eye,[4,2,1],self.eye)
        rows = precision(current,current,(1,2,3),old_actual=previous,old_reference=previous)
        for row in rows['prefix']:
            for key in ('prefix_absolute_error','prefix_relative_error','prefix_error_to_reference_change',
                        'cross_round_prefix_delta_error','cross_round_prefix_delta_error_to_reference_change',
                        'singular_prefix_l2_error','singular_at_rank_error'):
                self.assertEqual(row[key],0.)
            self.assertEqual(row['left_prefix_overlap'],1.)
            self.assertEqual(row['right_prefix_overlap'],1.)
        self.assertTrue(all(r['left_transfer_difference']==r['right_transfer_difference']==0.
                            for r in rows['transfer']))

    def test_cross_round_precision_errors_can_cancel_or_accumulate(self):
        for old_bias,expected in ((.125,0.),(-.125,.25)):
            def actual(first,bias):
                matrix = torch.diag(torch.tensor([first,2.,1.],dtype=torch.float64))
                values = matrix.diagonal().clone()
                values[0] += bias
                return drift.snapshot(matrix,SimpleNamespace(),(self.eye,values,self.eye))
            old_actual = actual(3.,old_bias)
            now = actual(4.,.125)
            old_ref,_ = drift.reference_snapshot(old_actual.matrix)
            ref,_ = drift.reference_snapshot(now.matrix)
            result = precision(now,ref,(1,),old_actual=old_actual,old_reference=old_ref)
            [row] = result['prefix']
            self.assertEqual(row['prefix_absolute_error'],.125)
            self.assertEqual(row['prefix_relative_error'],.03125)
            self.assertEqual(row['prefix_error_to_reference_change'],.125)
            self.assertEqual(row['cross_round_prefix_delta_error'],expected)
            self.assertEqual(row['cross_round_prefix_delta_error_to_reference_change'],expected)
            [layer] = result['layers']
            self.assertEqual(layer['actual_reconstruction_to_full_change'],.125)
            self.assertEqual(layer['reference_reconstruction_to_full_change'],0.)

    def test_near_repeated_boundary_can_rotate_despite_small_reconstruction_error(self):
        singular = torch.tensor([2.+1e-8,2.,1.],dtype=torch.float64)
        mother = torch.diag(singular)
        swapped = self.eye[:,[1,0,2]].float()
        actual = drift.snapshot(mother,SimpleNamespace(),(swapped,singular.float(),swapped.T))
        reference,_ = drift.reference_snapshot(actual.matrix)
        [row] = precision(actual,reference,(1,))['prefix']
        self.assertLess(actual.quality['svd_reconstruction_absolute_error'],2e-8)
        self.assertAlmostEqual(row['prefix_absolute_error'],math.sqrt(8.),places=6)
        self.assertEqual(row['left_prefix_overlap'],0.)
        self.assertEqual(row['right_prefix_loss_dimensions'],1.)
        self.assertEqual(row['actual_gap'],0.)
        self.assertAlmostEqual(row['reference_gap'],1e-8,places=14)

    def test_common_rank_and_raw_diagnostics_in_rectangular_rank_deficient_cases(self):
        for transpose in (False,True):
            u = torch.eye(5,3,dtype=torch.float32)
            vh = torch.eye(3,dtype=torch.float32)
            if transpose:
                u,vh = vh.T,u.T
            actual = make_snapshot(u,[2.,1e-8,0.],vh,dtype=torch.float32)
            reference,_ = drift.reference_snapshot(actual.matrix)
            result = precision(actual,reference,(1,2,3),old_actual=actual,old_reference=reference)
            [layer] = result['layers']
            self.assertEqual(layer['actual_effective_rank'],1)
            self.assertEqual(layer['reference_effective_rank'],2)
            self.assertEqual(layer['comparable_effective_rank'],1)
            self.assertEqual(layer['reference_rank_at_common_threshold'],1)
            self.assertIsNone(result['prefix'][1]['reference_cross_round_left_prefix_overlap_comparable'])
            self.assertIsNone(result['prefix'][0]['cross_round_prefix_delta_error_to_reference_change'])
            self.assertTrue(all(r['actual_left_transfer']==r['reference_left_transfer'] for r in result['transfer']))
            capacities = {r:[] for r in (1,2,3)}
            b = drift.compare_layer(actual,actual,capacities)
            c = drift.compare_layer(actual,actual,capacities,comparable_ranks=(1,1))
            self.assertEqual(b,{k:v for k,v in c.items() if k!='comparable_transfer'})

        zero = make_snapshot(self.eye,[0,0,0],self.eye)
        ref,_ = drift.reference_snapshot(zero.matrix)
        result = precision(zero,ref,(1,),old_actual=zero,old_reference=ref)
        self.assertIsNone(result['layers'][0]['actual_reconstruction_to_full_change'])
        self.assertIsNone(result['prefix'][0]['prefix_relative_error'])
        self.assertIsNone(result['prefix'][0]['left_prefix_overlap'])

    def test_ordered_qr_rejects_dependent_valid_columns_only(self):
        dependent = self.eye[:,[0,0,2]]
        for left,right,side in ((dependent,self.eye,'left'),(self.eye,dependent.T,'right')):
            with self.assertRaisesRegex(FloatingPointError,f'{side} QR input has dependent'):
                make_snapshot(left,[2.,1.,0.],right)
            zero_tail = make_snapshot(left,[2.,0.,0.],right)
            self.assertEqual(zero_tail.effective_rank,1)
            self.assertEqual(zero_tail.quality[f'{side}_qr_min_valid_diagonal_relative'],1.)

    def test_reference_flag_requires_actual_drift(self):
        with self.assertRaisesRegex(ValueError,'requires multi_cnn_svd_drift_diagnostics'):
            config(multi_cnn_svd_drift_fp64_reference=1)
        args = config(multi_cnn_svd_drift_diagnostics=1,multi_cnn_svd_drift_fp64_reference=1)
        self.assertTrue(drift.reference_enabled(args))

    def test_boundary_swap_changes_prefix_much_more_than_actual_full_matrix(self):
        identity = torch.eye(2,dtype=torch.float64)
        flipped = identity.flip(1)
        left = make_snapshot(identity,[1.01,1.],identity)
        right = make_snapshot(flipped,[1.01,1.],flipped.T)
        rows = compare(left,right,1)
        full = rows['layers'][0]
        [prefix] = rows['prefix']
        self.assertAlmostEqual(full['full_absolute_change'],math.sqrt(2)*.01)
        self.assertAlmostEqual(prefix['prefix_absolute_change'],math.sqrt(2)*1.01)
        self.assertAlmostEqual(prefix['absolute_amplification'],101.)
        self.assertAlmostEqual(prefix['relative_amplification'],math.sqrt(1+1.01**2)/.01)
        self.assertEqual(prefix['left_prefix_overlap'],0.)
        self.assertEqual(prefix['right_prefix_overlap'],0.)
        self.assertEqual(prefix['left_prefix_loss_dimensions'],1.)
        self.assertEqual(prefix['prefix_cosine'],0.)
        self.assertAlmostEqual(prefix['gap'],.01)
        self.assertEqual(prefix['previous_gap'],prefix['gap'])
        self.assertEqual(prefix['spectral_value_change'],0.)
        self.assertAlmostEqual(prefix['spectral_direction_change'],prefix['prefix_absolute_change'])
        self.assertEqual([r['left_transfer'] for r in rows['transfer']],[0.,1.,1.,0.])
        self.assertEqual([r['right_transfer'] for r in rows['transfer']],[0.,1.,1.,0.])
        self.assertFalse(rows['energy'][-1]['client_retained'])

    def test_spectral_changes_and_cross_term(self):
        old = make_snapshot(self.eye,[3,2,1],self.eye)
        new = make_snapshot(self.eye,[4,3,1],self.eye)
        prefixes = compare(old,new,1,2,3)['prefix']
        self.assertAlmostEqual(prefixes[1]['spectral_value_change'],math.sqrt(2))
        self.assertEqual(prefixes[1]['spectral_direction_change'],0.)
        self.assertEqual(prefixes[1]['twice_value_direction_inner_product'],0.)
        self.assertAlmostEqual(prefixes[1]['prefix_cosine'],18/(5*math.sqrt(13)),places=13)
        turn = self.eye[:, [1,0,2]]
        [mixed] = compare(old,make_snapshot(turn,[5,2,1],turn.T),1)['prefix']
        self.assertEqual(mixed['spectral_value_change'],2.)
        self.assertAlmostEqual(mixed['spectral_direction_change'],math.sqrt(50))
        self.assertAlmostEqual(mixed['twice_value_direction_inner_product'],-20.)
        self.assertAlmostEqual(mixed['squared_change_identity_residual'],0.,places=13)

    def test_rectangular_outside_zero_spaces_and_partial_valid_band(self):
        old_u = self.eye[:, :2]
        new_u = self.eye[:, [2,1]]
        vh = torch.eye(2,dtype=torch.float64)
        for transpose in (False,True):
            def build(u, values):
                return make_snapshot(vh.T,values,u.T) if transpose else make_snapshot(u,values,vh)
            rows = compare(build(old_u,[2.,1.]),build(new_u,[2.,1.]),1)
            thin, complete = ('right','left') if transpose else ('left','right')
            first = rows['transfer'][0]
            self.assertEqual(first[f'{thin}_outside_economy'],1.)
            self.assertEqual(first[f'{complete}_outside_economy'],0.)
            self.assertEqual(first[f'{thin}_transfer'],0.)
            self.assertEqual(first[f'{complete}_transfer'],1.)
        old = make_snapshot(self.eye,[2.,1e-4,0.],self.eye,dtype=torch.float32)
        change = self.eye[:, [1,2,0]]
        new = make_snapshot(change,[2.,0.,0.],change.T,dtype=torch.float32)
        row = compare(old,new,3)['transfer'][0]
        self.assertEqual(row['previous_band_valid_rank'],2)
        self.assertEqual(row['current_band_valid_rank'],1)
        self.assertAlmostEqual(row['left_transfer'],1/3)
        self.assertAlmostEqual(row['left_current_zero_space'],1/3)
        self.assertAlmostEqual(row['previous_invalid_fraction'],1/3)
        self.assertEqual(row['left_outside_economy'],0.)
        zero_rows = compare(old,new,1,2)
        self.assertIsNone(zero_rows['prefix'][1]['left_prefix_overlap'])
        self.assertIsNone(zero_rows['transfer'][-1]['left_transfer'])

    def test_small_change_guards_and_snapshot_independence(self):
        u = torch.eye(2,dtype=torch.float32)
        s = torch.tensor([1.,.25])
        weight = torch.diag(s)
        before = drift.snapshot(weight,SimpleNamespace(),(u,s,u.T))
        s[1] += torch.finfo(torch.float32).eps
        weight[1,1] = s[1]
        after = drift.snapshot(weight,SimpleNamespace(),(u,s,u.T))
        u.zero_()
        s.zero_()
        weight.zero_()
        self.assertEqual(before.singular.tolist(),[1.,.25])
        self.assertTrue(torch.equal(before.u,torch.eye(2,dtype=torch.float64)))
        rows = compare(before,after,2)
        self.assertGreater(rows['layers'][0]['full_absolute_change'],0.)
        self.assertIsNone(rows['prefix'][0]['absolute_amplification'])
        self.assertIsNone(rows['prefix'][0]['relative_amplification'])
        zeros = make_snapshot(self.eye,[0,0,0],self.eye)
        self.assertIsNone(compare(zeros,zeros,1)['layers'][0]['full_relative_change'])

    def test_duplicate_actual_ranks_and_warmup_source_mode(self):
        current = make_snapshot(self.eye,[3,2,1],self.eye)
        mapping = {1:[dict(capacity_level=2,rank_rate=.25),dict(capacity_level=3,rank_rate=.15)],
                   2:[dict(capacity_level=1,rank_rate=.9)]}
        rows = drift.compare_layer(current,current,mapping)
        self.assertEqual(len(rows['prefix']),2)
        self.assertEqual(rows['prefix'][0]['capacity_levels'],mapping[1])
        self.assertEqual(len(rows['transfer']),9)
        for warmup in (50,70):
            args = warmup_config(multi_cnn_local_warmup_rounds=warmup, multi_cnn_svd_drift_diagnostics=1)
            first = drift.round_context(args,0,'previous_tail_fill')
            self.assertIsNone(first['previous_download_round'])
            self.assertIsNone(first['source_local_mode'])
            cut = drift.round_context(args,warmup,'previous_tail_fill')
            self.assertEqual(cut['download_round'],warmup+1)
            self.assertEqual(cut['source_completed_train_count'],warmup)
            self.assertEqual(cut['source_local_mode'],'full')
            self.assertEqual(cut['current_local_mode'],'staged_weighted_frozen')
            following = drift.round_context(args,warmup+1,'previous_tail_fill')
            self.assertEqual(following['source_local_mode'],'staged_weighted_frozen')
        with self.assertRaisesRegex(ValueError,'SVD drift requires'):
            config(multi_cnn_svd_drift_diagnostics=1, multi_svd_aggregation='full_avg')
