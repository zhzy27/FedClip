"""Independent small-matrix tests for the same-upload P/F/M protocol."""
import math
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from flcore.trainmodel.models import FactorizedConv, FactorizedLinear
from utils import multi_aggregation_direction as pair
from utils import multi_rank_partition as partition
from utils.matrix_tail_compensation import matrix_weight, weight_matrix
from test_single_avg_proto import options


class DirectionTests(unittest.TestCase):
    def test_scope_and_round_selection(self):
        args = dict(multi_svd_aggregation=pair.MATCH, multi_proto_mode='none', multi_proto_lambda=0.,
                    multi_agg_pair_diagnostics=1, multi_agg_pair_eval_rounds='1,2', global_rounds=1)
        self.assertEqual(options(**args).multi_agg_pair_effective_rounds, [1, 2])
        for key, value in (('join_ratio', .5), ('multi_svd_factorized_layers', 'fc1'),
                           ('multi_fc1_local_mode', 'staged_weighted_frozen'),
                           ('multi_svd_spectral_mode', 'all_tail'), ('multi_agg_pair_diagnostics', 0),
                           ('multi_agg_pair_eval_rounds', '2,2')):
            with self.subTest(key=key), self.assertRaises(ValueError):
                options(**dict(args, **{key: value}))

    def test_degenerate_and_expanding_matches(self):
        for p, f, alpha, state in (
            (0., 0., 0., 'both_zero'), (1., 0., 0., 'zero_fill'),
            (0., .2, None, 'zero_partition_nonzero_fill'),
            (1e-30, 1., None, 'partition_below_numerical_floor'),
            (float('inf'), 1., None, 'nonfinite'), (.5, 1., 2., 'matched'),
        ):
            self.assertEqual(pair.norm_match(p, f, 1e-14), (alpha, state))
        # A heavily weighted segment can nearly cancel a lightly weighted segment in P.
        p, f = torch.tensor([-.01, 0.]), torch.tensor([.4, 0.])
        alpha, _ = pair.norm_match(float(p.norm()), float(f.norm()), 0.)
        self.assertGreater(alpha, 1.)
        stats = pair.compare_vectors(*pair.vector_terms(p.double(), f.double()),
                                      float((alpha*p.double()-f.double()).square().sum()))
        self.assertAlmostEqual(stats['matched_difference_relative']**2, 2-2*stats['cosine'], places=6)

    @torch.no_grad()
    def test_explicit_p_f_m_for_all_three_shapes(self):
        for uniform, step in ((False, .07), (False, 0.), (True, .07)):
            with self.subTest(uniform=uniform, step=step):
                self.verify_aggregation(uniform, step)

    def verify_aggregation(self, uniform, step):
        gen = torch.Generator().manual_seed(123)
        rand = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float64)
        mother = torch.nn.Module()
        mother.conv2 = torch.nn.Conv2d(2, 3, 3).double()
        mother.fc1 = torch.nn.Linear(7, 9).double()
        mother.fc2 = torch.nn.Linear(9, 5).double()
        mother.fc3 = torch.nn.Linear(5, 3).double()
        names = {id(p): n for n,p in mother.named_parameters()}
        ids = [2, 0, 3, 1]
        samples = [2, 11, 7, 4]
        ranks = [4, 4, 4, 4] if uniform else [2, 2, 3, 4]
        total = sum(samples)
        clients = [NS(id=i, train_samples=n, upload_round=0, download_round=0,
                      model_set=[torch.nn.Module()], full_uploads=[{
                          k: rand(*v.shape) for k,v in mother.named_parameters()}]) for i,n in enumerate(samples)]
        for c in clients:
            c.full_upload_parameters = lambda column, device, c=c: c.full_uploads[column]
        snapshot = pair.Download(NS(loop_round=0))
        expected_p, expected_f, baseline = {}, {}, {}
        for name in pair.LAYERS:
            layer = mother.get_submodule(name)
            key = names[id(layer.weight)]
            initial = weight_matrix(layer.weight, layer)
            rows, cols = initial.shape
            U, _ = torch.linalg.qr(rand(rows, min(rows, cols)))
            V, _ = torch.linalg.qr(rand(cols, min(rows, cols)))
            s = torch.arange(min(rows, cols), 0., -1., dtype=torch.float64)
            layer.weight.copy_(matrix_weight((U*s) @ V.T, layer))
            snapshot.triplets[name] = pair.take_triplet(max(ranks), U, s, V.T)
            B = (U[:, :max(ranks)]*s[:max(ranks)]) @ V.T[:max(ranks)]
            baseline[name] = B
            self.assertGreater(float((weight_matrix(layer.weight, layer)-B).norm()), .5)
            expected_p[name] = torch.zeros_like(B)
            expected_f[name] = torch.zeros_like(B)
            for c, r in zip(clients, ranks):
                if name == 'conv2':
                    local = FactorizedConv(2, 3, r/min(rows,cols), bias=True).double()
                    u, v = local.conv_u, local.conv_v
                else:
                    local = FactorizedLinear(cols, rows, (r-.01)/min(rows,cols)).double()
                    u, v = local.weight_u, local.weight_v
                self.assertEqual(local.rank, r)
                left, right = U[:, :r]*s[:r].sqrt(), s[:r, None].sqrt()*V.T[:r]
                snapshot.factors[name][c.id] = (left, right)
                u.copy_(left+step*rand(*left.shape))
                v.copy_(right+step*rand(*right.shape))
                setattr(c.model_set[0], name, local)
                upload = u @ v
                c.full_uploads[0][key] = matrix_weight(upload, layer)
                expected_f[name].add_((upload + B - left @ right) * (samples[c.id]/total))
                for k in range(r):
                    # Sum individual slots, without calling either production block kernel.
                    mass = sum(n for n, rank in zip(samples, ranks) if rank > k)
                    expected_p[name].add_(torch.outer(u[:,k], v[k])*(samples[c.id]/mass))
        old = {k:p.clone() for k,p in mother.named_parameters()}
        explicit_avg = {k: sum(c.full_uploads[0][k]*c.train_samples/total for c in clients) for k in old}
        server = NS(loop_round=0, args=NS(multi_svd_aggregation=pair.MATCH, multi_clip_mse_lambda=0.),
                    global_model_set=[mother], selected_clients=[clients[i] for i in ids], K=1,
                    groups=[list(range(4))], clients=clients, num_clients=4, device='cpu', pair_download=snapshot,
                    data_manifest={'files':[dict(client_id=i, split='train',count=n) for i,n in enumerate(samples)]},
                    aggregation_records=[{}])
        for name in pair.LAYERS:
            actual = pair.add_layer(server, snapshot, explicit_avg, names, ids, dict(enumerate(samples)), name, None, {})
            torch.testing.assert_close(actual['p'], expected_p[name], atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(actual['f'], expected_f[name], atol=1e-12, rtol=1e-12)
            if not step:
                torch.testing.assert_close(actual['f'], baseline[name], atol=1e-12, rtol=1e-12)
        if not step:
            return  # Near-zero denominator behavior is checked separately with explicit norms.
        # Read the actual candidates with no in-place server writes.
        with patch.object(partition, 'aggregate', side_effect=lambda s, **kw: kw):
            candidates = pair.aggregate(server)
        self.assertIsNone(server.pair_download)
        for k,p in mother.named_parameters():
            self.assertTrue(torch.equal(old[k], p))
        norm_p = math.sqrt(sum(float((expected_p[n]-baseline[n]).square().sum()) for n in pair.LAYERS))
        norm_f = math.sqrt(sum(float((expected_f[n]-baseline[n]).square().sum()) for n in pair.LAYERS))
        actual_alpha = server.aggregation_records[0]['norm_match_alpha']
        if uniform:
            self.assertEqual(actual_alpha, 1.)
        elif step:
            self.assertAlmostEqual(actual_alpha, norm_f/norm_p, places=10)
        for name in pair.LAYERS:
            key = names[id(mother.get_submodule(name).weight)]
            actual, _ = candidates['prepared'][name]
            exp = baseline[name] + actual_alpha*(expected_p[name]-baseline[name])
            torch.testing.assert_close(actual, exp, atol=1e-12, rtol=1e-12)
            if uniform:
                average = weight_matrix(candidates['average'][0][key], mother.get_submodule(name))
                self.assertTrue(torch.equal(actual, average))
        for k in ('conv2.bias', 'fc1.bias', 'fc3.weight', 'fc3.bias'):
            expected = sum(c.full_uploads[0][k]*c.train_samples/total for c in clients)
            torch.testing.assert_close(candidates['average'][0][k], expected, atol=1e-12, rtol=1e-12)
