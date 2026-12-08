"""Independent numerical checks for the K1 CNN tail aggregation modes."""
from pathlib import Path
import shlex
import tempfile
from types import SimpleNamespace
import unittest

import torch

from test_single_avg_proto import options
from flcore.trainmodel.models import Decom_LINEAR, Hyper_CNN_512
from utils import multi_protected_tail as tail


def diagonal(values):
    return torch.diag(torch.tensor(values, dtype=torch.float64))


def diagonal_population(values, ranks):
    uploads = {cid: diagonal(row) for cid, row in enumerate(values)}
    entries = [dict(client_id=cid, rank=r, U=torch.eye(len(values[0]), dtype=torch.float64)[:, :r],
                    V=uploads[cid][:r, :]) for cid, r in enumerate(ranks)]
    return entries, uploads


def recover(slots, rank):
    u, s, vh = slots
    return (u[:, :rank]*s[:rank])@vh[:rank]


class ProtectedTailTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_unequal_weights_shared_and_sequential_keep_large_tails_after_prefix(self):
        entries, uploads = diagonal_population([(5, 0, 0, 0), (5, 12, 0, 0), (5, 18, 20, 0)], [1, 2, 3])
        samples = {0: 8, 1: 1, 2: 1}
        average = (8*uploads[0]+uploads[1]+uploads[2])/10
        reference = diagonal([5, 0, 0, 0])
        shared, rows = tail.protected_slots(average, entries, samples, tail.SHARED)
        torch.testing.assert_close(recover(shared, 1), reference)
        torch.testing.assert_close(recover(shared, 2), diagonal([5, 0, 20, 0]))
        torch.testing.assert_close(recover(shared, 3), diagonal([5, 15, 20, 0]))
        torch.testing.assert_close(shared[1], torch.tensor([5., 20., 15.], dtype=torch.float64))
        self.assertEqual([r['contributor_count'] for r in rows[1]['partition_contributors']], [3, 2, 1])

        reads = []
        def read(cid):
            reads.append(cid)
            return uploads[cid]

        staged, rows = tail.protected_slots(average, entries, samples, tail.SEQUENTIAL, read)
        self.assertCountEqual(reads, uploads.keys())
        torch.testing.assert_close(recover(staged, 1), reference)
        torch.testing.assert_close(recover(staged, 2), diagonal([5, 15, 0, 0]))
        torch.testing.assert_close(recover(staged, 3), diagonal([5, 15, 20, 0]))
        self.assertEqual([row['contributor_count'] for row in rows], [3, 2, 1])

    def test_rank_shortfall_is_padded_in_place_and_not_included_in_projector(self):
        entries = [dict(client_id=i, rank=r) for i, r in enumerate((1, 3, 4))]
        uploads = {0: diagonal([6, 0, 0, 0, 0]), 1: diagonal([6, 2, 0, -9, 0]),
                   2: diagonal([6, 2, 0, 3, 0])}
        samples = {0: 9, 1: 1, 2: 3}
        mean = (9*uploads[0]+uploads[1]+3*uploads[2])/13
        slots, rows = tail.protected_slots(mean, entries, samples, tail.SEQUENTIAL, uploads.__getitem__)
        self.assertEqual([(r['segment_end'], r['effective_rank'], r['missing_slots']) for r in rows],
                         [(1, 1, 0), (3, 1, 1), (4, 1, 0)])
        torch.testing.assert_close(recover(slots, 3), diagonal([6, 2, 0, 0, 0]))
        torch.testing.assert_close(recover(slots, 4), diagonal([6, 2, 0, 3, 0]))

        entries, uploads = diagonal_population([(5, 0, 0), (5, 0, 0)], [1, 3])
        slots, rows = tail.protected_slots(uploads[0], entries, {0: 7, 1: 2}, tail.SHARED)
        self.assertEqual(rows[-1]['missing_slots'], 2)
        torch.testing.assert_close(recover(slots, 3), uploads[0])

    def test_projection_removes_cross_terms_on_both_sides(self):
        average = diagonal([10, 1, .5])
        mixed = torch.tensor([[0., 60., 0.], [50., 3., 0.], [0., 0., 2.]], dtype=torch.float64)
        entries = [dict(client_id=0, rank=1), dict(client_id=1, rank=3)]
        slots, rows = tail.protected_slots(average, entries, {0: 7, 1: 1}, tail.SEQUENTIAL,
                                           {0: average, 1: mixed}.__getitem__)
        torch.testing.assert_close(recover(slots, 3), diagonal([10, 3, 2]))
        self.assertEqual(rows[-1]['effective_rank'], 2)

    def test_fp32_upload_noise_does_not_fill_either_protected_tail(self):
        u = torch.nn.functional.normalize(torch.tensor([.31, .73, -.29, .26], dtype=torch.float32), dim=0)
        v = torch.nn.functional.normalize(torch.tensor([.27, .18, .57, -.32], dtype=torch.float32), dim=0)
        entries = []
        for cid, rank in enumerate((1, 2, 4)):
            left, right = u.new_zeros((4, rank)), v.new_zeros((rank, 4))
            left[:, 0], right[0, :] = u, v
            entries.append(dict(client_id=cid, rank=rank, U=left, V=right))
        uploads = {e['client_id']: e['U'] @ e['V'] for e in entries}
        samples = {0: 8, 1: 2, 2: 2}
        # A high-precision mother does not undo rounding already present in the uploads.
        average = uploads[0].double()
        for mode in tail.PROTECTED:
            with self.subTest(mode=mode):
                slots, rows = tail.protected_slots(average, entries, samples, mode, uploads.__getitem__)
                self.assertTrue(torch.equal(slots[1][1:], torch.zeros_like(slots[1][1:])))
                self.assertEqual(sum(row['missing_slots'] for row in rows[1:]), 3)
                self.assertTrue(all(row['effective_rank'] == row['numerical_rank'] == 0 for row in rows[1:]))
                self.assertTrue(all(row['rank_upload_epsilon'] == torch.finfo(torch.float32).eps for row in rows[1:]))

    def test_sequential_fp32_noise_does_not_block_a_later_real_direction(self):
        u = torch.nn.functional.normalize(torch.tensor([.31, .73], dtype=torch.float32), dim=0)
        v = torch.nn.functional.normalize(torch.tensor([.27, .18], dtype=torch.float32), dim=0)
        u_perp, v_perp = torch.stack((-u[1], u[0])), torch.stack((-v[1], v[0]))
        common, signal = torch.zeros((4, 4), dtype=torch.float32), torch.zeros((4, 4), dtype=torch.float32)
        common[:2, :2] = torch.outer(u, v)
        signal[:2, :2] = .5*torch.outer(u_perp, v_perp)
        # The first subgroup cancels the real direction. The last subgroup keeps the positive term.
        uploads = {0: common, 1: common-signal, 2: common+signal}
        entries = [dict(client_id=i, rank=r) for i, r in enumerate((1, 2, 4))]
        samples = {0: 8, 1: 2, 2: 2}
        average = sum(uploads[i]*n for i, n in samples.items())/sum(samples.values())
        slots, rows = tail.protected_slots(average, entries, samples, tail.SEQUENTIAL, uploads.__getitem__)
        self.assertEqual([(row['effective_rank'], row['missing_slots']) for row in rows[1:]], [(0, 1), (1, 1)])
        torch.testing.assert_close(slots[1][1:], torch.tensor([0., .5, 0.]))
        torch.testing.assert_close(recover(slots, 4)-recover(slots, 1), signal)

    def test_real_double_precision_tail_survives_its_own_threshold(self):
        entries, uploads = diagonal_population([(1, 0), (1, 1e-8)], [1, 2])
        samples = {0: 1, 1: 1}
        average = (uploads[0]+uploads[1])/2
        for mode in tail.PROTECTED:
            with self.subTest(mode=mode):
                slots, rows = tail.protected_slots(average, entries, samples, mode, uploads.__getitem__)
                self.assertEqual(rows[-1]['effective_rank'], 1)
                self.assertEqual(rows[-1]['rank_upload_epsilon'], torch.finfo(torch.float64).eps)
                torch.testing.assert_close(slots[1][1], torch.tensor(1e-8, dtype=torch.float64), atol=1e-15, rtol=0)

    def test_formal_fc1_width_keeps_all_orthogonal_fp32_tail_directions(self):
        left = torch.eye(2000, 200, dtype=torch.float32)
        strength = torch.cat((left.new_ones(120), left.new_full((80,), .001)))
        right = strength[:, None]*torch.eye(200, 800, dtype=torch.float32)
        entries = [dict(client_id=i, rank=r, U=left[:, :r], V=right[:r]) for i, r in enumerate((120, 200))]
        uploads = {e['client_id']: e['U']@e['V'] for e in entries}
        average = (uploads[0]+uploads[1])/2
        tail_inputs = torch.eye(800, dtype=torch.float32)[120:200]
        for mode in tail.PROTECTED:
            with self.subTest(mode=mode):
                slots, rows = tail.protected_slots(average, entries, {0: 1, 1: 1}, mode, uploads.__getitem__)
                self.assertEqual(rows[-1]['effective_rank'], 80)
                self.assertEqual(rows[-1]['missing_slots'], 0)
                torch.testing.assert_close(slots[1], strength)
                dense_fc1 = torch.nn.Linear(800, 2000, bias=False)
                fc1 = Decom_LINEAR(dense_fc1, .25, svd_provider=lambda _: slots)
                fc1(tail_inputs)[:, 120:200].square().sum().backward()
                self.assertTrue((fc1.weight_u.grad[:, 120:].norm(dim=0) > 0).all())
                self.assertTrue((fc1.weight_v.grad[120:].norm(dim=1) > 0).all())

    def test_previous_fill_actual_download_and_uniform_fallback(self):
        ranks = {0: 1, 1: 2, 2: 3}
        samples = {0: 8, 1: 3, 2: 2}
        # Include a non-axis-aligned basis and a fourth component excluded by r_max.
        actual = torch.linalg.svd(torch.tensor([[9., 2., 0., 0.], [0., 4., 1., 0.],
                                                [0., 0., 3., 1.], [0., 0., 0., 2.]],
                                               dtype=torch.float64), full_matrices=False)
        uploads = {cid: recover(actual, r)+diagonal([float(cid), 2., 0., 0.]) for cid, r in ranks.items()}
        total = sum(samples.values())
        average = sum(samples[cid]*uploads[cid] for cid in ranks)/total
        expected = sum(samples[cid]*(uploads[cid]+recover(actual, 3)-recover(actual, r))
                       for cid, r in ranks.items())/total
        actual_result, rows = tail.previous_fill(average, actual, ranks, samples)
        torch.testing.assert_close(actual_result, expected)
        self.assertEqual([row['fill_sample_mass'] for row in rows], [0., 8/13, 11/13])

        uniform = {i: 2 for i in ranks}
        self.assertIs(tail.previous_fill(average, actual, uniform, samples)[0], average)
        for mode in tail.PROTECTED:
            entries = [dict(client_id=cid, rank=2) for cid in ranks]
            self.assertEqual(tail.protected_slots(average, entries, samples, mode), (None, []))

    def test_artifact_reload_produces_same_low_rank_prediction(self):
        dense = Hyper_CNN_512(n_kernels=2, hidden_width=8, num_classes=100, ratio_LR=1.)
        slots = {}
        for name in ('conv2', 'fc1', 'fc2'):
            layer = dense.get_submodule(name)
            matrix = tail.weight_matrix(layer.weight.detach(), layer)
            u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
            slots[name] = (u, s.flip(0), vh)
            self.assertGreater(float(slots[name][1][-1]), float(slots[name][1][0]))
        server = SimpleNamespace(initial_hash='test-model', tail_ordered=dict(
            method=tail.SHARED, source_completed_train_count=1, layers=slots))
        with tempfile.TemporaryDirectory() as temp:
            pointer = tail.save_ordered(server, Path(temp))
            saved = torch.load(Path(temp)/pointer['ordered_download_artifact'], weights_only=True)
            self.assertEqual(saved['source_completed_train_count'], 1)
            x = torch.randn(2, 3, 32, 32)
            import copy
            a, b = copy.deepcopy(dense), copy.deepcopy(dense)
            a.decom_larger_model(.5, svd_providers={name: lambda _, key=name: slots[key] for name in slots})
            b.decom_larger_model(.5, svd_providers={name: lambda _, key=name: saved['layers'][key] for name in slots})
            with torch.no_grad():
                self.assertTrue(torch.equal(a(x), b(x)))

    def test_validation_rejects_other_spectral_modifiers(self):
        for mode in tail.MODES:
            base = dict(multi_svd_aggregation=mode, multi_proto_mode='none', multi_proto_lambda=0.)
            options(**base)
            with self.assertRaisesRegex(ValueError, 'requires|needs|cannot be combined'):
                options(**base, multi_svd_spectral_mode='all_tail')
            with self.assertRaisesRegex(ValueError, 'requires|needs|cannot be combined'):
                options(**base, multi_fc1_tail_scale_strength=1.)

    def test_six_formal_commands(self):
        path = Path(__file__).resolve().parents[1]/'system/cnn_protected_tail_commands.sh'
        commands = [shlex.split(line.strip()[1:-1]) for line in path.read_text().splitlines()
                    if line.lstrip().startswith('"')]
        self.assertEqual(len(commands), 6)
        for row, command in enumerate(commands):
            def value(flag):
                return command[command.index(flag)+1]

            self.assertEqual(command[3:5], ['-did', str(row)])
            self.assertEqual(value('--multi_svd_aggregation'), tail.MODES[row//2])
            self.assertEqual(value('--multi_fc1_local_mode'), 'staged_weighted_frozen' if row%2 else 'full')
            if row%2:
                self.assertEqual(value('--multi_cnn_schedule_layers'), 'all_factorized')
            else:
                self.assertNotIn('--multi_cnn_schedule_layers', command)
            for flag, expected in {
                '-gr':'99', '-nc':'20', '-ls':'5', '-lbs':'16', '--cnn_hidden_width':'2000', '-lr':'0.005',
                '--data-subdir':'pat_20', '--multi_svd_factorized_layers':'conv2,fc1,fc2',
                '--multi_svd_ratios':'0.90,0.37,0.35,0.25,0.15', '--multi_svd_init_rank_rate':'0.90',
                '--multi_train_shuffle_mode':'legacy_global', '--multi_svd_spectral_mode':'none',
                '--multi_fc1_tail_scale_strength':'0', '--multi_clip_mse_lambda':'1.0',
                '-regular_lamda':'0.001', '--local_grad_clip':'10',
            }.items():
                self.assertEqual(value(flag), expected)
            self.assertTrue(value('--multi_clip_text_cache').endswith('Cifar100_FineLabels_ViT-B-32_a_photo_of_OBJ.pt'))
        for flag in ('-sfn', '--run_log_dir', '--h5_result_root', '--final-model-root', '-exp_name'):
            self.assertEqual(len({cmd[cmd.index(flag)+1] for cmd in commands}), 6)


if __name__ == '__main__':
    unittest.main()
