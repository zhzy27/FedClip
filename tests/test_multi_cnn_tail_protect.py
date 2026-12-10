from pathlib import Path
import shlex
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from flcore.clients.clientMultiGroupProj import clientMultiGroupProj
from flcore.trainmodel.models import Hyper_CNN_512
from test_multi_cnn_prefix_eval import config
from utils import multi_cnn_prefix_eval as prefix_eval, multi_cnn_tail_protect as protect, multi_fc1_rank as fc1
from utils.multi_group_proto import Features


class CNNTailProtectionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_margin_targets_batch_mean_ties_and_prefix_detach(self):
        labels = torch.tensor([0, 1, 0, 2])
        prefix = torch.tensor([[1., 0, -1], [0, 3, -1], [-1, 0, -2], [0, -1, 0]], requires_grad=True)
        full = torch.tensor([[-2., 0, -1], [0, .5, -1], [-2, 0, -1], [0, -1, -1]], requires_grad=True)
        zero, correct, count = protect.margin_loss(prefix, full, labels, 0.)
        self.assertEqual((correct.item(), count.item(), zero.item()), (2, 1, .5))
        positive, _, count = protect.margin_loss(prefix, full, labels, 1.5)
        self.assertEqual((count.item(), positive.item()), (2, 1.))
        zero.backward()
        self.assertIsNone(prefix.grad)
        torch.testing.assert_close(full.grad, torch.tensor([[-.25, .25, 0.], [0., 0., 0.],
                                                           [0., 0., 0.], [0., 0., 0.]]))

    def test_formal_stage_gate_and_no_trigger_skips_extra_backward(self):
        args = config(multi_cnn_tail_protect_lambda=.1, multi_cnn_schedule_layers='all_factorized',
                      multi_fc1_local_mode='staged_weighted')
        for capacity in (.90, .37, .15):
            with self.subTest(capacity=capacity):
                model = Hyper_CNN_512(num_classes=100, hidden_width=2000, ratio_LR=capacity)
                client = SimpleNamespace(args=args, rank_rate=capacity, local_epochs=5)
                schedule = fc1.JointSchedule(client, model, 141, torch.optim.SGD(model.parameters(), lr=.005))
                guard = protect.TailProtection(client, model, schedule)
                self.assertEqual([i+1 for i in range(705) if guard.active(i)],
                                 list(range(291, 706)) if capacity == .90 else [])
                if capacity == .90:
                    self.assertEqual(guard.ranks, dict(conv2=30, fc1=296, fc2=189))
        model = Hyper_CNN_512(num_classes=100, hidden_width=16, ratio_LR=.90)
        client = SimpleNamespace(args=args, rank_rate=.90, local_epochs=5)
        schedule = fc1.JointSchedule(client, model, 8, torch.optim.SGD(model.parameters(), lr=.005))
        guard = protect.TailProtection(client, model, schedule)
        logits = torch.tensor([[1., 0.]], requires_grad=True)
        with patch('torch.autograd.grad', side_effect=AssertionError('Untriggered batch must skip tail gradients')):
            self.assertIsNone(guard.gradients(logits.detach(), logits, torch.tensor([0])))
        fields = guard.fields()
        self.assertEqual(fields['tail_protect_prefix_correct'], 1)
        self.assertEqual(fields['tail_protect_triggers'], 0)
        self.assertEqual(fields['weighted_tail_protect_loss'], 0.)

    def test_only_tail_gradients_change_before_clipping(self):
        torch.manual_seed(5)
        model = Hyper_CNN_512(num_classes=100, hidden_width=32, ratio_LR=.90)
        args = config(multi_cnn_tail_protect_lambda=.1, multi_cnn_schedule_layers='all_factorized',
                      multi_fc1_local_mode='staged_weighted')
        client = SimpleNamespace(args=args, local_epochs=5, rank_rate=.90)
        schedule = fc1.JointSchedule(client, model, 8, torch.optim.SGD(model.parameters(), lr=.005))
        guard = protect.TailProtection(client, model, schedule)
        x, labels = torch.randn(2, 3, 32, 32), torch.tensor([0, 0])
        prefix = guard.prefix_forward(x)
        self.assertFalse(prefix.requires_grad)
        self.assertFalse(any(hasattr(l, '_fc1_training_prefix') for l in guard.layers.values()))
        with Features(model, 'base_output') as capture:
            full = model(x)
            ordinary = F.cross_entropy(full, labels) + .001*model.frobenius_decay() + capture.get().square().mean()
        # Force a violated margin while keeping the real full CNN backward graph.
        prefix = torch.zeros_like(prefix)
        prefix[:, 0] = 1.
        adjusted = full + F.one_hot(torch.ones_like(labels), 100)*(full[:, :1].detach()-full[:, 1:2].detach()+1.)
        raw, _, _ = protect.margin_loss(prefix, adjusted, labels, 0.)
        params = list(model.parameters())
        ordinary_grads = torch.autograd.grad(ordinary, params, retain_graph=True)
        penalty_grads = torch.autograd.grad(raw, params, retain_graph=True)
        head_index = next(i for i, p in enumerate(params) if p is model.fc3.weight)
        self.assertTrue(penalty_grads[head_index].count_nonzero())
        extra = guard.gradients(prefix, adjusted, labels)
        self.assertTrue(all(p.grad is None for p in params))
        ordinary.backward()
        guard.add_gradients(extra)
        selectors = {id(p): s for p, s in zip(guard.factors, guard.slices)}
        for p, base, penalty in zip(params, ordinary_grads, penalty_grads):
            expected = base.clone()
            if id(p) in selectors:
                selection = selectors[id(p)]
                self.assertTrue(penalty[selection].count_nonzero())
                expected[selection].add_(penalty[selection], alpha=.1)
            self.assertTrue(torch.equal(p.grad, expected))

    def test_nonzero_flip_counts_are_paired_on_the_same_examples(self):
        args = config(multi_cnn_prefix_eval_rounds='1', multi_cnn_prefix_eval_client_ids='0')
        model = Hyper_CNN_512(num_classes=100, hidden_width=16, ratio_LR=.90)
        client = clientMultiGroupProj.__new__(clientMultiGroupProj)
        client.model_set, client.device, client.args = [model], 'cpu', args
        client.id, client.test_samples = 0, 4
        client.load_test_data = lambda: [(torch.arange(start, start+2), torch.arange(start, start+2)) for start in (0, 2)]
        full, prefix = torch.tensor([0, 2, 2, 2]), torch.tensor([1, 1, 2, 3])

        def forward(indices):
            predictions = prefix if hasattr(model.fc1, '_fc1_training_prefix') else full
            return F.one_hot(predictions[indices], 100).float()

        server = SimpleNamespace(args=args, loop_round=0, clients=[client], cnn_prefix_evaluations=[])
        with patch.object(model, 'forward', side_effect=forward):
            [primary] = prefix_eval.observe_endpoints(server, 'pre', True)
        complete, truncated = server.cnn_prefix_evaluations
        self.assertEqual((primary['correct'], complete['correct'], truncated['correct']), (2, 2, 3))
        self.assertEqual((truncated['prefix_correct_full_wrong'], truncated['prefix_wrong_full_correct']), (2, 1))
        self.assertNotIn('prefix_pair', primary)

    def test_validation_and_single_formal_command(self):
        for option in ('multi_cnn_tail_protect_lambda', 'multi_cnn_tail_protect_margin'):
            for value in (-1, float('nan'), float('inf')):
                with self.assertRaisesRegex(ValueError, 'finite and nonnegative'):
                    config(**{option: value})
        with self.assertRaisesRegex(ValueError, 'all three layers scheduled by staged_weighted'):
            config(multi_cnn_tail_protect_lambda=.1)
        root = Path(__file__).resolve().parents[1]/'system'

        def commands(filename):
            return [shlex.split(line.strip()[1:-1]) for line in (root/filename).read_text().splitlines()
                    if line.lstrip().startswith('"')]

        prior = commands('cnn_tail_fill_prefix_commands.sh')[2]
        [new] = commands('cnn_tail_fill_protect_commands.sh')
        self.assertEqual(new[-4:], ['--multi_cnn_tail_protect_lambda', '0.1', '--multi_cnn_tail_protect_margin', '0'])
        for flag in ('-exp_name', '-sfn', '--run_log_dir', '--h5_result_root', '--final-model-root'):
            i = prior.index(flag)+1
            self.assertNotEqual(prior[i], new[i])
            prior[i] = new[i]
        self.assertEqual(new[:-4], prior)
