import copy
from pathlib import Path
import shlex
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from flcore.trainmodel.models import Hyper_CNN_512
from test_multi_cnn_prefix_eval import config
from utils import multi_fc1_rank as fc1
from utils.multi_group_proto import Features


class CNNFullForwardTests(unittest.TestCase):
    def test_full_forward_and_tail_gradient_mask(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(5)
            model = Hyper_CNN_512(num_classes=100, hidden_width=64, ratio_LR=.90)
            inputs = torch.randn(4, 3, 32, 32)
            labels = torch.tensor([0, 1, 3, 7])
            targets = torch.randn(4, 512)
        optimizer = torch.optim.SGD(model.parameters(), lr=.005)
        args = config(multi_cnn_schedule_layers='all_factorized', multi_fc1_local_mode=fc1.FULL_FORWARD)
        client = SimpleNamespace(args=args, local_epochs=5, rank_rate=.90)
        schedule = fc1.JointSchedule(client, model, 141, optimizer)
        factor_parameters = dict(conv2=('conv2.conv_u', 'conv2.conv_v'),
                                 fc1=('fc1.weight_u', 'fc1.weight_v'),
                                 fc2=('fc2.weight_u', 'fc2.weight_v'))

        def objective(net):
            with Features(net, 'base_output') as captured:
                logits = net(inputs)
                features = captured.get()
            return logits, features, F.cross_entropy(logits, labels), .001 * net.frobenius_decay(), F.mse_loss(features, targets)

        previously_opened = dict.fromkeys(factor_parameters, 0)
        for stage in schedule.stages[:2]:
            with self.subTest(trainable=stage['trainable_prefix_ranks']):
                reference = copy.deepcopy(model)
                unmasked = objective(reference)
                sum(unmasked[2:]).backward()
                optimizer.zero_grad()
                step = stage['first_step'] - 1
                with schedule.batch(step):
                    actual = objective(model)
                for got, want in zip(actual, unmasked):
                    self.assertTrue(torch.equal(got, want))
                sum(actual[2:]).backward()
                schedule.mask_unopened_gradients(step)

                tails = {}
                opened = {}
                for name, (u_name, v_name) in factor_parameters.items():
                    first, last = previously_opened[name], stage['trainable_prefix_ranks'][name]
                    tails.update({u_name: (slice(None), slice(last, None)), v_name: (slice(last, None), slice(None))})
                    opened.update({u_name: (slice(None), slice(first, last)), v_name: (slice(first, last), slice(None))})
                old = {name: p.detach().clone() for name, p in model.named_parameters()}
                for (name, p), expected in zip(model.named_parameters(), reference.parameters()):
                    grad = expected.grad
                    if name in tails:
                        self.assertTrue(grad[tails[name]].count_nonzero(), name)
                        grad[tails[name]].zero_()
                    self.assertTrue(torch.equal(p.grad, grad), name)

                torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
                optimizer.step()
                for name, p in model.named_parameters():
                    if name in tails:
                        self.assertTrue(torch.equal(p[tails[name]], old[name][tails[name]]), name)
                        self.assertFalse(torch.equal(p[opened[name]], old[name][opened[name]]), name)
                for name, (u_name, v_name) in factor_parameters.items():
                    rank = previously_opened[name]
                    if rank:
                        u, v = model.get_parameter(u_name), model.get_parameter(v_name)
                        self.assertFalse(torch.equal(u[:, :rank], old[u_name][:, :rank]), name)
                        self.assertFalse(torch.equal(v[:rank], old[v_name][:rank]), name)
                self.assertFalse(torch.equal(model.fc3.weight, old['fc3.weight']))
                previously_opened = stage['trainable_prefix_ranks']

    def test_rejects_non_joint_and_incomplete_layer_configs(self):
        with self.assertRaisesRegex(ValueError, 'requires all_factorized'):
            config(multi_fc1_local_mode=fc1.FULL_FORWARD)
        with self.assertRaisesRegex(ValueError, 'requires all_factorized'):
            config(multi_fc1_local_mode=fc1.FULL_FORWARD, multi_cnn_schedule_layers='all_factorized',
                   multi_svd_factorized_layers='fc1,fc2')

    def test_single_formal_command_matches_the_third_control(self):
        system = Path(__file__).resolve().parents[1] / 'system'

        def commands(filename):
            return [shlex.split(line.strip()[1:-1]) for line in (system / filename).read_text().splitlines()
                    if line.lstrip().startswith('"')]

        control = commands('cnn_tail_fill_prefix_commands.sh')[2]
        [new] = commands('cnn_tail_fill_full_forward_commands.sh')
        self.assertEqual(new[3:5], ['-did', '2'])
        self.assertEqual(new[-2:], ['--multi_cnn_tail_protect_lambda', '0'])
        for flag in ('-exp_name', '-sfn', '--run_log_dir', '--h5_result_root', '--final-model-root'):
            index = control.index(flag) + 1
            self.assertNotEqual(control[index], new[index])
            control[index] = new[index]
        control[control.index('--multi_fc1_local_mode') + 1] = fc1.FULL_FORWARD
        self.assertEqual(new[:-2], control)
