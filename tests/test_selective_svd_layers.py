from contextlib import redirect_stdout
from itertools import combinations
import io
from pathlib import Path
import shlex
import tempfile
from types import SimpleNamespace
import unittest

import torch

from test_single_avg_proto import options
from flcore.trainmodel.models import FactorizedConv, FactorizedLinear, Hyper_CNN_512
from utils import multi_fc1_rank as fc1, multi_group_svd as svd, multi_svd_spectral as spectral


class SelectiveSVDTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_seven_subsets_construct_recover_and_reload(self):
        all_layers = svd.DEFAULT_FACTORIZED_LAYERS
        types = {'conv2': FactorizedConv, 'fc1': FactorizedLinear, 'fc2': FactorizedLinear}
        for count in range(1, 4):
            for selected in combinations(all_layers, count):
                with self.subTest(selected=selected), tempfile.TemporaryDirectory() as temp:
                    configured = ', '.join(reversed(selected))
                    a = options(multi_svd_factorized_layers=configured, cnn_hidden_width=32,
                                multi_proto_mode='none', multi_proto_lambda=0., multi_svd_init_rank_rate=.9)
                    self.assertEqual(svd.factorized_layers(a), selected)
                    mother = svd.initial_model(a)
                    dense = {name: p.clone() for name, p in mother.named_parameters()}
                    for name, kind in types.items():
                        self.assertNotIsInstance(getattr(mother, name), kind)
                    with redirect_stdout(io.StringIO()):
                        mother.decom_larger_model(.37)
                    mother.ratio_LR = .37
                    for name, kind in types.items():
                        self.assertEqual(isinstance(getattr(mother, name), kind), name in selected)
                        if name not in selected:
                            self.assertTrue(torch.equal(getattr(mother, name).weight, dense[name+'.weight']))
                    for name in ('conv1', 'fc3'):
                        self.assertTrue(torch.equal(getattr(mother, name).weight, dense[name+'.weight']))
                    f = sum(getattr(mother, name).reconstruct_full_weight().square().sum() for name in selected)
                    torch.testing.assert_close(mother.frobenius_decay(), f)
                    upload = svd.recover_parameters(mother)
                    self.assertEqual(upload.keys(), dense.keys())
                    self.assertTrue(all(upload[n].shape == v.shape for n, v in dense.items()))
                    file = Path(temp)/'client.pt'
                    torch.save(dict(svd.model_spec(a,.37,mother), state_dict=mother.state_dict()), file)
                    restored, _ = svd.load_checkpoint(file)
                    self.assertEqual(restored.factorized_layers, selected)
                    self.assertTrue(all(torch.equal(v, restored.state_dict()[n]) for n,v in mother.state_dict().items()))

    def test_bad_layers_and_independent_schedule_and_download(self):
        self.assertEqual(svd.factorized_layers(SimpleNamespace()), ('conv2','fc1','fc2'))
        for value in ('', 'fc1,', 'fc1,,fc2', 'conv1', 'fc3', 'fc1,fc1', 'fc1, fc1', 'fc1,unknown'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError,'nonempty subset'):
                svd.factorized_layers(SimpleNamespace(multi_svd_factorized_layers=value))
        for selected in ('fc2','conv2,fc2'):
            for method in ('full_avg','rank_partition'):
                a = options(multi_svd_factorized_layers=selected,multi_svd_aggregation=method,
                            multi_proto_mode='none',multi_proto_lambda=0.)
                self.assertFalse(fc1.uses_local_schedule(a))
                self.assertFalse(fc1.uses_shared_download(a))
            with self.assertRaisesRegex(ValueError,'requires low-rank fc1'):
                options(multi_svd_factorized_layers=selected,multi_fc1_local_mode='staged_equal_frozen',
                        multi_proto_mode='none',multi_proto_lambda=0.)
        for selected in ('fc1','fc1,fc2','conv2,fc1,fc2'):
            a = options(multi_svd_factorized_layers=selected,multi_fc1_local_mode='staged_equal_frozen',
                        multi_svd_aggregation='rank_partition',multi_proto_mode='none',multi_proto_lambda=0.)
            self.assertTrue(fc1.uses_local_schedule(a))
            self.assertEqual(fc1.uses_shared_download(a), selected=='fc1')

    def test_joint_weighted_frozen_schedule_across_all_selected_layers(self):
        args = options(multi_cnn_schedule_layers='all_factorized',
                       multi_fc1_local_mode='staged_weighted_frozen',
                       multi_proto_mode='none', multi_proto_lambda=0.)
        for selected in (('conv2', 'fc1', 'fc2'), ('conv2', 'fc2')):
            with self.subTest(selected=selected):
                args.multi_svd_factorized_layers = selected
                fc1.validate(args)
                model = Hyper_CNN_512(n_kernels=4, num_classes=100, ratio_LR=.9,
                                      hidden_width=32, factorized_layers=selected)
                client = SimpleNamespace(args=args, local_epochs=5, rank_rate=.9)
                optimizer = torch.optim.SGD(model.parameters(), lr=.005)
                schedule = fc1.JointSchedule(client, model, 8, optimizer)
                self.assertEqual(fc1.schedule_metadata(args)['cnn_rank_experiment']['scheduled_layers'],
                                 list(selected))
                factors = {}
                for name in selected:
                    layer = getattr(model, name)
                    factors[name] = ((layer.conv_u, layer.conv_v) if name == 'conv2'
                                     else (layer.weight_u, layer.weight_v))
                previous = dict.fromkeys(selected, 0)
                for stage in schedule.stages:
                    expected_new = sum((stage['active_ranks'][name] - previous[name]) *
                                       (u.shape[0] + v.shape[1]) for name, (u, v) in factors.items())
                    self.assertEqual(stage['new_factor_parameters'], expected_new)
                    previous = stage['active_ranks']
                total = sum(u.numel() + v.numel() for u, v in factors.values())
                self.assertEqual(sum(stage['new_factor_parameters'] for stage in schedule.stages), total)
                self.assertEqual(sum(stage['batch_count'] for stage in schedule.stages), 40)
                x, y = torch.randn(2, 3, 32, 32), torch.tensor([0, 1])
                for step, (stage_cost, _) in enumerate(schedule.budget):
                    stage = schedule.stage_by_cost[stage_cost]
                    if step + 1 == stage['first_step']:
                        old = {name: (u.detach().clone(), v.detach().clone())
                               for name, (u, v) in factors.items()}
                        optimizer.zero_grad()
                        with schedule.batch(step):
                            ce = torch.nn.functional.cross_entropy(model(x), y)
                            f = model.frobenius_decay()
                        for objective in (ce, f):
                            for name, (u, v) in factors.items():
                                ug, vg = torch.autograd.grad(objective, (u, v), retain_graph=True)
                                active = stage['active_ranks'][name]
                                frozen = stage['frozen_prefix_ranks'][name]
                                self.assertEqual(torch.count_nonzero(ug[:, :frozen]).item(), 0)
                                self.assertEqual(torch.count_nonzero(vg[:frozen]).item(), 0)
                                self.assertEqual(torch.count_nonzero(ug[:, active:]).item(), 0)
                                self.assertEqual(torch.count_nonzero(vg[active:]).item(), 0)
                                if active > frozen and objective is f:
                                    self.assertGreater(torch.count_nonzero(ug[:, frozen:active]).item(), 0)
                                    self.assertGreater(torch.count_nonzero(vg[frozen:active]).item(), 0)
                        (ce + .001*f).backward()
                        optimizer.step()
                        for name, (u, v) in factors.items():
                            self.assertFalse(hasattr(getattr(model, name), '_fc1_training_prefix'))
                            active = stage['active_ranks'][name]
                            frozen = stage['frozen_prefix_ranks'][name]
                            old_u, old_v = old[name]
                            self.assertTrue(torch.equal(u[:, :frozen], old_u[:, :frozen]))
                            self.assertTrue(torch.equal(v[:frozen], old_v[:frozen]))
                            self.assertTrue(torch.equal(u[:, active:], old_u[:, active:]))
                            self.assertTrue(torch.equal(v[active:], old_v[active:]))
                    schedule.observe(step, len(y), 0.)
                self.assertEqual(schedule.fields(40)['cnn_rank_stages'], schedule.stages)
                with torch.no_grad():
                    self.assertEqual(model(x).shape, (2, 100))
                    upload = svd.recover_parameters(model)
                for name, (u, v) in factors.items():
                    layer = getattr(model, name)
                    expected = u @ v
                    if name == 'conv2':
                        expected = expected.reshape(layer.out_channels, layer.kernel_size,
                                                    layer.in_channels, layer.kernel_size).permute(0, 2, 1, 3)
                    torch.testing.assert_close(upload[name+'.weight'], expected)

    def test_joint_schedule_requires_weighted_frozen_cnn(self):
        with self.assertRaisesRegex(ValueError, 'staged_weighted_frozen'):
            options(multi_cnn_schedule_layers='all_factorized', multi_fc1_local_mode='staged_equal_frozen',
                    multi_proto_mode='none', multi_proto_lambda=0.)

    def test_real_width_936_parameter_counts(self):
        for rate, expected in ((.15,386612),(.9,1984244)):
            model = Hyper_CNN_512(num_classes=100,ratio_LR=rate,hidden_width=936,factorized_layers=('fc1','fc2'))
            self.assertEqual(sum(p.numel() for p in model.parameters()),expected)

    def test_partial_spectral_boundaries_use_actual_factorized_layers(self):
        a = options(multi_svd_factorized_layers='fc2,conv2',multi_svd_spectral_mode='single_point',
                    multi_svd_spectral_layers='fc2',multi_proto_mode='none',multi_proto_lambda=0.)
        mother = svd.initial_model(a)
        self.assertEqual(list(spectral.boundary_ranks(mother,a)),['conv2','fc2'])
        a.multi_svd_spectral_layers = 'fc1'
        with self.assertRaisesRegex(ValueError,'only factorized layers'):
            spectral.validate(a)

    def test_command_sextet_keeps_same_clip_controls(self):
        path = Path(__file__).resolve().parents[1]/'system/selective_svd_clip_commands.sh'
        cmds = [shlex.split(l.strip()[1:-1]) for l in path.read_text().splitlines() if l.lstrip().startswith('"')]
        self.assertEqual(len(cmds),6)
        def flag(cmd, name): return cmd[cmd.index(name)+1]
        combinations_used = {(flag(c,'--multi_svd_factorized_layers'),flag(c,'--multi_svd_aggregation'),flag(c,'--multi_fc1_local_mode')) for c in cmds}
        self.assertEqual(combinations_used,{(layer,agg,train) for layer in ('fc1,fc2','conv2,fc1,fc2')
            for agg,train in [('full_avg','full'),('rank_partition','full'),('rank_partition','staged_equal_frozen')]})
        for c in cmds:
            for key,value in (('--cnn_hidden_width','936'),('-gr','99'),('--multi_clip_mse_lambda','1.0'),
                 ('--use_asymmetric_lr','0'),('--use_loss_specific_u_scaling','0'),('--multi_proto_mode','none')):
                self.assertEqual(flag(c,key),value)
        for key in ('-sfn','--run_log_dir','--h5_result_root','--final-model-root'):
            self.assertEqual(len({flag(c,key) for c in cmds}),6)
