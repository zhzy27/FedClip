import copy
from pathlib import Path
import shlex
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from flcore.trainmodel.SVD_resnet import Decom_COV, FactorizedConv, Recover_COV, LOW_RANK_ResNet_CIFAR_512
from test_resnet_clip_alignment import make_args as legacy_args, make_client as legacy_client
from test_single_avg_proto import options
from utils import multi_group_svd as svd, multi_rank_partition as partition, multi_resnet_svd as resnet
from utils import multi_protected_tail as tail
from utils.group_projection import aggregate_group_updates
from utils.multi_group_proto import Features
from utils.multi_group_reporting import _resnet_accuracy_windows


def args_for_resnet(**overrides):
    settings = dict(model_family=resnet.FAMILY, multi_proto_mode='none', multi_proto_lambda=0.,
                    multi_svd_ratios=None, multi_svd_init='dense', multi_rank_spectrum=0)
    settings.update(overrides)
    return options(**settings)


class MultiResNetSVDTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_all_layers_warmup_and_supported_aggregations(self):
        for family, count in ((resnet.RESNET8_FAMILY, 6), (resnet.FAMILY, 16)):
            for aggregation in ('full_avg', 'previous_tail_fill'):
                with self.subTest(family=family, aggregation=aggregation):
                    args = args_for_resnet(model_family=family, global_rounds=99,
                        multi_resnet_local_mode='staged_weighted_frozen', multi_resnet_schedule_layers='all_factorized',
                        multi_resnet_local_warmup_rounds=40, multi_svd_aggregation=aggregation)
                    self.assertEqual(resnet.scheduled_layers(args), resnet.factorized_layers(args))
                    self.assertEqual(len(resnet.scheduled_layers(args)), count)
                    self.assertEqual([resnet.warmup_active(args, loop) for loop in (0,39,40,99)],
                                     [True,True,False,False])
                    self.assertEqual(resnet.protocol(args)['first_staged_train_round'], 41)
            legacy = args_for_resnet(model_family=family, multi_resnet_local_mode='staged_weighted_frozen')
            self.assertEqual(resnet.scheduled_layers(legacy), resnet.ARCHITECTURES[family].final_stage_layers)
            self.assertFalse(resnet.warmup_active(legacy, 0))

    def test_invalid_resnet_warmup_and_cnn_protected_methods(self):
        config = dict(multi_resnet_local_mode='staged_weighted_frozen',global_rounds=99)
        for changes in (dict(multi_resnet_local_warmup_rounds=-1), dict(multi_resnet_local_warmup_rounds=True),
                        dict(multi_resnet_local_warmup_rounds=100),
                        dict(multi_resnet_local_warmup_rounds=40,multi_cnn_local_warmup_rounds=1),
                        dict(multi_resnet_local_warmup_rounds=40,multi_resnet_local_mode='full'),
                        dict(multi_resnet_local_warmup_rounds=40,multi_svd_aggregation='rank_partition')):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, '(?i)warmup'):
                args_for_resnet(**(config | changes))
        for method in tail.PROTECTED:
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, 'Protected tails'):
                args_for_resnet(multi_svd_aggregation=method)
        with self.assertRaisesRegex(ValueError, 'ResNet scheduling'):
            options(multi_resnet_local_warmup_rounds=40)

    def test_fill_download_retains_single_shared_triplet_until_release(self):
        path = 'base.layer_0.conv1'
        mother = torch.nn.Module()
        mother.base = torch.nn.Module()
        mother.base.layer_0 = torch.nn.Module()
        mother.base.layer_0.conv1 = torch.nn.Conv2d(4, 8, 3)
        args = args_for_resnet(model_family=resnet.RESNET8_FAMILY, multi_svd_aggregation=tail.FILL)
        server = SimpleNamespace(args=args, loop_round=0, global_model_set=[mother],
                                 resnet_download_records=[], tail_downloads=[])
        with patch.object(tail, 'factorized_layers', return_value=(path,)):
            owned = tail.Download(server)
        adapter = resnet.Download((path,), tail_download=owned)
        clients = []
        with patch.object(torch.linalg, 'svd', wraps=torch.linalg.svd) as svd_call:
            for i, rate in enumerate(resnet.DEFAULT_RATES):
                model = copy.deepcopy(mother)
                adapter.decompose(model, rate)
                rank = model.get_submodule(path).rank
                self.assertEqual(rank, max(1,round(12*rate)))
                clients.append(SimpleNamespace(id=i, capacity_level=i, rank_rate=rate, model_set=[model],
                                               capacity_metadata=[{'layers':{path:{'rank':rank}}}]))
        self.assertEqual(svd_call.call_count, 1)
        server.clients = clients
        owned.finish(server, .1)
        adapter.record(server, .1)
        self.assertEqual(server.resnet_download_records[0]['matrix_shapes'], {path:[24,12]})
        self.assertEqual(server.resnet_download_records[0]['svd_calls'], 1)
        self.assertEqual(server.tail_downloads[0]['actual_client_ranks'], owned.ranks[path])
        self.assertFalse(adapter.triplets)
        self.assertEqual(len(owned.slots), 1)
        owned.release()
        self.assertFalse(owned.slots)

    def test_resnet_accuracy_windows_use_fixed_rounds(self):
        records = [dict(completed_train_count=i, post_local_accuracy=([.9,.8,.7,.6][(i-1)//25]))
                   for i in range(1,101)]
        windows = _resnet_accuracy_windows(records)
        self.assertEqual(windows['r1_r40'], dict(best=.9,best_completed_train_count=1,evaluation_count=40))
        self.assertEqual(windows['r41_r100'], dict(best=.8,best_completed_train_count=41,evaluation_count=60))
        self.assertEqual([windows[name] for name in ('r40','r41','r100')], [.8,.8,.6])
        self.assertAlmostEqual(windows['r81_r100_mean'], .6)
        self.assertIsNone(_resnet_accuracy_windows(records[:3])['r81_r100_mean'])

    def test_uniform_resnet_fill_returns_ordinary_avg_exactly(self):
        args = args_for_resnet(model_family=resnet.RESNET8_FAMILY, multi_svd_aggregation=tail.FILL)
        mother = torch.nn.Module()
        mother.conv = torch.nn.Conv2d(4, 8, 3, bias=True)
        mother.head = torch.nn.Linear(8, 2)
        clients, uploads, counts = [], [], (2, 7)
        for cid, count in enumerate(counts):
            model = copy.deepcopy(mother)
            model.conv = FactorizedConv(4, 8, .5, bias=True)
            recovered = copy.deepcopy(model)
            recovered.conv = Recover_COV(model.conv)
            values = dict(recovered.named_parameters())
            uploads.append(values)
            clients.append(SimpleNamespace(id=cid, train_samples=count, upload_round=0, download_round=0,
                                           model_set=[model], full_upload_parameters=lambda *_, p=values: p))
        weights = {cid: count/sum(counts) for cid, count in enumerate(counts)}
        expected = aggregate_group_updates(dict(mother.named_parameters()),
            lambda: ((cid, weights[cid], values) for cid, values in enumerate(uploads)),
            weights, [0, 1], 'group_avg_only')[0]
        with tempfile.TemporaryDirectory() as directory:
            server = SimpleNamespace(K=1, groups=[[0,1]], args=args, global_model_set=[mother], device='cpu',
                num_clients=2, loop_round=0, clients=clients, selected_clients=clients,
                aggregation_records=[], weight_records=[], report_dir=lambda: directory)
            tail.initialize(server)
            with patch.object(tail, 'factorized_layers', return_value=('conv',)):
                download = tail.Download(server)
            download.triplet('conv', mother.conv.weight.detach().permute(0,2,1,3).reshape(24,12))
            download.finish(server, 0.)
            server.tail_download = download
            with patch.object(torch.linalg, 'svd', side_effect=AssertionError('aggregation must not use SVD')):
                tail.aggregate(server)
            self.assertTrue(server.tail_layers[0]['uniform_rank_legacy_fallback'])
            self.assertEqual(server.tail_segments, [])
            self.assertIsNone(server.tail_download)
            self.assertFalse(download.slots)
        for name, param in mother.named_parameters():
            self.assertTrue(torch.equal(param, expected[name]), name)

    def test_default_capacities_and_dense_mother(self):
        args = args_for_resnet(multi_avg_proto_ablation=False)
        self.assertTrue(args.multi_avg_proto_ablation)
        self.assertEqual(tuple(args.multi_svd_effective_ratios), resnet.DEFAULT_RATES)
        self.assertEqual(args.multi_svd_effective_assignment, list(range(5))*4)
        model = svd.initial_model(args)
        self.assertEqual(model.base.conv1.kernel_size, (3, 3))
        self.assertEqual(model.head.in_features, 512)
        self.assertEqual(model.head.out_features, 100)
        for path in resnet.LAYERS:
            self.assertIsInstance(model.get_submodule(path), torch.nn.Conv2d)
        self.assertEqual(type(model.base.bn1).__name__, 'LayerNorm2d')
        overridden = args_for_resnet(multi_svd_ratios='.36,.18')
        self.assertEqual(overridden.multi_svd_effective_ratios, [.36, .18])
        with self.assertRaisesRegex(ValueError, 'prototypes disabled'):
            args_for_resnet(multi_proto_mode='global_last_epoch', multi_proto_lambda=1.)

    def test_resnet8_six_layers_projected_features_and_checkpoint_roundtrip(self):
        layers = tuple(f'base.layer_{i}.{conv}' for i in range(3) for conv in ('conv1', 'conv2'))
        args = args_for_resnet(model_family=resnet.RESNET8_FAMILY, multi_resnet_local_mode='staged_weighted_frozen',
                               multi_resnet_schedule_layers=','.join(reversed(layers)))
        self.assertEqual(svd.factorized_layers(args), layers)
        self.assertEqual(resnet.scheduled_layers(args), layers)
        with self.assertRaisesRegex(ValueError, 'unique residual convolution paths'):
            args_for_resnet(model_family=resnet.RESNET8_FAMILY, multi_resnet_local_mode='staged_weighted_frozen',
                            multi_resnet_schedule_layers='base.layer_7.conv1')
        mother = svd.initial_model(args)
        self.assertIsInstance(mother, LOW_RANK_ResNet_CIFAR_512)
        self.assertEqual([block.conv2.out_channels for block in mother.base.layers], [64, 128, 256])
        self.assertEqual(mother.base.projection[0].in_features, 256)
        self.assertEqual(mother.base.projection[0].out_features, 512)
        self.assertTrue(all(isinstance(mother.get_submodule(name), torch.nn.Conv2d) for name in layers))
        full = dict(mother.named_parameters())
        download = resnet.Download(layers)
        with torch.no_grad(), tempfile.TemporaryDirectory() as temp:
            for rate in (1., *resnet.DEFAULT_RATES):
                with self.subTest(rate=rate):
                    model = copy.deepcopy(mother)
                    download.decompose(model, rate)
                    factors = tuple(name for name, layer in model.named_modules() if isinstance(layer, FactorizedConv))
                    self.assertEqual(factors, layers if rate < 1 else ())
                    self.assertEqual(tuple(svd.model_capacity(model, full)['layers']), layers)
                    self.assertEqual(model.head.out_features, 100)
                    self.assertIsInstance(model.base.projection[0], torch.nn.Linear)
                    self.assertIsInstance(model.base.layer_2.downsample[0], torch.nn.Conv2d)
                    spec = svd.model_spec(args, rate, model)
                    path = Path(temp) / 'checkpoint.pt'
                    torch.save(dict(spec, state_dict=model.state_dict()), path)
                    restored, _ = svd.load_checkpoint(path)
                    self.assertIsInstance(restored, LOW_RANK_ResNet_CIFAR_512)
                    self.assertEqual(restored.ratio_LR, rate)
                    self.assertTrue(all(torch.equal(value, restored.state_dict()[key])
                                        for key, value in model.state_dict().items()))
            x = torch.randn(2, 3, 32, 32)
            with Features(restored, 'base_output') as capture:
                logits = restored(x)
                features = capture.get()
            self.assertEqual(features.shape, (2, 512))
            self.assertTrue(torch.equal(logits, restored.head(features)))
            self.assertTrue(torch.equal(features, restored.base(x)))
        self.assertEqual(list(download.triplets), list(layers))

    def test_shared_svd_matches_legacy_slices_and_conv_recovery(self):
        download = resnet.Download()
        conv = torch.nn.Conv2d(8, 16, 3, stride=2, padding=1, bias=True)
        oracle = [Decom_COV(conv, rate) for rate in resnet.DEFAULT_RATES]
        with patch.object(torch.linalg, 'svd', wraps=torch.linalg.svd) as decompose:
            actual = [Decom_COV(conv, rate, svd_provider=lambda m: download.svd('conv', m))
                      for rate in resnet.DEFAULT_RATES]
        self.assertEqual(decompose.call_count, 1)
        for lhs, rhs in zip(actual, oracle):
            self.assertEqual(lhs.rank, rhs.rank)
            for name, value in lhs.state_dict().items():
                self.assertTrue(torch.equal(value, rhs.state_dict()[name]))
            parts = partition.factors(lhs)
            restored = partition.matrix_to_weight(parts['U'] @ parts['V'], lhs)
            self.assertTrue(torch.equal(restored, Recover_COV(rhs).weight))
        self.assertEqual(len({m.conv_u.data_ptr() for m in actual}), len(actual))

    def test_uniform_resnet_conv_rank_reuses_original_avg_exactly(self):
        args = args_for_resnet(num_clients=2, multi_svd_ratios='.5,.4', multi_svd_aggregation='rank_partition')
        # Round both capacities to rank 2 in the first layer, and split the second layer.
        class Tiny(torch.nn.Module):
            def __init__(self, i=None):
                super().__init__()
                self.same = torch.nn.Conv2d(1, 2, 3) if i is None else FactorizedConv(1, 2, .6, bias=True)
                self.different = torch.nn.Conv2d(2, 2, 3) if i is None else FactorizedConv(2, 2, (.2, .5)[i], bias=True)
                self.head = torch.nn.Linear(2, 2)

        mother = Tiny()
        counts = {0: 2, 1: 7}
        weights = {cid: n/sum(counts.values()) for cid, n in counts.items()}
        clients = []
        for i, count in counts.items():
            post = Tiny(i)
            recovered = copy.deepcopy(post)
            recovered.same, recovered.different = Recover_COV(post.same), Recover_COV(post.different)
            uploaded = dict(recovered.named_parameters())
            clients.append(SimpleNamespace(id=i, train_samples=count, upload_round=0, model_set=[post],
                full_upload_parameters=lambda column, device, params=uploaded: params))
        def uploads():
            for client in clients:
                yield client.id, weights[client.id], client.full_upload_parameters(0, 'cpu')
        native = aggregate_group_updates(dict(mother.named_parameters()), uploads, weights, [0, 1], 'group_avg_only')[0]
        server = SimpleNamespace(K=1, args=args, groups=[[0, 1]], num_clients=2, selected_clients=clients, clients=clients,
                                 loop_round=0, global_model_set=[mother], device='cpu', aggregation_records=[], weight_records=[])
        partition.initialize(server)
        with patch.object(partition, 'factorized_layers', return_value=('same', 'different')):
            partition.aggregate(server)
        self.assertTrue(server.rank_partition_records[0]['uniform_rank_legacy_fallback'])
        for name, parameter in mother.named_parameters():
            if name != 'different.weight':
                self.assertTrue(torch.equal(parameter, native[name]), name)
        self.assertFalse(torch.equal(mother.different.weight, native['different.weight']))

    def test_stage_cost_and_frozen_factors_for_forward_and_F(self):
        model = torch.nn.Module()
        model.first = FactorizedConv(2, 4, .5, padding=1)
        model.second = FactorizedConv(4, 4, .5, padding=1)
        client = SimpleNamespace(id=0, rank_rate=.5, local_epochs=5, args=args_for_resnet(
            multi_svd_ratios='.5,.33', multi_resnet_local_mode='staged_weighted_frozen'))
        optimizer = torch.optim.SGD(model.parameters(), lr=.005)
        with patch.object(resnet, 'scheduled_layers', return_value=('first', 'second')):
            schedule = resnet.Schedule(client, model, 1, optimizer)
        self.assertEqual([s['new_factor_parameters'] for s in schedule.stages], [132, 66])
        self.assertEqual([s['batch_count'] for s in schedule.stages], [3, 2])
        for layer in (model.first, model.second):
            initial = (layer.conv_u.detach().clone(), layer.conv_v.detach().clone())
            for objective in ('forward', 'F'):
                optimizer.zero_grad()
                with schedule.batch(3):
                    loss = layer(torch.ones(2, layer.in_channels, 5, 5)).square().sum() if objective == 'forward' else layer.frobenius_loss()
                    loss.backward()
                prefix = schedule.stages[1]['frozen_prefix_ranks']['first' if layer is model.first else 'second']
                self.assertFalse(layer.conv_u.grad[:, :prefix].count_nonzero())
                self.assertFalse(layer.conv_v.grad[:prefix].count_nonzero())
                self.assertTrue(layer.conv_u.grad[:, prefix:].count_nonzero())
                self.assertTrue(layer.conv_v.grad[prefix:].count_nonzero())
                optimizer.step()
                self.assertTrue(torch.equal(layer.conv_u[:, :prefix], initial[0][:, :prefix]))
                self.assertTrue(torch.equal(layer.conv_v[:prefix], initial[1][:prefix]))
            self.assertFalse(hasattr(layer, '_training_rank_prefix'))

    def test_pooled_features_logits_and_anchor_match_legacy_fedclip_s4(self):
        args = args_for_resnet()
        model = resnet.create_model(**svd.model_spec(args, .12)['model_kwargs']).eval()
        client = legacy_client(legacy_args(levels=1, anchor_mode='final'), anchor_dim=512, num_classes=100)
        client.clip_text_features = torch.randn(100, 512)
        client._resnet_stage_end_cache = {}
        x = torch.randn(2, 3, 32, 32)
        y = torch.tensor([17, 71])
        with torch.no_grad():
            with Features(model, 'base_output') as capture:
                logits = model(x)
                features = capture.get()
            anchors = client.clip_text_features[y]
            loss = torch.nn.functional.mse_loss(features, anchors)
            expected_features, stages = client._forward_resnet_multilevel_features(model, x)
            expected_logits, expected_loss = client._forward_clip_outputs(model, x, y)
        self.assertTrue(torch.equal(stages[-1], features))
        self.assertTrue(torch.equal(expected_features, features))
        self.assertTrue(torch.equal(expected_logits, logits))
        self.assertTrue(torch.equal(expected_loss, loss))

    def test_commands_keep_paired_dirichlet_controls(self):
        script = Path(__file__).resolve().parents[1] / 'system/resnet18_rank_commands.sh'
        commands = [shlex.split(line.strip()[1:-1])[3:] for line in script.read_text().splitlines() if line.lstrip().startswith('"')]
        self.assertEqual(len(commands), 4)
        def get(key):
            return [command[command.index(key)+1] for command in commands]
        self.assertEqual(get('--multi_svd_aggregation'), ['full_avg', 'full_avg', 'rank_partition', 'rank_partition'])
        self.assertEqual(get('--multi_clip_mse_lambda'), ['0.0', '1.0', '1.0', '1.0'])
        self.assertEqual(get('--multi_resnet_local_mode'), ['full', 'full', 'full', 'staged_weighted_frozen'])
        self.assertEqual(get('--multi_train_shuffle_mode'), ['legacy_global']*4)
        for flag, value in (('-gr', '99'), ('-eg', '1'), ('-nc', '20'), ('--data-expected-alpha', '0.3'),
                            ('--multi_svd_init', 'dense'), ('--use_asymmetric_lr', '0'), ('--local_grad_clip', '10')):
            self.assertEqual(get(flag), [value]*4)
        for flag in ('-sfn', '--run_log_dir', '--h5_result_root', '--final-model-root'):
            self.assertEqual(len(set(get(flag))), 4)

    def test_resnet8_five_round_commands(self):
        path = Path(__file__).resolve().parents[1] / 'system/resnet8_rank_commands.sh'
        commands = [shlex.split(line.strip()[1:-1]) for line in path.read_text().splitlines() if line.lstrip().startswith('"')]
        self.assertEqual(len(commands), 2)
        def values(flag):
            return [command[command.index(flag)+1] for command in commands]
        self.assertEqual(values('--multi_svd_aggregation'), ['full_avg', 'rank_partition'])
        for flag, value in (('-m', resnet.RESNET8_FAMILY), ('-gr', '4'), ('-eg', '1'),
                            ('--data-subdir', 'dir_0.3'), ('--data-expected-alpha', '0.3'), ('-nc', '20'),
                            ('--multi_svd_init', 'dense'), ('--multi_train_shuffle_mode', 'legacy_global'),
                            ('--multi_clip_mse_lambda', '1.0'), ('--multi_resnet_local_mode', 'full'),
                            ('--use_asymmetric_lr', '0')):
            self.assertEqual(values(flag), [value]*2)
        for flag in ('-sfn', '--run_log_dir', '--h5_result_root', '--final-model-root'):
            self.assertEqual(len(set(values(flag))), 2)
