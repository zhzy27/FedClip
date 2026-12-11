from pathlib import Path
import shlex
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch.utils.data import DataLoader

from common.experiment import rng_state, set_rng
from flcore.clients.clientMultiGroupProj import clientMultiGroupProj
from flcore.trainmodel.models import Hyper_CNN_512
from test_control_population import assert_rng
from test_single_avg_proto import options
from utils import multi_cnn_prefix_eval as prefix_eval, multi_fc1_rank as fc1


def config(**changes):
    defaults = dict(multi_svd_aggregation='previous_tail_fill', multi_proto_mode='none',
                    multi_proto_lambda=0., global_rounds=99)
    defaults.update(changes)
    return options(**defaults)


class CNNRankAndPrefixTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_formal_weighted_schedules_share_all_705_steps(self):
        highest = Hyper_CNN_512(num_classes=100, hidden_width=2000, ratio_LR=.90)
        rng = rng_state()
        batches, stages, prefix_updates = [], [], []
        try:
            for mode in ('staged_weighted_frozen', 'staged_weighted', fc1.FULL_FORWARD):
                set_rng(rng)
                args = config(multi_cnn_schedule_layers='all_factorized', multi_fc1_local_mode=mode)
                client = SimpleNamespace(args=args, local_epochs=5, rank_rate=.90)
                loader = DataLoader(torch.arange(2250), batch_size=16, shuffle=True, drop_last=False)
                optimizer = torch.optim.SGD(highest.parameters(), lr=.005)
                schedule = fc1.JointSchedule(client, highest, len(loader), optimizer)
                trace = []
                for _ in range(5):
                    for batch in loader:
                        schedule.observe(len(trace), len(batch), 0.)
                        trace.append(batch.tolist())
                record = schedule.fields(len(trace))
                self.assertEqual(record['cnn_local_mode'], mode)
                lives = record['cnn_rank_stages']
                self.assertEqual([r['actual_batches'] for r in lives], [118, 78, 78, 16, 415])
                self.assertEqual(lives[-1]['active_ranks'], dict(conv2=72, fc1=720, fc2=461))
                self.assertEqual(sum(r['sample_visits'] for r in lives), 11250)
                stages.append([{k: v for k, v in r.items() if k not in
                                ('frozen_prefix_ranks', 'forward_ranks', 'trainable_prefix_ranks')} for r in lives])
                batches.append(trace)
                prefix_updates.append(sum(r['actual_batches'] for r in lives if r['frozen_prefix_ranks']['fc1'] == 0))
                if mode == 'staged_weighted':
                    self.assertTrue(all(not any(r['frozen_prefix_ranks'].values()) for r in lives))
                if mode == fc1.FULL_FORWARD:
                    self.assertTrue(all(r['forward_ranks'] == lives[-1]['active_ranks'] for r in lives))
                    self.assertEqual([r['trainable_prefix_ranks'] for r in lives], [
                        dict(conv2=12, fc1=120, fc2=77), dict(conv2=20, fc1=200, fc2=128),
                        dict(conv2=28, fc1=280, fc2=179), dict(conv2=30, fc1=296, fc2=189),
                        dict(conv2=72, fc1=720, fc2=461)])
        finally:
            set_rng(rng)
        self.assertEqual(stages[0], stages[1])
        self.assertEqual(stages[1], stages[2])
        self.assertEqual(batches[0], batches[1])
        self.assertEqual(batches[1], batches[2])
        self.assertEqual(prefix_updates, [118, 705, 705])

        lowest = Hyper_CNN_512(num_classes=100, hidden_width=2000, ratio_LR=.15)
        client = SimpleNamespace(args=args, local_epochs=5, rank_rate=.15)
        schedule = fc1.JointSchedule(client, lowest, 141, torch.optim.SGD(lowest.parameters(), lr=.005))
        self.assertEqual(len(schedule.stages), 1)
        self.assertEqual(schedule.stages[0]['batch_count'], 705)
        self.assertEqual(schedule.stages[0]['active_ranks'], dict(conv2=12, fc1=120, fc2=77))

    def test_prefix_observation_reuses_full_counts_and_restores_state(self):
        args = config(multi_cnn_prefix_eval_rounds='10,1', multi_cnn_prefix_eval_client_ids='0')
        self.assertEqual(args.multi_cnn_prefix_eval_rounds, [1, 10])
        client = clientMultiGroupProj.__new__(clientMultiGroupProj)
        model = Hyper_CNN_512(num_classes=100, hidden_width=2000, ratio_LR=.90)
        client.model_set, client.device, client.args = [model], 'cpu', args
        client.id, client.test_samples = 0, 2
        x = torch.randn(2, 3, 32, 32)
        client.load_test_data = Mock(return_value=[(x, torch.tensor([1, 2]))])
        model.train()
        model.fc2.eval()
        actual = []
        hook = model.register_forward_pre_hook(lambda m, _: actual.append({
            name: getattr(m.get_submodule(name), '_fc1_training_prefix', None) for name in prefix_eval.DEFAULT_FACTORIZED_LAYERS
        }))
        full = client.observe_models()
        actual.clear()
        client.load_test_data.reset_mock()
        state = {n: p.clone() for n, p in model.state_dict().items()}
        modes = [module.training for module in model.modules()]
        before = rng_state()
        server = SimpleNamespace(args=args, loop_round=1, clients=[client], cnn_prefix_evaluations=[])
        try:
            with patch('torch.linalg.svd', side_effect=AssertionError('Prefix evaluation must not decompose')):
                self.assertIsNone(prefix_eval.observe_endpoints(server, 'pre', False))
                self.assertEqual(server.cnn_prefix_evaluations, [])
                server.loop_round = 0
                self.assertEqual(prefix_eval.observe_endpoints(server, 'pre', True), full)
                client.load_test_data.assert_called_once()
                self.assertIsNone(prefix_eval.observe_endpoints(server, 'post', False))
                self.assertEqual(client.load_test_data.call_count, 2)
        finally:
            hook.remove()
        rows = server.cnn_prefix_evaluations
        self.assertEqual([r['variant'] for r in rows], ['full', 'prefix', 'full', 'prefix'])
        self.assertEqual(rows[0]['layer_ranks'], dict(conv2=72, fc1=720, fc2=461))
        self.assertEqual(rows[1]['layer_ranks'], dict(conv2=30, fc1=296, fc2=189))
        self.assertEqual(rows[0]['correct'], full[0]['correct'])
        self.assertEqual(rows[0]['correct']-rows[1]['correct'],
                         rows[1]['prefix_wrong_full_correct']-rows[1]['prefix_correct_full_wrong'])
        self.assertTrue(all(r['test_samples'] == 2 for r in rows))
        self.assertEqual(actual[0], dict.fromkeys(rows[1]['layer_ranks']))
        self.assertEqual(actual[1], {name: (r, 0) for name, r in rows[1]['layer_ranks'].items()})
        self.assertEqual(actual[2:], actual[:2])
        self.assertEqual(modes, [module.training for module in model.modules()])
        self.assertTrue(all(torch.equal(p, state[n]) for n, p in model.state_dict().items()))
        self.assertTrue(all(not hasattr(getattr(model, n), '_fc1_training_prefix') for n in rows[1]['layer_ranks']))
        assert_rng(self, before)

    def test_prefix_configuration_rejects_out_of_budget_round_and_wrong_capacity(self):
        with self.assertRaisesRegex(ValueError, 'multi_cnn_prefix_eval_rounds'):
            config(multi_cnn_prefix_eval_rounds='1,101')
        with self.assertRaisesRegex(ValueError, 'require .90 clients'):
            config(multi_cnn_prefix_eval_rounds='1', multi_cnn_prefix_eval_client_ids='1')
        with self.assertRaisesRegex(ValueError, 'requires multi_cnn_prefix_eval_rounds'):
            config(multi_cnn_prefix_eval_client_ids='0')

    def test_three_formal_tail_fill_commands(self):
        path = Path(__file__).resolve().parents[1]/'system/cnn_tail_fill_prefix_commands.sh'
        commands = [shlex.split(line.strip()[1:-1]) for line in path.read_text().splitlines()
                    if line.lstrip().startswith('"')]
        self.assertEqual(len(commands), 3)
        for i, (command, mode) in enumerate(zip(commands, ('full', 'staged_weighted_frozen', 'staged_weighted'))):
            self.assertEqual(command[3:5], ['-did', str(i)])
            for flag, expected in {
                '--multi_fc1_local_mode':mode, '--multi_svd_aggregation':'previous_tail_fill',
                '--multi_cnn_prefix_eval_rounds':'1,10,30,60,90,100', '--multi_cnn_prefix_eval_client_ids':'0,5,10,15',
                '--data-subdir':'pat_20', '--cnn_hidden_width':'2000', '-nc':'20', '-gr':'99',
                '--multi_clip_mse_lambda':'1.0', '--multi_train_shuffle_mode':'legacy_global',
            }.items():
                self.assertEqual(command[command.index(flag)+1], expected)
            if i:
                self.assertEqual(command[command.index('--multi_cnn_schedule_layers')+1], 'all_factorized')
        for flag in ('-sfn', '--run_log_dir', '--h5_result_root', '--final-model-root'):
            self.assertEqual(len({cmd[cmd.index(flag)+1] for cmd in commands}), 3)
