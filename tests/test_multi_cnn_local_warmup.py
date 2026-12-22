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
from utils.multi_group_reporting import primary_summary


FROZEN = 'staged_weighted_frozen'


def warmup_config(**changes):
    defaults = dict(multi_fc1_local_mode=FROZEN, multi_cnn_schedule_layers='all_factorized')
    return config(**(defaults | changes))


class CNNLocalWarmupTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_round_boundaries_and_metadata(self):
        for rounds in (50, 70):
            with self.subTest(rounds=rounds):
                args = warmup_config(multi_cnn_local_warmup_rounds=rounds)
                modes = [fc1.effective_local_mode(args, loop) for loop in range(100)]
                self.assertEqual(modes, ['full']*rounds+[FROZEN]*(100-rounds))
                self.assertEqual(args.multi_fc1_local_mode, FROZEN)
                self.assertEqual(fc1.local_warmup_metadata(args), dict(multi_cnn_local_warmup_rounds=rounds,
                    configured_local_mode=FROZEN, warmup_local_mode='full', post_warmup_local_mode=FROZEN,
                    first_staged_train_round=rounds+1, planned_full_rounds=rounds, planned_staged_rounds=100-rounds))
                self.assertEqual(args.multi_warmup_rounds, 0)
        for args in (warmup_config(), warmup_config(multi_cnn_local_warmup_rounds=0)):
            self.assertEqual(fc1.effective_local_mode(args, 0), FROZEN)
            self.assertEqual(fc1.local_warmup_metadata(args), {})

    def test_invalid_warmup(self):
        for rounds in (-1, 1.5, True):
            with self.subTest(rounds=rounds), self.assertRaisesRegex(ValueError, 'nonnegative integer'):
                warmup_config(multi_cnn_local_warmup_rounds=rounds)
        for rounds in (100, 101):
            with self.subTest(rounds=rounds), self.assertRaisesRegex(ValueError, 'less than the actual'):
                warmup_config(multi_cnn_local_warmup_rounds=rounds)
        cases = (dict(multi_fc1_local_mode='full'), dict(multi_fc1_local_mode='staged_weighted'),
                 dict(multi_cnn_schedule_layers='fc1'), dict(multi_svd_factorized_layers='fc1'),
                 dict(multi_svd_aggregation='rank_partition'), dict(multi_cnn_local_strategy='band_reset'),
                 dict(multi_cnn_tail_protect_lambda=.1))
        for changes in cases:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, 'multi_cnn_local_warmup_rounds'):
                warmup_config(multi_cnn_local_warmup_rounds=50, **changes)

    def test_full_avg_keeps_aggregation_at_local_switch(self):
        args = warmup_config(multi_svd_aggregation='full_avg', multi_cnn_local_warmup_rounds=50)
        for loop, mode in ((0, 'full'), (49, 'full'), (50, FROZEN), (99, FROZEN)):
            with self.subTest(loop=loop):
                self.assertEqual(fc1.effective_local_mode(args, loop), mode)
                self.assertEqual(args.multi_svd_aggregation, 'full_avg')
        self.assertEqual(fc1.local_warmup_metadata(args)['first_staged_train_round'], 51)

    def test_existing_budget_at_formal_width(self):
        args = warmup_config(multi_cnn_local_warmup_rounds=50)
        batch_sizes = [min(16,2250-offset) for offset in range(0,2250,16)]
        expected = {
            .15: [705], .25: [423, 282], .35: [303, 201, 201], .37: [286, 191, 190, 38],
            .90: [118, 78, 78, 16, 415],
        }
        for rate, batches in expected.items():
            with self.subTest(rate=rate):
                model = Hyper_CNN_512(num_classes=100, hidden_width=2000, ratio_LR=rate)
                client = SimpleNamespace(args=args, local_epochs=5, rank_rate=rate, download_round=50)
                optimizer = torch.optim.SGD(model.parameters(), lr=.005)
                schedule = fc1.JointSchedule(client, model, len(batch_sizes), optimizer)
                for step, samples in enumerate(batch_sizes*5):
                    schedule.observe(step, samples, 0.)
                stages = schedule.fields(705)['cnn_rank_stages']
                self.assertEqual([stage['actual_batches'] for stage in stages], batches)
                self.assertEqual(sum(stage['sample_visits'] for stage in stages), 11250)

    def test_staged_gradients_are_scoped_to_open_unfrozen_slots_of_all_layers(self):
        args = warmup_config(multi_cnn_local_warmup_rounds=2)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(28)
            model = Hyper_CNN_512(num_classes=100, hidden_width=64, ratio_LR=.90)
            images, labels, anchors = torch.randn(4,3,32,32), torch.tensor([0, 2, 5, 8]), torch.randn(4,512)
        client = SimpleNamespace(args=args, local_epochs=5, rank_rate=.90, download_round=2)
        optimizer = torch.optim.SGD(model.parameters(), lr=.005)
        schedule = fc1.JointSchedule(client, model, 141, optimizer)
        params = {name: (layer.conv_u,layer.conv_v) if name=='conv2' else (layer.weight_u,layer.weight_v)
                  for name,layer in schedule.layers.items()}
        self.assertEqual(set(params), {'conv2', 'fc1', 'fc2'})
        for stage in (schedule.stages[0], schedule.stages[1], schedule.stages[-1]):
            optimizer.zero_grad()
            before = {p:p.detach().clone() for factors in params.values() for p in factors}
            with schedule.batch(stage['first_step']-1), Features(model, 'base_output') as capture:
                ce = F.cross_entropy(model(images), labels)
                loss = ce + .001*model.frobenius_decay() + F.mse_loss(capture.get(), anchors)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            optimizer.step()
            for name, (u,v) in params.items():
                freeze, active = stage['frozen_prefix_ranks'][name], stage['active_ranks'][name]
                self.assertTrue(torch.equal(u[:, :freeze], before[u][:, :freeze]), name)
                self.assertTrue(torch.equal(v[:freeze], before[v][:freeze]), name)
                self.assertTrue(torch.equal(u[:, active:], before[u][:, active:]), name)
                self.assertTrue(torch.equal(v[active:], before[v][active:]), name)
                self.assertFalse(torch.equal(u[:, freeze:active], before[u][:, freeze:active]), name)
                self.assertFalse(torch.equal(v[freeze:active], before[v][freeze:active]), name)

    def test_warmup_accuracy_is_eligible_for_primary_peak(self):
        server = SimpleNamespace(loop_round=3, num_clients=20, args=warmup_config(
            multi_cnn_local_warmup_rounds=2, global_rounds=3),
            primary_records=[dict(loop_round=i, completed_train_count=i+1, post_local_accuracy=accuracy)
                             for i, accuracy in enumerate((.1,.4,.3,.25))])
        result = primary_summary(server)
        self.assertEqual(result['evaluation_count'], 4)
        self.assertEqual(result['best_completed_train_count'], 2)
        self.assertEqual(result['best'], .4)

    def test_two_commands_clone_frozen_group_and_match_full_core_config(self):
        system = Path(__file__).resolve().parents[1]/'system'
        def commands(file):
            return [shlex.split(line.strip()[1:-1]) for line in (system/file).read_text().splitlines()
                    if line.lstrip().startswith('"')]
        frozen = commands('cnn_protected_tail_commands.sh')[5]
        full = commands('cnn_tail_fill_local_commands.sh')[0]
        jobs = commands('cnn_tail_fill_warmup_commands.sh')
        self.assertEqual(len(jobs), 2)
        per_run = ('-did','-exp_name','-sfn','--run_log_dir','--h5_result_root','--final-model-root')
        for i, (job, rounds) in enumerate(zip(jobs, ('50','70'))):
            self.assertEqual(job[3:5], ['-did',str(i)])
            self.assertEqual(job[-4:], ['--multi_cnn_local_warmup_rounds',rounds,
                                       '--multi_cnn_svd_drift_diagnostics','1'])
            normalized = job[:-4]
            for flag in per_run:
                index = frozen.index(flag)+1
                self.assertNotEqual(normalized[index],frozen[index])
                normalized[index] = frozen[index]
            self.assertEqual(normalized,frozen)
            for flag in ('--data-subdir','-nc','-nsm','--cnn_hidden_width','--multi_svd_factorized_layers',
                         '--multi_svd_ratios','--multi_svd_init','--multi_svd_init_rank_rate','--multi_svd_aggregation',
                         '-lr','-ls','-lbs','--local_grad_clip','-regular_lamda','--multi_clip_mse_lambda',
                         '--multi_clip_text_cache','--multi_train_shuffle_mode','--seed','-gr','-eg','--multi_warmup_rounds'):
                self.assertEqual(job[job.index(flag)+1],full[full.index(flag)+1],flag)
