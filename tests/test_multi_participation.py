"""K1 sampled tail fill, personalized evaluation and 64px ResNet-18."""
import shlex
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from test_multi_resnet_svd import args_for_resnet
from test_single_avg_proto import options
from utils import multi_group_svd as svd, multi_fc1_rank, multi_protected_tail as tail
from utils import multi_participation as participation
from utils.multi_group_proto import Features
from utils.multi_group_reporting import record_evaluation, primary_summary


def cnn(**overrides):
    settings = dict(multi_proto_mode='none', multi_proto_lambda=0., multi_clip_mse_lambda=1.,
                    multi_svd_init_rank_rate=.90, multi_train_shuffle_mode='legacy_global',
                    multi_svd_aggregation=tail.FILL, multi_cnn_local_warmup_rounds=40,
                    multi_fc1_local_mode='staged_weighted_frozen', multi_cnn_schedule_layers='all_factorized',
                    join_ratio=.2, global_rounds=499)
    return options(**dict(settings, **overrides))


class ParticipationTests(unittest.TestCase):
    def test_scope_and_global_warmup(self):
        for ratio, count in ((.05, 1), (.2, 4), (.4, 8), (.8, 16), (1., 20)):
            a = cnn(join_ratio=ratio)
            self.assertEqual(participation.plan(a)['selected_per_round'], count)
            self.assertEqual(a.multi_svd_effective_assignment, list(range(5))*4)
            self.assertEqual(multi_fc1_rank.effective_local_mode(a, 39), 'full')
            self.assertEqual(multi_fc1_rank.effective_local_mode(a, 40), 'staged_weighted_frozen')
        for changes in ([dict(join_ratio=x) for x in (0, -.2, .01, 1.2, float('nan'), float('inf'))]
                        + [dict(random_join_ratio=True), dict(client_drop_rate=.1), dict(multi_no_pre_eval=True),
                           dict(multi_clip_mse_lambda=0.), dict(multi_svd_aggregation='full_avg'),
                           dict(multi_cnn_svd_drift_diagnostics=1), dict(multi_svd_factorized_layers='fc1')]):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                cnn(**changes)

    def test_fill_uses_registered_upper_bound_even_for_single_and_equal_draws(self):
        g = torch.Generator().manual_seed(17)
        factors = torch.linalg.svd(torch.randn(13, 9, generator=g, dtype=torch.float64), full_matrices=False)
        u, s, vh = factors
        registered = {i: [7, 6, 4, 3, 2][i%5] for i in range(20)}

        def download(rank):
            return (u[:, :rank]*s[:rank]) @ vh[:rank]

        for draw in ([8], [19, 4, 9, 14], [15, 5], [6, 9, 12], [1, 0, 4], list(range(20))):
            ranks = {i: registered[i] for i in draw}
            samples = {i: 3+i for i in draw}
            total = sum(samples.values())
            for change in (0, .01):
                uploads = {i: download(ranks[i])+change*torch.randn(13, 9, generator=g) for i in draw}
                avg = sum(samples[i]*uploads[i] for i in draw)/total
                expected = sum(samples[i]*(uploads[i]+download(7)-download(ranks[i])) for i in draw)/total
                actual, rows = tail.previous_fill(avg, factors, ranks, samples, registered=registered)
                torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-14)
                if not change:
                    torch.testing.assert_close(actual, download(7), atol=1e-14, rtol=1e-14)
                if min(ranks.values()) == 7:
                    self.assertIs(actual, avg)
                self.assertEqual([r['segment_end'] for r in rows], [2, 3, 4, 6, 7])
                for row in rows:
                    owners = [i for i in draw if ranks[i] >= row['segment_end']]
                    self.assertEqual(row['contributor_ids'], owners)
                    self.assertAlmostEqual(row['fill_sample_mass'], 1-sum(samples[i] for i in owners)/total)

    def test_sparse_ids_freshness_and_zero_update_ordinary_parameters(self):
        args = cnn()
        mother = torch.nn.Module()
        mother.fc1 = torch.nn.Linear(9, 11)
        mother.head = torch.nn.Linear(11, 2)
        clients = [NS(id=i, train_samples=i+2, model_set=[NS(get_submodule=lambda name, i=i:
                      NS(rank=[7, 6, 4, 3, 2][i%5]))]) for i in range(20)]
        selected = [clients[i] for i in [19, 8, 3, 11]]
        with tempfile.TemporaryDirectory() as directory:
            server = NS(args=args, K=1, loop_round=0, clients=clients, selected_clients=selected,
                        num_clients=20, num_join_clients=4, groups=[list(range(20))],
                        global_model_set=[mother], device='cpu', report_dir=lambda: directory,
                        data_manifest=dict(files=[dict(client_id=c.id, split='train', count=c.train_samples)
                                                 for c in clients]), aggregation_records=[], weight_records=[])
            tail.initialize(server)
            with patch.object(tail, 'factorized_layers', return_value=('fc1',)):
                server.tail_download = download = tail.Download(server)
            u, s, vh = download.triplet('fc1', mother.fc1.weight.detach())
            download.finish(server, 0.)
            for c in selected:
                r = download.ranks['fc1'][c.id]
                upload = {k: torch.full_like(v, float(c.id)) for k,v in mother.named_parameters()}
                upload['fc1.weight'] = (u[:, :r]*s[:r]) @ vh[:r]
                c.download_round = c.upload_round = 0
                c.full_uploads = [upload]
                c.full_upload_parameters = lambda *_, c=c: c.full_uploads[0]
            for field, value in [('upload_round', -1), ('download_round', -1),
                                 ('train_samples', 0), ('full_uploads', [None])]:
                with patch.object(selected[0], field, value), self.assertRaises(RuntimeError):
                    tail.aggregate(server)
            with patch.object(server, 'selected_clients', [selected[0]]*4), self.assertRaises(RuntimeError):
                tail.aggregate(server)
            with patch.object(torch.linalg, 'svd', side_effect=AssertionError):
                tail.aggregate(server)
            self.assertEqual([r['client_id'] for r in server.weight_records], [19, 8, 3, 11])
            self.assertEqual(server.tail_segments[-1]['fill_sample_mass'], 1.)
            self.assertEqual(server.tail_segments[-1]['contributor_ids'], [])
            torch.testing.assert_close(mother.fc1.weight, (u[:, :7]*s[:7]) @ vh[:7])
            ordinary = sum(c.id*c.train_samples for c in selected)/sum(c.train_samples for c in selected)
            for param in (mother.fc1.bias, mother.head.weight, mother.head.bias):
                torch.testing.assert_close(param, torch.full_like(param, ordinary))

    def test_cached_post_and_selected_gain_have_distinct_denominators(self):
        clients = [NS(id=i, capacity_level=i%5, last_trained_round=None, rank_rate=.1,
                      observe_models=lambda i=i: [dict(client_id=i, model_id=0, test_samples=i+1,
                                                       correct=0, accuracy=0.)]) for i in range(20)]
        server = NS(args=cnn(), partial_join=True, loop_round=0, clients=clients, num_clients=20,
                    selected_clients=clients[::5], endpoint_records=[], primary_records=[], group_records=[],
                    latest_tests={}, rs_test_acc=[], capacity_records=[])
        before = participation.observe(server, 'pre')
        for c in server.selected_clients:
            c.last_trained_round = 1
            c.observe_models = lambda i=c.id: [dict(client_id=i, model_id=0, test_samples=i+1,
                                                     correct=i+1, accuracy=1.)]
        after = participation.observe(server, 'post')
        record_evaluation(server, before, after)
        self.assertEqual(server.primary_records[0]['selected_finetune_gain'], 1.)
        self.assertEqual(server.capacity_records[0]['first_trained_count'], 4)
        self.assertIsNone(server.capacity_records[1]['selected_pre_accuracy'])
        self.assertEqual(primary_summary(server)['best'], 34/210)
        server.loop_round = 1
        server.selected_clients = clients[1::5]
        again = participation.observe(server, 'post')
        self.assertEqual(sum(r['cached'] for r in again), 16)
        self.assertEqual(sum(r['correct'] for r in again), 34)
        self.assertEqual(again[2]['evaluation_source'], 'initial_untrained')

    def test_tiny_resnet_stem_features_and_reload(self):
        a = args_for_resnet(dataset='TinyImagenet', num_classes=200, multi_clip_mse_lambda=1.,
                            multi_svd_aggregation=tail.FILL)
        self.assertEqual(svd.k1_image_spec(a).image_shape, (3, 64, 64))
        with self.assertRaises(ValueError):
            args_for_resnet(dataset='TinyImagenet', num_classes=200, model_family='Decom_resnet8_5')
        torch.set_num_threads(2)
        with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
            model = svd.initial_model(a).eval()
            self.assertEqual(model.base.conv1.kernel_size, (7, 7))
            self.assertEqual(model.base.conv1.stride, (2, 2))
            self.assertIsInstance(model.base.maxpool, torch.nn.MaxPool2d)
            x = torch.randn(2, 3, 64, 64)
            y = torch.tensor([0, 199])
            anchors = torch.randn(200, 512)
            with Features(model, 'base_output') as capture:
                logits = model(x)
                features = capture.get()
            self.assertEqual(logits.shape, (2, 200))
            self.assertTrue(torch.equal(model.head(features), logits))
            self.assertTrue(torch.equal(torch.nn.functional.mse_loss(features, anchors[y]),
                                        (model.base(x)-anchors[y]).square().mean()))
            path = Path(tmp)/'server.pt'
            torch.save(dict(svd.model_spec(a), state_dict=model.state_dict()), path)
            restored, _ = svd.load_checkpoint(path)
            self.assertTrue(torch.equal(restored(x), logits))

    def test_formal_arrays(self):
        roots = set()
        for filename, count in [('cnn_abc_participation', 6), ('resnet18_tinyimagenet_abc', 3)]:
            lines = (Path(__file__).parents[1]/'system'/f'{filename}_commands.sh').read_text().splitlines()
            rows = [shlex.split(line.strip()[1:-1]) for line in lines if line.strip().startswith('"')]
            self.assertEqual(len(rows), count)
            for i, args in enumerate(rows):
                def get(key):
                    return args[args.index(key)+1]
                cnn_case = count == 6
                self.assertEqual(args[3], '-did')
                self.assertEqual(get('-gr'), '499' if cnn_case else '99')
                self.assertEqual(float(get('-jr')), [.2,.4,.8][i%3] if cnn_case else 1.)
                self.assertEqual(get('--multi_svd_aggregation'), tail.FILL)
                self.assertEqual(get('--multi_train_shuffle_mode'), 'legacy_global')
                self.assertEqual(get('--multi_warmup_rounds'), '0')
                self.assertEqual(get('--multi_'+('cnn' if cnn_case else 'resnet')+'_local_warmup_rounds'), '40')
                self.assertEqual(float(get('--multi_clip_mse_lambda')), 1.)
                self.assertEqual(get('--data-subdir'), 'dir_'+get('--data-expected-alpha'))
                for key in ('-sfn','--run_log_dir','--h5_result_root','--final-model-root'):
                    self.assertNotIn(get(key), roots)
                    roots.add(get(key))
