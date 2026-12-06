"""Model geometry, dataset audits and cache provenance for the K1 CNN."""
from pathlib import Path
import pickle
import shlex
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch

from test_single_avg_proto import options
from common.client_data import audit_image_clients
from common.experiment import write_json
from common.image_specs import IMAGE_SPECS
from utils import multi_clip_alignment as clip_alignment, multi_group_svd as svd


def cnn_args(dataset, **changes):
    args = dict(dataset=dataset, num_classes=IMAGE_SPECS[dataset].num_classes, cnn_hidden_width=16,
                class_per_client=8, multi_svd_init='dense', multi_proto_mode='none', multi_proto_lambda=0.,
                multi_proto_target_type='fixed_norm')
    args.update(changes)
    return options(**args)


class K1CNNImageDatasetsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_geometry_int_ranks_and_strict_reload(self):
        for dataset, fc1_input in [('Cifar100', 800), ('Cifar10', 800), ('TinyImagenet', 5408)]:
            args = cnn_args(dataset)
            spec = svd.k1_cnn_image_spec(args)
            mother = svd.initial_model(args)
            with self.subTest(dataset=dataset), torch.no_grad(), tempfile.TemporaryDirectory() as temp:
                self.assertEqual(mother.fc1.in_features, fc1_input)
                mother.decom_larger_model(.5)
                mother.ratio_LR = .5
                self.assertEqual(mother.fc1.rank, 8)
                x = torch.randn(2, *spec.image_shape)
                logits = mother(x)
                self.assertEqual(logits.shape, (2, spec.num_classes))
                payload = svd.model_spec(args, .5, mother)
                payload['state_dict'] = mother.state_dict()
                path = Path(temp) / 'client.pt'
                torch.save(payload, path)
                restored, _ = svd.load_checkpoint(path)
                self.assertTrue(torch.equal(restored(x), logits))

    def test_model_scope(self):
        with self.assertRaisesRegex(ValueError, 'TinyImagenet requires -ncl 200'):
            cnn_args('TinyImagenet', num_classes=100)
        with self.assertRaisesRegex(ValueError, 'RGB32 CIFAR-100'):
            cnn_args('Cifar10', num_server_models=2, multi_avg_proto_ablation=False)
        with self.assertRaisesRegex(ValueError, 'RGB32 CIFAR-100'):
            cnn_args('TinyImagenet', model_family='Decom_resnet8_5', cnn_hidden_width=2000)

    def test_partition_uses_config_and_decoded_shape(self):
        with tempfile.TemporaryDirectory() as temp:
            rng = np.random.default_rng(13)
            for suffix, partition in [('sample-a', 'pat'), ('sample-b', 'dir')]:
                directory = Path(temp) / 'TinyImagenet' / suffix
                directory.mkdir(parents=True)
                config = dict(num_classes=200, num_clients=1, partition=partition, class_per_client=2, alpha=.3)
                write_json(directory/'config.json', config)
                for split in ('train', 'test'):
                    (directory/split).mkdir()
                    np.savez(directory/split/'0.npz', data=dict(x=rng.random((2,3,64,64), dtype=np.float32),
                                                              y=np.array([7,199])))
                args = SimpleNamespace(dataset='TinyImagenet', data_root=temp, data_subdir=suffix,
                                       algorithm='FedMultiGroupProj', cnn512_control=True, num_classes=200,
                                       num_clients=1, data_expected_partition=partition,
                                       data_expected_alpha=.3 if partition=='dir' else None, class_per_client=2)
                summary = audit_image_clients(args, IMAGE_SPECS['TinyImagenet'])
                self.assertEqual(summary['partition_verification']['partition'], partition)
                with self.assertRaisesRegex(ValueError, 'expected images with shape'):
                    audit_image_clients(args)
                if partition == 'dir':
                    args.data_expected_alpha = .5
                    with self.assertRaisesRegex(ValueError, 'alpha'):
                        audit_image_clients(args, IMAGE_SPECS['TinyImagenet'])
                else:
                    args.class_per_client = 1
                    with self.assertRaisesRegex(ValueError, 'class_per_client'):
                        audit_image_clients(args, IMAGE_SPECS['TinyImagenet'])

    def test_cache_shape_and_mapping_are_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            mapping = {f'n{i:08d}': i for i in range(200)}
            data = dict(config={'class_to_idx': mapping}, config_path='config.json', directory=temp)
            raw = base/'legacy.pt'
            torch.save(dict(text_features=torch.ones(200,512)), raw)
            args = cnn_args('TinyImagenet', multi_clip_mse_lambda=1., multi_clip_text_cache=str(raw),
                            multi_proto_feature='base_output')
            with self.assertRaisesRegex(ValueError, 'WNID'):
                clip_alignment.cache_for_dataset(args, data)
            correct = base/'correct.pt'
            features = torch.randn(200,512)
            torch.save(dict(text_features=features, dataset='TinyImagenet', class_to_idx=mapping), correct)
            args.multi_clip_text_cache = str(correct)
            table, receipt = clip_alignment.cache_for_dataset(args, data)
            self.assertTrue(torch.equal(table, features))
            self.assertEqual(receipt['mapping_sha256'], clip_alignment.mapping_sha256(mapping))
            reordered = {key: (idx+1)%200 for key,idx in mapping.items()}
            with self.assertRaisesRegex(ValueError, 'label mapping differs'):
                clip_alignment.cache_for_dataset(args, dict(data, config={'class_to_idx': reordered}))
            args.num_classes = 10
            with self.assertRaisesRegex(ValueError, r'\[10, 512\]'):
                clip_alignment.cache_for_dataset(args, data)

    def test_cifar10_cache_without_metadata_is_not_assumed_to_be_standard(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            raw = directory/'rawdata/cifar-10-batches-py'
            raw.mkdir(parents=True)
            mapping = clip_alignment.CIFAR10_CLASS_TO_IDX
            (raw/'batches.meta').write_bytes(pickle.dumps(dict(label_names=list(mapping))))
            cache = directory/'custom.pt'
            torch.save(dict(text_features=torch.ones(10,512)), cache)
            args = cnn_args('Cifar10', multi_clip_text_cache=str(cache))
            data = dict(config={}, config_path=directory/'config.json', directory=directory)
            with self.assertRaisesRegex(ValueError, 'requires dataset and complete class_to_idx'):
                clip_alignment.cache_for_dataset(args, data)
            mapping, source = clip_alignment._partition_mapping(args, data)
            self.assertEqual(mapping, clip_alignment.CIFAR10_CLASS_TO_IDX)
            self.assertIn('batches.meta label_names', source)

    def test_npz_only_tinyimagenet_requires_independent_mapping(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)/'pat_40'
            directory.mkdir()
            mapping = {f'n{i:08d}': i for i in range(200)}
            cache = directory.parent/'anchors.pt'
            torch.save(dict(dataset='TinyImagenet', class_to_idx=mapping, text_features=torch.ones(200,512)), cache)
            args = cnn_args('TinyImagenet', multi_clip_text_cache=str(cache))
            data = dict(config={}, config_path=directory/'config.json', directory=directory)
            with self.assertRaisesRegex(ValueError, 'No independent partition label mapping for TinyImagenet'):
                clip_alignment.cache_for_dataset(args, data)
            path = directory.parent/'shared.mapping.json'
            write_json(path, dict(dataset='TinyImagenet', class_to_idx=mapping,
                                  mapping_sha256=clip_alignment.mapping_sha256(mapping)))
            args.multi_clip_class_mapping = str(path)
            _, receipt = clip_alignment.cache_for_dataset(args, data)
            self.assertIn('--multi_clip_class_mapping', receipt['partition_mapping_source'])
            self.assertEqual(receipt['partition_mapping_sha256'], receipt['mapping_sha256'])
            self.assertTrue(receipt['label_mapping_verified'])
            self.assertFalse(receipt['historical_compatibility'])
            args.multi_clip_class_mapping = None
            data['config']['class_mapping_file'] = '../shared.mapping.json'
            _, receipt = clip_alignment.cache_for_dataset(args, data)
            self.assertIn('config.json class_mapping_file', receipt['partition_mapping_source'])
            data['config']['class_to_idx'] = {key: (idx+1)%200 for key,idx in mapping.items()}
            with self.assertRaisesRegex(ValueError, 'Conflicting partition label mappings'):
                clip_alignment.cache_for_dataset(args, data)

    def test_command_arrays_pair_training_settings(self):
        root = Path(__file__).resolve().parents[1] / 'system'
        for dataset, spec in IMAGE_SPECS.items():
            path = root/f'cnn_k1_{dataset.lower()}_commands.sh'
            rows = [shlex.split(line.strip()[1:-1]) for line in path.read_text().splitlines()
                    if line.lstrip().startswith('"')]
            self.assertEqual(len(rows), 4)
            def values(flag):
                return [row[row.index(flag)+1] for row in rows]
            self.assertEqual(values('-data'), [dataset]*4)
            self.assertEqual(values('-ncl'), [str(spec.num_classes)]*4)
            self.assertEqual(values('--multi_train_shuffle_mode'), ['legacy_global']*4)
            self.assertEqual(values('--multi_clip_mse_lambda'), ['0.0','1.0','1.0','1.0'])
            self.assertEqual(values('--multi_svd_aggregation'), ['full_avg','full_avg','rank_partition','rank_partition'])
            self.assertEqual(values('--multi_fc1_local_mode'), ['full','full','full','staged_equal_frozen'])
            for flag in ('--data-subdir', '-gr', '-ls', '-lbs', '--multi_svd_ratios'):
                self.assertEqual(len(set(values(flag))), 1)
            self.assertEqual(len(set(values('--run_log_dir'))), 4)
            if dataset == 'Cifar100':
                legacy = root/'cnn_k1_cifar100_legacy_commands.sh'
                historical_rows = [shlex.split(line.strip()[1:-1]) for line in legacy.read_text().splitlines()
                                   if line.lstrip().startswith('"')]
                self.assertEqual(rows[0], historical_rows[0])
                for command, old in zip(rows[1:], historical_rows[1:]):
                    self.assertTrue(command[command.index('--multi_clip_text_cache')+1].endswith(
                        'Cifar100_FineLabels_ViT-B-32_a_photo_of_OBJ.pt'))
                    for flag in ('-exp_name', '-sfn', '--run_log_dir', '--h5_result_root', '--final-model-root'):
                        self.assertNotEqual(command[command.index(flag)+1], old[old.index(flag)+1])
