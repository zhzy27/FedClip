import copy
from pathlib import Path
import shlex
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from flcore.trainmodel.models import FactorizedConv, FactorizedLinear, Hyper_CNN_512
from test_multi_cnn_prefix_eval import config
from utils import multi_cnn_epoch_eval as epoch
from utils import multi_cnn_local_strategy as local
from utils.multi_group_proto import Features


class CNNRankBandTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_scaled_factorized_outputs_bias_and_gradients(self):
        for layer, inputs, convolution in (
            (FactorizedLinear(4, 5, 1.), torch.randn(2, 4), False),
            (FactorizedConv(2, 3, 2/3, padding=1, bias=True), torch.randn(2, 2, 6, 6), True),
        ):
            with self.subTest(convolution=convolution):
                layer, inputs = layer.double(), inputs.double()
                u, v = local.factor_parameters('conv2' if convolution else 'fc1', layer)
                bounds = [1, 2, layer.rank]
                coefficients = u.new_ones(2).requires_grad_()
                native, reg = layer(inputs), layer.frobenius_loss()
                local.attach_band_values(layer, bounds, coefficients)
                self.assertTrue(torch.equal(native, layer(inputs)))
                with torch.no_grad():
                    coefficients.copy_(u.new_tensor([.7, 1.4]))
                weights = torch.cat((coefficients.new_ones(1), coefficients[:1],
                                     coefficients[1:].expand(layer.rank-2)))
                matrix = (u * weights) @ v
                if convolution:
                    matrix = matrix.reshape(3, 3, 2, 3).permute(0, 2, 1, 3)
                    expected = F.conv2d(inputs, matrix, layer.bias, padding=1)
                else:
                    expected = F.linear(inputs, matrix, layer.bias)
                weighted = layer(inputs)
                torch.testing.assert_close(weighted, expected)
                self.assertTrue(torch.equal(layer.frobenius_loss(), reg))
                params = (u, v, layer.bias, coefficients)
                for observed, direct in zip(torch.autograd.grad(weighted.square().sum(), params),
                                            torch.autograd.grad(expected.square().sum(), params)):
                    torch.testing.assert_close(observed, direct)
                self.assertTrue(torch.equal(layer(torch.zeros_like(inputs)), native.new_zeros(native.shape)
                    + layer.bias.reshape((1, -1, 1, 1) if convolution else (1, -1))))
                with local.unit_bands(layer):
                    self.assertTrue(torch.equal(native, layer(inputs)))
                self.assertTrue(torch.equal(weighted, layer(inputs)))

    def test_private_band_state_and_raw_checkpoint(self):
        args = config(multi_cnn_local_strategy='band_persistent', local_grad_clip=10.)
        model = Hyper_CNN_512(num_classes=100, ratio_LR=.9, hidden_width=64)
        def bands(net):
            return {name: local.coverage_rows({0: 1, 1: net.get_submodule(name).rank}, {0: 3, 1: 2})
                    for name in local.DEFAULT_FACTORIZED_LAYERS}

        client = SimpleNamespace(id=1, download_round=0, learning_rate=.005, args=args)
        state = local.BandState(client, model, bands(model), None)
        saved = copy.deepcopy(model.state_dict())
        self.assertEqual(len(state.params), 3)
        snapshots = [v.detach().clone() for v in state.params]
        for v in state.params:
            v.grad = torch.full_like(v, 1000.)
        state.step()
        state.after_epoch(1)
        self.assertTrue(all(torch.equal(v, torch.full_like(v, .5)) for v in state.params))
        self.assertEqual([r['lower_limit_steps'] for r in state.rows], [1]*3)
        self.assertTrue(all(not torch.equal(a,b) for a,b in zip(state.params,snapshots)))
        self.assertTrue(all(torch.equal(saved[k], v) for k, v in model.state_dict().items()))
        target = Hyper_CNN_512(num_classes=100, ratio_LR=.9, hidden_width=64)
        target.load_state_dict(saved)
        local.restore_checkpoint(target, {local.KEY: state.checkpoint(), 'client_id':1, 'completed_train_count':1})
        inputs = torch.randn(3,3,32,32)
        self.assertTrue(torch.equal(target(inputs), model(inputs)))
        client.download_round = 1
        next_state = local.BandState(client, target, bands(target), state)
        self.assertTrue(all(torch.equal(a,b) and a is not b for a,b in zip(state.params,next_state.params)))
        with self.assertRaisesRegex(ValueError, 'same client'):
            local.BandState(SimpleNamespace(**dict(vars(client),id=2)), target, bands(target), state)
        client.args = config(multi_cnn_local_strategy='band_reset', local_grad_clip=10.)
        reset = local.BandState(client, target, bands(target), state)
        self.assertTrue(all(torch.equal(v, torch.ones_like(v)) for v in reset.params))

    def test_tail_clip_against_independent_loss_gradients(self):
        model = Hyper_CNN_512(num_classes=100, ratio_LR=.9, hidden_width=64).double()
        layers = {n:model.get_submodule(n) for n in local.DEFAULT_FACTORIZED_LAYERS}
        bands = {n:local.coverage_rows({0:2,1:5,2:m.rank}, {0:3,1:2,2:5}) for n,m in layers.items()}
        self.assertTrue(all([b['coverage'] for b in rows]==[1.,.7,.5] for rows in bands.values()))
        clip = local.TailClip(model,bands,1.)
        x, y = torch.randn(2,3,32,32,dtype=torch.float64), torch.tensor([2,3])
        with Features(model, 'base_output') as observed:
            logits = model(x)
            auxiliary = observed.get().square().mean()
        ce, f = F.cross_entropy(logits,y), .001*model.frobenius_decay()
        params = list(model.parameters())
        ce_grad, f_grad, clip_grad = [torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
                                     for term in (ce,f,auxiliary)]
        extra = clip.extra(auxiliary)
        self.assertTrue(all(p.grad is None for p in params))
        (ce+f+auxiliary).backward()
        baseline = {p:p.grad.clone() for p in params}
        clip.add(extra,1,sample=True)
        scales = {}
        for name, layer in layers.items():
            u,v=local.factor_parameters(name, layer)
            gain=u.new_tensor([1.,1.,1.3,1.3,1.3]+[1.5]*(layer.rank-5))
            scales.update({u:gain, v:gain[:,None]})
        for p,a,b,c in zip(params,ce_grad,f_grad,clip_grad):
            if p not in scales:
                self.assertTrue(torch.equal(p.grad,baseline[p]))
            else:
                torch.testing.assert_close(p.grad,a+b+scales[p]*c, rtol=2e-5, atol=2e-7)
        norm = torch.nn.utils.clip_grad_norm_(params,10.)
        clip.observe_clip(norm,10.)
        self.assertEqual(len(clip.diagnostics()),9)
        self.assertTrue(all(r['extra_gradient_norm']==0 for r in clip.diagnostics() if not r['start']))

    def test_round_configuration_and_formal_command_parity(self):
        configured = config(multi_cnn_epoch_eval_rounds='1,10')
        self.assertTrue(epoch.selected(configured,0,0))
        self.assertFalse(epoch.selected(configured,1,0))
        with self.assertRaisesRegex(ValueError,'Unit-band'):
            config(multi_cnn_epoch_eval_rounds='1',multi_cnn_band_unit_eval=1)
        with self.assertRaisesRegex(ValueError,'full local mode'):
            config(multi_cnn_local_strategy='band_reset',multi_cnn_schedule_layers='all_factorized',
                   multi_fc1_local_mode='staged_weighted')
        system = Path(__file__).resolve().parents[1]/'system'
        def commands(file):
            return [shlex.split(line.strip()[1:-1]) for line in (system/file).read_text().splitlines()
                    if line.lstrip().startswith('"')]
        original = commands('cnn_tail_fill_prefix_commands.sh')[0]
        jobs = commands('cnn_tail_fill_local_commands.sh')
        self.assertEqual(len(jobs),4)
        for i, job in enumerate(jobs):
            self.assertEqual(job[3:5],['-did',str(i)])
            self.assertEqual(job[job.index('--multi_cnn_local_strategy')+1],local.MODES[i])
            self.assertEqual(job[job.index('--multi_cnn_band_unit_eval')+1], '1' if i in (1,2) else '0')
            self.assertEqual(job[job.index('--multi_cnn_epoch_eval_rounds')+1], '1,5,10,20,30,40,50,60,70,80,90,100')
            filtered=job[:job.index('--multi_cnn_local_strategy')]
            for flag in ('-did','-exp_name','-sfn','--run_log_dir','--h5_result_root','--final-model-root'):
                index=original.index(flag)+1
                filtered[index]=original[index]
            self.assertEqual(filtered,original)

    def test_epoch_summary_sample_weighting_and_duplicates(self):
        rows = [dict(experiment='test',completed_train_count=50,epoch=e,client_id=c,
                     capacity_level=c,rank_rate=.15+.1*c,correct=2+e,test_samples=10+c*10,
                     test_ce=2-.1*e+c) for c in (0,1) for e in range(6)]
        result = epoch.aggregate_tests(rows)
        all_start = next(r for r in result if r['cohort']=='all' and not r['epoch'])
        self.assertEqual(all_start['accuracy'],4/30)
        self.assertEqual(all_start['test_ce'],80/30)
        deltas=epoch.summarize_deltas(result)
        self.assertEqual(len(deltas),12)
        self.assertTrue(all(r['accuracy_up']==1 and r['test_ce_down']==1 for r in epoch.direction_counts(deltas)))
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            epoch.aggregate_tests(rows+rows[:1])
