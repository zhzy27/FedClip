"""A margin loss with additional gradients limited to the .37-to-.90 CNN factor tails."""
import math

import torch

from utils.multi_cnn_prefix_eval import FULL_RATE, PREFIX_RATE, prefix_ranks, use_factor_prefix
from utils.multi_fc1_rank import uses_joint_schedule
from utils.multi_group_svd import DEFAULT_FACTORIZED_LAYERS, factorized_layers


def add_arguments(parser):
    parser.add_argument('--multi_cnn_tail_protect_lambda', type=float, default=0.,
                        help='Weight of the tail-only margin loss; zero keeps the original training path')
    parser.add_argument('--multi_cnn_tail_protect_margin', type=float, default=0.,
                        help='Upper bound on the full-width true-class margin targeted by the prefix')


def enabled(args):
    return getattr(args, 'multi_cnn_tail_protect_lambda', 0.) > 0


def validate(args):
    for option in ('multi_cnn_tail_protect_lambda', 'multi_cnn_tail_protect_margin'):
        value = getattr(args, option, 0.)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'{option} must be finite and nonnegative')
    if enabled(args) and (args.algorithm != 'FedMultiGroupProj' or args.model_family != 'Decom_CNN-5-512'
            or not getattr(args, 'multi_svd', False) or args.num_server_models != 1
            or not getattr(args, 'multi_avg_proto_ablation', False)
            or not uses_joint_schedule(args) or args.multi_fc1_local_mode != 'staged_weighted'
            or factorized_layers(args) != DEFAULT_FACTORIZED_LAYERS):
        raise ValueError('CNN tail protection requires the K1 low-rank CNN with all three layers scheduled by staged_weighted')


def protocol(args):
    return dict(weight=args.multi_cnn_tail_protect_lambda, margin=getattr(args, 'multi_cnn_tail_protect_margin', 0.),
                client_rank_rate=FULL_RATE, prefix_rank_rate=PREFIX_RATE, active_stage='last rank stage',
                layers=list(DEFAULT_FACTORIZED_LAYERS), reduction='mean over all batch samples',
                gradient_scope='U columns and V rows after the prefix, applied before global clipping')


def _true_margin(logits, labels):
    labels = labels[:, None]
    true = logits.gather(1, labels).squeeze(1)
    wrong = logits.scatter(1, labels, -torch.inf).amax(dim=1)
    return true-wrong


def margin_loss(prefix_logits, full_logits, labels, margin):
    """Return the protection loss and both sample counts as device tensors."""
    prefix_margin = _true_margin(prefix_logits.detach(), labels)
    prefix_correct = prefix_margin > 0
    deficit = prefix_margin.clamp(max=margin)-_true_margin(full_logits, labels)
    triggers = prefix_correct & (deficit.detach() > 0)
    loss = torch.where(triggers, deficit, 0.).mean()
    return loss, prefix_correct.sum(), triggers.sum()


class TailProtection:
    """Observe the prefix and add only selected tail gradients to the ordinary backward pass."""

    def __init__(self, client, model, schedule):
        self.model = model
        self.weight = client.args.multi_cnn_tail_protect_lambda
        self.margin = getattr(client.args, 'multi_cnn_tail_protect_margin', 0.)
        self.steps = self.samples = self.correct = self.triggers = 0
        self.loss_sum = 0.
        self.stage = schedule.stages[-1] if client.rank_rate == FULL_RATE else None
        if self.stage is None or self.stage['first_step'] is None:
            return
        self.layers = schedule.layers
        self.ranks = prefix_ranks(self.layers)
        self.factors, self.slices = [], []
        for name, layer in self.layers.items():
            rank = self.ranks[name]
            self.factors.extend((layer.conv_u, layer.conv_v) if name == 'conv2' else (layer.weight_u, layer.weight_v))
            self.slices.extend(((slice(None), slice(rank, None)), (slice(rank, None), slice(None))))

    def active(self, step):
        return (self.stage is not None and self.stage['first_step'] is not None
                and self.stage['first_step'] <= step+1 <= self.stage['last_step'])

    @torch.no_grad()
    def prefix_forward(self, inputs):
        with use_factor_prefix(self.layers, self.ranks):
            logits = self.model(inputs)
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite training prefix logits')
        return logits

    def gradients(self, prefix_logits, full_logits, labels):
        loss, correct, triggers = margin_loss(prefix_logits, full_logits, labels, self.margin)
        self.steps += 1
        self.samples += len(labels)
        self.correct += int(correct)
        count = int(triggers)
        self.triggers += count
        self.loss_sum += float(loss.detach())*len(labels)
        if count == 0:
            return None
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite CNN tail protection loss')
        return torch.autograd.grad(loss, self.factors, retain_graph=True)

    @torch.no_grad()
    def add_gradients(self, gradients):
        for param, tail, gradient in zip(self.factors, self.slices, gradients):
            param.grad[tail].add_(gradient[tail], alpha=self.weight)

    def fields(self):
        mean = self.loss_sum/self.samples if self.samples else 0.
        return dict(tail_protect_lambda=self.weight, tail_protect_margin=self.margin,
                    tail_protect_stage_steps=self.steps, tail_protect_sample_visits=self.samples,
                    tail_protect_prefix_correct=self.correct, tail_protect_triggers=self.triggers,
                    tail_protect_trigger_rate=self.triggers/self.samples if self.samples else 0.,
                    raw_tail_protect_loss=mean, weighted_tail_protect_loss=self.weight*mean)
