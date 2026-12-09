"""Shared local rank schedules for aligned capacity stages."""
from contextlib import ExitStack, contextmanager


class WeightedRankSchedule:
    """Allocate optimizer steps by the additional factor parameters at each stage."""

    def __init__(self, client, layers, parameters_per_rank, batch_count, optimizer,
                 prefix_attribute, stage_field, *, mode='staged_weighted_frozen'):
        from utils.multi_fc1_rank import batch_plan

        if mode not in ('staged_weighted', 'staged_weighted_frozen'):
            raise ValueError('Joint rank schedules require a weighted staged mode')
        freeze_prefix = mode == 'staged_weighted_frozen'
        for group in optimizer.param_groups:
            if group['momentum'] or group['weight_decay']:
                raise ValueError('Rank schedules require zero momentum and weight decay')
        self.layers = layers
        self.prefix_attribute = prefix_attribute
        self.stage_field = stage_field
        args = client.args
        rates = args.multi_svd_effective_ratios
        assigned = {rates[level] for level in args.multi_svd_effective_assignment if rates[level] <= client.rank_rate}
        ranks = list(dict.fromkeys(tuple(max(1, round(rate * layer.max_rank)) for layer in self.layers.values())
                                  for rate in sorted(assigned)))
        if ranks[-1] != tuple(layer.rank for layer in self.layers.values()):
            raise RuntimeError('Final rank stage does not match assigned ranks')
        cost = [sum(rank * size for rank, size in zip(stage, parameters_per_rank))
                for stage in ranks]
        budget, counts = batch_plan(mode, cost, client.local_epochs * batch_count, seed=0)
        self.plan = {size: dict(zip(self.layers, stage)) for size, stage in zip(cost, ranks)}
        self.plan[0] = dict.fromkeys(self.layers, 0)
        self.budget = budget
        self.stages = []
        self.stage_by_cost = {}
        previous_size = frozen_size = done = 0
        for size, count in zip(cost, counts):
            stage = dict(first_step=done+1 if count else None, last_step=done+count if count else None,
                         batch_count=count, actual_batches=0, sample_visits=0, new_factor_parameters=size-previous_size,
                         active_ranks=self.plan[size], frozen_prefix_ranks=self.plan[frozen_size])
            self.stages.append(stage)
            self.stage_by_cost[size] = stage
            previous_size = size
            if count:
                if freeze_prefix:
                    frozen_size = size
                done += count

    @contextmanager
    def batch(self, step):
        active, frozen = (self.plan[size] for size in self.budget[step])
        with ExitStack() as stack:
            for path, layer in self.layers.items():
                if active[path] == layer.rank and not frozen[path]:
                    continue
                setattr(layer, self.prefix_attribute, (active[path], frozen[path]))
                stack.callback(delattr, layer, self.prefix_attribute)
            yield

    def observe(self, step, samples, ce):
        stage = self.stage_by_cost[self.budget[step][0]]
        stage['actual_batches'] += 1
        stage['sample_visits'] += samples

    def fields(self, steps):
        if steps != len(self.budget) or any(s['actual_batches'] != s['batch_count'] for s in self.stages):
            raise RuntimeError('Actual SGD batches do not match the rank-stage budget')
        return {self.stage_field: self.stages}
