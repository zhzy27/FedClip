"""K real low-rank tasks per client; recovered uploads are separate CPU tensors."""
import copy
from pathlib import Path
import time

import torch

from flcore.clients.clientMultiGroupProj import clientMultiGroupProj
from flcore.clients.clientTargetProj import clientTargetProj
from utils.multi_group_svd import recover_parameters, distance_squared, model_capacity, client_payload


@torch.no_grad()
def copy_local_buffers(source, target):
    for name, buffer in source.named_buffers():
        parent, _, leaf = name.rpartition('.')
        module = target.get_submodule(parent) if parent else target
        if leaf in module._buffers:
            if module._buffers[leaf].shape != buffer.shape:
                raise ValueError(f'Local buffer shape changed at SVD download: {name}')
            module._buffers[leaf].copy_(buffer)
        else:
            module.register_buffer(leaf, buffer.detach().clone())


class clientMultiGroupSVD(clientMultiGroupProj):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.capacity_level = self.args.multi_svd_effective_assignment[self.id]
        self.rank_rate = self.args.multi_svd_effective_ratios[self.capacity_level]
        self.full_uploads, self.download_starts, self.capacity_metadata = [], [], []

    @torch.no_grad()
    def initialize_untrained(self, download):
        """Initial prediction only, without a download receipt, optimizer or upload."""
        from common.experiment import rng_state, set_rng
        if download.loop != 0 or self.download_round is not None or self.id in download.selected:
            raise RuntimeError('Initial prediction only applies to unselected R1 clients')
        state = rng_state()
        try:
            model = copy.deepcopy(download.mother)
            model.decom_larger_model(self.rank_rate, svd_providers=download.providers)
            model.ratio_LR = self.rank_rate
            self.model = model.to(self.device)
            self.model_set, self.optimizer_set = [self.model], []
            self.capacity_metadata = [dict(capacity_level=self.capacity_level,
                **model_capacity(self.model, dict(download.mother.named_parameters())))]
        finally:
            set_rng(state)

    @torch.no_grad()
    def set_parameters(self, servers, loop_round, *, fc1_svd=None, resnet_download=None, tail_download=None, pair=None):
        if len(servers) != self.K:
            raise ValueError('Incomplete K-model SVD download')
        from utils.cnn512_reporting import model_digest
        from utils import multi_group_head as heads
        from utils import multi_fc1_tail_scale as tail_scale
        from utils import multi_svd_spectral as spectral
        from utils import multi_svd_five_round as five
        saved=heads.begin_download(self,loop_round) if heads.enabled(self.args) else None
        models, optimizers, starts, metadata = [], [], [], []
        tick = time.perf_counter()
        tail_receipts=[]
        spectral_receipts=[]
        observations=[]
        for column, server in enumerate(servers):
            # One real legacy decomposition of this column's actual mother.
            model = copy.deepcopy(server)
            if tail_download is not None:
                model.decom_larger_model(self.rank_rate, svd_providers=tail_download.providers)
            elif resnet_download is not None:
                resnet_download.decompose(model, self.rank_rate)
            elif fc1_svd is not None:
                model.decom_larger_model(self.rank_rate, fc1_svd_provider=fc1_svd)
            elif five.enabled(self.args):
                observation={}
                spectral_receipts.extend(spectral.decompose(model,self.rank_rate,self.args,self.id,column,loop_round,observation=observation))
                observations.append(observation)
            elif spectral.enabled(self.args):
                spectral_receipts.extend(spectral.decompose(model,self.rank_rate,self.args,self.id,column,loop_round))
            elif tail_scale.enabled(self.args):
                tail_receipts.append(tail_scale.decompose(model,self.rank_rate,self.args,self.id,column,loop_round))
            elif pair is not None:
                model.decom_larger_model(self.rank_rate, svd_observers=pair.observers())
            else:
                model.decom_larger_model(self.rank_rate)
            # Legacy decom_larger_model rebuilds modules but does not set this
            # flag. F and recover_larger_model rely on the ACTUAL local rate.
            model.ratio_LR = self.rank_rate
            model = model.to(self.device)  # Legacy decomposition constructors allocate new CPU modules.
            copy_local_buffers(self.model_set[column], model)
            if heads.enabled(self.args):heads.finish_download(self,model,column,server,saved,loop_round)
            optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                                        lr=self.learning_rate, momentum=0., weight_decay=0.)
            # Optional observations restore RNG: their constructor/recovery
            # randomness never changes real download or subsequent SGD streams.
            start = recover_parameters(model) if self.args.multi_svd_diagnostics else None
            if start is not None and heads.enabled(self.args):
                excluded=set(heads.split(model)[1]);start={n:p for n,p in start.items() if n not in excluded}
            full = dict(server.named_parameters())
            models.append(model); optimizers.append(optimizer); starts.append(start)
            metadata.append(dict(capacity_level=self.capacity_level, **model_capacity(model, full)))
            from utils.multi_helper_head import requested as frozen_helper_requested
            if frozen_helper_requested(self.args):
                metadata[-1].update(stored_parameter_count=sum(p.numel() for p in model.parameters()),
                    effective_head_update='frozen' if getattr(model,'_multi_helper_head_frozen',False) else 'train')
        self.model_set, self.optimizer_set = models, optimizers
        self.model = models[0]
        self.download_starts, self.capacity_metadata = starts, metadata
        self.download_servers = servers
        self.download_hashes = [model_digest(m) for m in servers]
        if tail_receipts:tail_scale.bind_receipts(self,tail_receipts)
        if spectral_receipts:spectral.bind(self,spectral_receipts,loop_round)
        self.full_uploads = [None] * self.K
        self.download_round, self.upload_round = loop_round, None
        from utils.multi_group_kd_options import requested
        if requested(self.args):
            self.kd_download_local_states=None
            if self.args.multi_kd_lambda>0 and self.K>1 and loop_round>0:
                from utils.head_snapshot import tensor_fingerprint
                self.kd_download_local_states=[tensor_fingerprint(m.state_dict()) for m in models]
        from utils.multi_group_proto_options import requested as proto_requested,active_round,uses_prototypes
        if proto_requested(self.args):
            self.proto_banks=None;self.proto_receipt=None;self.proto_download_local_states=None
            if active_round(self.args,loop_round) and uses_prototypes(self.args):
                from utils.head_snapshot import tensor_fingerprint
                self.proto_download_local_states=[tensor_fingerprint(m.state_dict()) for m in models]
        self.download_seconds = time.perf_counter() - tick
        if five.enabled(self.args):five.after_download(self,observations[0],loop_round)

    def train(self):
        if getattr(self.args,'multi_last_epoch_protocol',False):
            from utils.multi_last_epoch_proto import train
            from utils.multi_helper_head import requested,training_state
            if requested(self.args):
                with training_state(self):return train(self)
            return train(self)
        if getattr(self.args,'multi_avg_proto_ablation',False):
            from utils.single_avg_proto import train
            return train(self)
        if self.download_round is None or self.upload_round == self.download_round:
            raise RuntimeError('Require one fresh K-column SVD download; duplicate training refused')
        if len(self.model_set) != self.K or len(self.optimizer_set) != self.K:
            raise RuntimeError('Require exactly K low-rank models and K current optimizers')
        from utils.cnn512_reporting import model_digest
        if self.download_hashes != [model_digest(m) for m in self.download_servers]:
            raise RuntimeError('Full downloaded mother changed before local training')
        loader, started, records = self.load_train_data(), time.perf_counter(), []
        from utils.multi_group_kd_options import requested
        kd=None
        if requested(self.args):
            from utils.multi_group_kd import Session
            kd=Session(self,loader)
            loader=kd.indexed_loader(loader)
        from utils.multi_group_proto_options import requested as proto_requested
        proto=None
        if proto_requested(self.args):
            from utils.multi_group_proto import Session as ProtoSession
            proto=ProtoSession(self)
        for column, (model, optimizer) in enumerate(zip(self.model_set, self.optimizer_set)):
            parameters = [p for p in model.parameters() if p.requires_grad]
            if [id(p) for p in parameters] != [id(p) for g in optimizer.param_groups for p in g['params']]:
                raise RuntimeError('SVD optimizer is bound to stale parameters')
            model.train()
            tick, ce_sum, f_sum, visits, steps = time.perf_counter(), 0., 0., 0, 0
            if kd is not None:raw_sum=kd_sum=total_sum=0.
            if proto is not None:
                proto_raw=proto_weighted=proto_total=0.;proto_valid=0
                proto.begin_column()
            for _ in range(self.local_epochs):
                for batch in loader:
                    if kd is not None and kd.active:x,y,indices=batch
                    else:x,y=batch
                    x, y = x.to(self.device), y.to(self.device)
                    optimizer.zero_grad()
                    if proto is not None and proto.active:
                        ce,weighted_f,raw_proto,weighted_proto,nvalid=proto.objective(column,model,x,y)
                        loss=ce+weighted_f+weighted_proto
                        proto_raw+=float(raw_proto.detach())*len(y);proto_weighted+=float(weighted_proto.detach())*len(y);proto_valid+=nvalid
                    elif kd is not None and kd.active and column==kd.assigned:
                        ce,weighted_f,raw,weighted_kd=kd.objective(model,x,y,indices)
                        loss=ce+weighted_f+weighted_kd
                        raw_sum+=float(raw.detach())*len(y);kd_sum+=float(weighted_kd.detach())*len(y)
                    else:
                        ce, weighted_f = clientTargetProj._objective(self, model, x, y)
                        loss = ce + weighted_f
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite heterogeneous multi-group CE/F')
                    loss.backward()
                    cap = self.args.local_grad_clip
                    if cap is not None and cap > 0:
                        norm=torch.nn.utils.clip_grad_norm_(parameters, cap, error_if_nonfinite=True)
                        if proto is not None:proto.observe_clip(norm,cap)
                    optimizer.step()
                    ce_sum += ce.item() * len(y); f_sum += float(weighted_f.detach()) * len(y)
                    if kd is not None:total_sum+=float(loss.detach())*len(y)
                    if proto is not None:proto_total+=float(loss.detach())*len(y)
                    visits += len(y); steps += 1
            if str(self.device).startswith('cuda'):
                torch.cuda.synchronize(self.device)
            train_seconds = time.perf_counter() - tick
            # Recover ONCE for upload, with RNG restored and no modification of
            # the saved ordinary low-rank prediction model or its buffers/modes.
            tick = time.perf_counter()
            self.full_uploads[column] = recover_parameters(model)
            full = self.full_uploads[column]
            base = dict(self.download_servers[column].named_parameters())
            # This check applies even when optional distance logging is off.
            if full.keys() != base.keys() or any(full[n].shape != base[n].shape for n in base):
                raise ValueError('Recovered upload is incompatible with the full mother')
            distances = {}
            if self.args.multi_svd_diagnostics:
                start = self.download_starts[column]
                for key, left, right in (('svd_truncation', start, base),
                    ('local_training_recovered', full, start), ('global_delta', full, base)):
                    squared = distance_squared(left, right)
                    distances[key + '_squared_norm'] = squared
                    distances[key + '_norm'] = squared ** .5
            self.download_starts[column] = None  # No per-round history of full anchors.
            torch.save(client_payload(self, column), Path(self.save_folder_name)/f'Client_{self.id}_model_{column}.pt')
            records.append(dict(client_id=self.id, model_id=column, local_epochs=self.local_epochs,
                train_batches=steps, processed_train_samples=visits, ce_loss=ce_sum/visits,
                regularization_loss=f_sum/visits, proximal_loss=0., train_seconds=train_seconds,
                upload_recovery_checkpoint_seconds=time.perf_counter()-tick,
                capacity_level=self.capacity_level, rank_rate=self.rank_rate,
                trainable_parameter_count=self.capacity_metadata[column]['trainable_parameter_count'],
                recovered_parameter_count=self.capacity_metadata[column]['recovered_parameter_count'],
                **(kd.fields(column,raw_sum,kd_sum,total_sum,visits) if kd is not None else {}),
                **(proto.fields(column,proto_raw,proto_weighted,proto_total,proto_valid,visits) if proto is not None else {}),
                **distances))
            print(f'[MultiSVDLocal] client={self.id} model={column} rate={self.rank_rate} '
                  f'CE={ce_sum/visits:.8g} weighted_F={f_sum/visits:.8g} steps={steps} visits={visits} '
                  f'distances={distances}')
            if kd is not None:
                print(f'[OnlineKD] client={self.id} model={column} assigned={kd.assigned} '
                      f'mode={records[-1]["kd_effective_mode"]} reason={records[-1]["kd_disabled_reason"]} '
                      f'raw_KL={raw_sum/visits:.8g} weighted_KD={kd_sum/visits:.8g}')
            if proto is not None:
                print(f'[MultiAuxLocal] client={self.id} column={column} active={proto.active} '
                      f'loss={proto.kind} feature={proto.feature} prototypes={proto.active and proto.anchored} '
                      f'raw={proto_raw/visits:.8g} weighted={proto_weighted/visits:.8g} valid={proto_valid}/{visits}')
        if kd is not None:kd.finish()
        if proto is not None:proto.finish()
        self.train_stats, self.upload_round = records, self.download_round
        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += time.perf_counter()-started

    def full_upload_parameters(self, column, device=None):
        if self.upload_round != self.download_round or not self.full_uploads or self.full_uploads[column] is None:
            raise RuntimeError('Recovered upload is absent or stale')
        values = self.full_uploads[column]
        return values if device is None else {n: p.to(device) for n, p in values.items()}
