"""Heterogeneous CNN and ResNet capacity, initialization and checkpoint handling."""
import copy
import math
from pathlib import Path
from common.image_specs import IMAGE_SPECS
from utils import multi_resnet_svd as resnet

DEFAULT_RATIOS = (.9, .37, .35, .25, .15)
DEFAULT_FACTORIZED_LAYERS = ('conv2', 'fc1', 'fc2')


def factorized_layers(args):
    if resnet.enabled(args):
        return resnet.factorized_layers(args)
    value = getattr(args, 'multi_svd_factorized_layers', None)
    if value is None:
        return DEFAULT_FACTORIZED_LAYERS
    names = tuple(v.strip() for v in value.split(',')) if isinstance(value, str) else tuple(value)
    if not names or len(set(names)) != len(names) or any(n not in DEFAULT_FACTORIZED_LAYERS for n in names):
        raise ValueError('--multi_svd_factorized_layers needs a nonempty subset of conv2,fc1,fc2 without duplicates or empty entries')
    return tuple(name for name in DEFAULT_FACTORIZED_LAYERS if name in names)


def enabled(args):
    return bool(getattr(args, 'multi_svd', False))


def k1_cnn_image_spec(args):
    if (getattr(args, 'algorithm', None) == 'FedMultiGroupProj' and enabled(args)
            and getattr(args, 'num_server_models', None) == 1
            and getattr(args, 'model_family', None) == 'Decom_CNN-5-512'):
        try:
            return IMAGE_SPECS[args.dataset]
        except KeyError as error:
            raise ValueError('K1 low-rank CNN supports Cifar100, Cifar10 and TinyImagenet') from error
    return None


def k1_image_spec(args):
    if (resnet.enabled(args) and args.model_family == resnet.FAMILY
            and args.algorithm == 'FedMultiGroupProj' and args.num_server_models == 1
            and args.dataset in ('TinyImagenet', 'Cifar100')):
        return IMAGE_SPECS[args.dataset]
    return k1_cnn_image_spec(args)


def hyper_model(args):
    return enabled(args) or bool(getattr(args,'multi_avg_proto_ablation',False))


def add_svd_arguments(parser):
    resnet.add_arguments(parser)
    from utils.multi_fc1_rank import add_options as add_fc1_options
    add_fc1_options(parser)
    parser.add_argument('--multi_svd_factorized_layers', default=None,
                        help='Comma-separated subset of conv2,fc1,fc2; default: all three')
    from utils.multi_svd_five_round import add_options as add_five_options
    add_five_options(parser)
    from utils.multi_svd_spectral import add_options as add_spectral_options
    add_spectral_options(parser)
    from utils.multi_fc1_tail_scale import add_options as add_tail_scale_options
    add_tail_scale_options(parser)
    from utils.multi_rank_partition import add_options
    add_options(parser)
    parser.add_argument('--multi_svd', action='store_true', help='Heterogeneous CNN or ResNet SVD capacities')
    parser.add_argument('--multi_svd_ratios', default=None, help='Comma-separated rank rates in (0,1]; defaults depend on the model family')
    parser.add_argument('--multi_svd_assignment', default=None, help='N capacity-level indices; default client_id modulo number of levels')
    parser.add_argument('--multi_svd_diagnostics', type=int, choices=[0, 1], default=1,
                        help='Observe truncation/local/global distances without changing training RNG')
    parser.add_argument('--multi_svd_init', choices=['dense', 'low_rank_recovered'], default='dense',
                        help='Mother initialization only; dense preserves existing experiments')
    parser.add_argument('--multi_svd_init_rank_rate', type=float, default=.15,
                        help='Random low-rank mother rank rate before original recovery; not inferred from client capacities')
    parser.add_argument('--cnn_hidden_width',type=int,default=2000,
                        help='Hyper_CNN_512 fc1 output / fc2 input width; old default 2000, narrow experiment 1536')


def validate_svd(args):
    width=getattr(args,'cnn_hidden_width',2000)
    if type(width) is not int or width<=0:raise ValueError('cnn_hidden_width must be a positive integer')
    if width!=2000 and getattr(args,'model_family','')!='Decom_CNN-5-512':
        raise ValueError('Nondefault cnn_hidden_width is supported only by Decom_CNN-5-512 / Hyper_CNN_512')
    active = enabled(args)
    resnet.validate(args)
    if factorized_layers(args) != DEFAULT_FACTORIZED_LAYERS and not active:
        raise ValueError('Selective layer factorization requires --multi_svd')
    if not active:
        if getattr(args,'multi_avg_proto_ablation',False):
            if (getattr(args,'multi_svd_ratios',None) is not None or getattr(args,'multi_svd_assignment',None) is not None):
                raise ValueError('Full-model ablation has no client rank assignment; use --multi_svd for low-rank training')
            mode=getattr(args,'multi_svd_init','dense');rate=getattr(args,'multi_svd_init_rank_rate',.15)
            if mode not in ('dense','low_rank_recovered') or not math.isfinite(rate) or not 0<rate<=1:
                raise ValueError('Invalid independent mother initialization')
            if mode=='dense' and rate!=.15:raise ValueError('Nondefault initialization rank requires low_rank_recovered')
            return
        if (getattr(args, 'multi_svd_ratios', None) is not None or getattr(args, 'multi_svd_assignment', None) is not None
                or getattr(args, 'multi_svd_diagnostics', 1) != 1
                or getattr(args, 'multi_svd_init', 'dense') != 'dense'
                or getattr(args, 'multi_svd_init_rank_rate', .15) != .15):
            raise ValueError('SVD capacity/diagnostic options require --multi_svd')
        return
    if args.algorithm != 'FedMultiGroupProj' or (args.model_family != 'Decom_CNN-5-512' and not resnet.enabled(args)):
        raise ValueError('--multi_svd requires FedMultiGroupProj with Decom_CNN-5-512, Decom_resnet18_5 or Decom_resnet8_5')
    if not hasattr(args, 'multi_svd_diagnostics'):
        args.multi_svd_diagnostics = 1
    if args.multi_svd_diagnostics not in (0, 1):
        raise ValueError('multi_svd_diagnostics must be 0 or 1')
    args.multi_svd_init = getattr(args, 'multi_svd_init', 'dense')
    args.multi_svd_init_rank_rate = getattr(args, 'multi_svd_init_rank_rate', .15)
    if args.multi_svd_init not in ('dense', 'low_rank_recovered'):
        raise ValueError('multi_svd_init must be dense or low_rank_recovered')
    if not math.isfinite(args.multi_svd_init_rank_rate) or not 0 < args.multi_svd_init_rank_rate <= 1:
        raise ValueError('multi_svd_init_rank_rate must be finite in (0,1]')
    if args.multi_svd_init == 'dense' and args.multi_svd_init_rank_rate != .15:
        raise ValueError('Nondefault multi_svd_init_rank_rate requires low_rank_recovered; refusing to ignore it')
    if getattr(args, 'multi_warmup_rounds', 0) != 0 or getattr(args, 'multi_group_basis', '') != 'full_weights':
        raise ValueError('SVD v1 requires no warmup and first post-local recovered full_weights grouping')
    if getattr(args, 'target_head_l2_lambda', 0.) != 0:
        raise ValueError('SVD multi-group does not support classifier-specific regularization')
    if args.is_regular not in (0, 1) or not math.isfinite(args.regular_lamda) or args.regular_lamda < 0:
        raise ValueError('SVD requires is_regular=0/1 and finite nonnegative regular_lamda')
    try:
        value = getattr(args, 'multi_svd_ratios', None)
        defaults = resnet.DEFAULT_RATES if resnet.enabled(args) else DEFAULT_RATIOS
        ratios = list(defaults) if value is None else [float(x) for x in (value.split(',') if isinstance(value,str) else value)]
        value = getattr(args, 'multi_svd_assignment', None)
        assignment = ([i % len(ratios) for i in range(args.num_clients)] if value is None else
                      [int(x) for x in value.split(',')] if isinstance(value, str) else list(value))
    except (ValueError, TypeError, ZeroDivisionError) as error:
        raise ValueError('Invalid SVD ratio list or capacity-level assignment') from error
    if not ratios or any(not math.isfinite(r) or not 0 < r <= 1 for r in ratios) or len(set(ratios)) != len(ratios):
        raise ValueError('SVD ratios must be distinct finite values in (0,1]')
    if len(assignment) != args.num_clients or any(type(i) is not int or not 0 <= i < len(ratios) for i in assignment):
        raise ValueError('SVD assignment must contain N valid capacity-level indices')
    if resnet.scheduled_layers(args) and any(ratios[i] == 1. for i in assignment):
        raise ValueError('ResNet rank freezing requires all assigned capacities to be low-rank')
    args.multi_svd_effective_ratios, args.multi_svd_effective_assignment = ratios, assignment


def capacity_protocol(args):
    value=dict(kind='svd_heterogeneous_v1', rank_rates=args.multi_svd_effective_ratios,
        client_level_ids=args.multi_svd_effective_assignment,
        client_rank_rates=[args.multi_svd_effective_ratios[i] for i in args.multi_svd_effective_assignment],
        capacity_fixed_across_models_and_rounds=True, rank_rate_is_parameter_retention_fraction=False,
        factorized_layers=list(factorized_layers(args)), shared_classifier=True,
        is_regular=args.is_regular, regular_lamda=args.regular_lamda,
        objective='CE_plus_original_Frobenius' if args.is_regular else 'CE_only',
        grouping_parameter_scope='recovered_full_named_parameters_including_fc3_aliases_deduplicated',
        global_delta_scope='recovered_post_local_minus_full_download_server_including_SVD_truncation')
    if getattr(args,'cnn_hidden_width',2000)!=2000:value['model_hidden_width']=args.cnn_hidden_width
    if resnet.enabled(args):
        value.update(model_family=args.model_family, grouping_parameter_scope='recovered_full_named_parameters_including_head')
    return value


def initialization_protocol(args):
    mode = getattr(args, 'multi_svd_init', 'dense')
    rate = getattr(args, 'multi_svd_init_rank_rate', .15)
    return dict(mode=mode, configured_rank_rate=rate,
        effective_low_rank_rate=rate if mode == 'low_rank_recovered' else None,
        recovered_server_rank_rate=1., seed_scope='existing_CPU_seed_fork',
        procedure='random_low_rank_then_original_recovery' if mode == 'low_rank_recovered' else 'original_random_dense',
        client_capacity_rule_unchanged=True)


def model_spec(args, ratio=1., model=None):
    if resnet.enabled(args):
        return resnet.model_spec(args, ratio)
    if hyper_model(args):
        image_spec = k1_cnn_image_spec(args)
        input_size = image_spec.input_size if image_spec is not None else 32
        width=model.fc1.out_features if model is not None else getattr(args,'cnn_hidden_width',2000)
        layers = getattr(model, 'factorized_layers', DEFAULT_FACTORIZED_LAYERS) if model is not None else factorized_layers(args)
        return dict(model_class='flcore.trainmodel.models.Hyper_CNN_512',
            model_kwargs=dict(in_features=3, num_classes=args.num_classes,
                n_kernels=model.conv1.out_channels if model is not None else 16, ratio_LR=ratio, input_size=input_size,
                **(dict(hidden_width=width) if width!=2000 else {}),
                **(dict(factorized_layers=list(layers)) if layers!=DEFAULT_FACTORIZED_LAYERS else {})))
    return dict(model_class='common.models.CNN_512',
        model_kwargs=dict(in_channels=3, n_kernels=16, out_dim=args.num_classes, input_size=32))


def initial_model(args):
    if not hyper_model(args):
        from common.models import initial_full_model
        return initial_full_model(args)
    import torch
    from flcore.trainmodel.models import Hyper_CNN_512
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args.seed)
        if resnet.enabled(args):
            spec = model_spec(args)
            return resnet.create_model(spec['model_class'], **spec['model_kwargs'])
        if getattr(args, 'multi_svd_init', 'dense') == 'dense':
            return Hyper_CNN_512(**model_spec(args)['model_kwargs'])
        model = Hyper_CNN_512(**model_spec(args, args.multi_svd_init_rank_rate)['model_kwargs'])
        # Recovery constructors fill their dense parameters from the factors.
        # Do not reset/reinitialize those layers after this original recovery.
        model.recover_larger_model()
        model.ratio_LR = 1.  # Full mother state; each client sets its actual rank after download.
        return model


def recover_parameters(model):
    """One protected recovery of a private copy; never SVD or modify local checkpoint."""
    import torch
    from common.experiment import rng_state, set_rng
    state = rng_state()
    try:
        with torch.no_grad():
            recovered = copy.deepcopy(model)
            recovered.recover_larger_model()
            return {n: p.detach().cpu().clone() for n, p in recovered.named_parameters()}
    finally:
        set_rng(state)


def distance_squared(left, right):
    import torch
    if left.keys() != right.keys():
        raise ValueError('Recovered full parameter names differ')
    result = 0.
    with torch.no_grad():
        for name, a in left.items():
            b = right[name].detach().to(a)
            if a.shape != b.shape:
                raise ValueError(f'Recovered parameter shape differs: {name}')
            value = float((a - b).double().square().sum())
            if not math.isfinite(value):
                raise FloatingPointError(f'Nonfinite recovered distance: {name}')
            result += value
    return result


def model_capacity(model, full):
    layers = DEFAULT_FACTORIZED_LAYERS if hasattr(model, 'fc3') else resnet.layers_for_model(model)
    ranks = {}
    for name in layers:
        layer = model.get_submodule(name)
        ranks[name] = dict(rank=getattr(layer, 'rank', None),
                           parameter_shapes={n: list(p.shape) for n, p in layer.named_parameters()})
    return dict(rank_rate=model.ratio_LR, layers=ranks,
        trainable_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
        recovered_parameter_count=sum(p.numel() for p in full.values()))


def classifier(model):
    return model.fc3 if hasattr(model, 'fc3') else model.head


def client_payload(client, column, **metadata):
    model = client.model_set[column]
    from utils import multi_cnn_local_strategy as cnn_local
    if cnn_local.mode(client.args) in cnn_local.BAND_MODES:
        metadata[cnn_local.KEY] = client.cnn_band_state.checkpoint()
    from utils import multi_group_head as multi_heads
    if multi_heads.enabled(client.args):metadata.update(multi_heads.client_metadata(client,column))
    from utils.multi_group_kd_options import requested,protocol
    if requested(client.args):metadata['online_kd']=protocol(client.args)
    from utils.multi_group_proto_options import requested as proto_requested,protocol as proto_protocol
    if proto_requested(client.args):metadata['class_prototypes']=proto_protocol(client.args)
    if getattr(client.args,'multi_avg_proto_ablation',False):
        from utils.multi_rank_partition import protocol as aggregation_protocol
        metadata['svd_aggregation']=aggregation_protocol(client.args)
    from utils import multi_fc1_tail_scale as tail_scale
    if tail_scale.enabled(client.args):
        metadata['fc1_tail_scale']=dict(policy=tail_scale.policy(client.args),download=client.fc1_tail_scale_latest[column])
    from utils import multi_svd_spectral as spectral
    if spectral.enabled(client.args):metadata['svd_spectral']=dict(policy=spectral.policy(client.args),download=getattr(client,'svd_spectral_latest',None))
    from utils import multi_fc1_rank as fc1_rank
    metadata.update(fc1_rank.schedule_metadata(client.args))
    if resnet.enabled(client.args):metadata['resnet_rank_experiment']=resnet.protocol(client.args)
    from utils import multi_svd_five_round as five
    if five.enabled(client.args):metadata['five_round_diagnostics']=dict(enabled=True,fixed_cohort=client.id%len(client.args.multi_svd_fixed_cohort_effective_ratios))
    from utils import single_avg_proto as avg_proto
    if avg_proto.extended(client.args):metadata['single_avg_prototype_usage']=avg_proto.checkpoint_value(client)
    if getattr(client.args,'multi_last_epoch_protocol',False):
        from utils.multi_last_epoch_proto import protocol as post_protocol,uses_bank as post_uses_bank
        receipt=getattr(client,'post_proto_receipt',None)
        active=post_uses_bank(client.args) and receipt is not None and client.download_round+1>=client.args.multi_proto_start_round
        metadata.update(last_epoch_prototypes=post_protocol(client.args),
            assigned_model_id=client.post_proto_assignment,group_source_sha256=client.post_proto_group_source_sha256,
            group_fingerprint=client.post_proto_group_fingerprint,
            prototype_training_source_completed_train_count=receipt['source_completed_train_count'] if active else None,
            prototype_training_library_sha256=receipt['sha256'] if active else None,
            prototype_statistics_source_completed_train_count=client.download_round+1 if post_uses_bank(client.args) else None)
    untrained = hasattr(client, 'last_trained_round') and client.last_trained_round is None
    if hasattr(client, 'last_trained_round'):
        metadata.update(last_trained_round=client.last_trained_round,
                        evaluation_source='initial_untrained' if untrained else 'latest_post_local')
        if untrained and 'single_avg_prototype_usage' in metadata:
            metadata['single_avg_prototype_usage']['training_loop_round'] = None
    return dict(metadata, **model_spec(client.args, client.rank_rate, model), model_family=client.args.model_family,
        state_dict=model.state_dict(), capacity=client.capacity_metadata[column], client_id=client.id,
        model_id=column, role='initial_untrained_low_rank' if untrained else 'ordinary_post_local_low_rank',
        completed_train_count=0 if untrained else client.download_round+1,
        loop_round=client.download_round,
        svd_initialization=initialization_protocol(client.args),
        optimizer=None if untrained else client.optimizer_set[column].state_dict(),
        state_schema={n: list(p.shape) for n, p in model.state_dict().items()},
        prediction_checkpoint=True, buffers_rule='client_local_not_aggregated')


def load_checkpoint(path, device='cpu'):
    """Reconstruct the actual complete mother or ordinary low-rank prediction model."""
    import torch
    from common.experiment import rng_state, set_rng
    from flcore.trainmodel.models import Hyper_CNN_512
    state = rng_state()
    try:
        payload = torch.load(path, map_location=device, weights_only=False)
        model_class = payload['model_class']
        if model_class == 'flcore.trainmodel.models.Hyper_CNN_512':
            model = Hyper_CNN_512(**payload['model_kwargs'])
        elif model_class in resnet.MODEL_CLASSES:
            model = resnet.create_model(model_class, **payload['model_kwargs'])
        else:
            raise ValueError('Not a supported heterogeneous multi-group checkpoint')
        model = model.to(device)
        model.load_state_dict(payload['state_dict'], strict=True)
        from utils import multi_cnn_local_strategy as cnn_local
        if cnn_local.KEY in payload:
            cnn_local.restore_checkpoint(model, payload)
        return model.eval(), payload
    finally:
        set_rng(state)


def save_models(server):
    from utils import multi_group_head as multi_heads
    from utils import multi_protected_tail as tail
    import torch
    from common.experiment import rng_state, write_json
    root = Path(server.save_folder_name)
    common = dict(initial_parameter_sha256=server.initial_hash,
        recovered_parameter_schema=server.initial_schema, group_fingerprint=server.group_payload['group_fingerprint'],
        capacity_protocol=multi_heads.capacity_metadata(server.args), grouping_protocol=server.group_protocol)
    if getattr(server, 'partial_join', False):
        from utils.multi_participation import snapshot
        common.update(participation=snapshot(server), export_round=server.loop_round+1)
    if multi_heads.enabled(server.args):common['multi_head_policy']=server.multi_head_policy
    from utils.multi_group_kd_options import requested,protocol
    if requested(server.args):common['online_kd']=protocol(server.args)
    from utils.multi_group_proto_options import requested as proto_requested,protocol as proto_protocol
    if proto_requested(server.args):common['class_prototypes']=proto_protocol(server.args)
    if getattr(server.args,'multi_avg_proto_ablation',False):
        from utils.multi_rank_partition import protocol as aggregation_protocol
        common['svd_aggregation']=aggregation_protocol(server.args)
    from utils import multi_fc1_tail_scale as tail_scale
    if tail_scale.enabled(server.args):common['fc1_tail_scale_policy']=tail_scale.policy(server.args)
    from utils import multi_svd_spectral as spectral
    if spectral.enabled(server.args):common['svd_spectral_policy']=spectral.policy(server.args)
    from utils import multi_fc1_rank as fc1_rank
    common.update(fc1_rank.schedule_metadata(server.args))
    if resnet.enabled(server.args):common['resnet_rank_experiment']=resnet.protocol(server.args)
    from utils import multi_svd_five_round as five
    if five.enabled(server.args):common['five_round_diagnostics']=five.manifest(server)
    if getattr(server.args,'multi_last_epoch_protocol',False):
        from utils.multi_last_epoch_proto import protocol as post_protocol
        common.update(last_epoch_prototypes=post_protocol(server.args),group_source=server.group_reuse_receipt)
    ordered = tail.save_ordered(server, root) if tail.enabled(server.args) else {}
    for column, model in enumerate(server.global_model_set):
        torch.save(dict(common, **model_spec(server.args, model=model), model_family=server.args.model_family,
            svd_initialization=initialization_protocol(server.args),
            state_dict=model.state_dict(), model_id=column, role='post_aggregation_full_server',
            completed_train_count=server.loop_round+1, **ordered), root/f'Server_model_{column}.pt')
    for client in server.clients:
        for column in range(server.K):
            torch.save(client_payload(client, column, **common,
                assigned_model_id=int(server.group_payload['client_to_model'][str(client.id)])),
                root/f'Client_{client.id}_model_{column}.pt')
    torch.save(dict(rng=rng_state(), training_start_rng=server.training_start_rng), root/'MultiGroup_rng.pt')
    write_json(root/'fixed_groups.json', server.group_payload)
