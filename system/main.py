#!/usr/bin/env python

import os
import sys
if "-did" in sys.argv:
    idx = sys.argv.index("-did")
    os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[idx+1]
elif "--device_id" in sys.argv:
    idx = sys.argv.index("--device_id")
    os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[idx+1]

def _get_int_arg(flag_short, flag_long, default):
    for flag in (flag_short, flag_long):
        if flag in sys.argv:
            idx = sys.argv.index(flag)
            if idx + 1 < len(sys.argv):
                try:
                    return int(sys.argv[idx + 1])
                except ValueError:
                    return default
    return default

_native_fedfews_cli = any(
    (arg in ('-algo', '--algorithm') and i + 1 < len(sys.argv) and sys.argv[i+1] == 'FedFewS')
    or arg in ('-algo=FedFewS', '--algorithm=FedFewS') for i, arg in enumerate(sys.argv))
_native_multi_group_cli = any(
    (arg in ('-algo', '--algorithm') and i + 1 < len(sys.argv) and sys.argv[i+1] == 'FedMultiGroupProj')
    or arg in ('-algo=FedMultiGroupProj', '--algorithm=FedMultiGroupProj') for i, arg in enumerate(sys.argv))
if _native_fedfews_cli or _native_multi_group_cli:
    for _stream in [sys.stdout, sys.stderr]:
        if hasattr(_stream, 'reconfigure'):
            _stream.reconfigure(encoding='utf-8', errors='backslashreplace')
_clip_cpu_threads = 0 if _native_fedfews_cli else _get_int_arg("-clip_cpu_threads", "--clip_cpu_threads", 4)
if _clip_cpu_threads > 0:
    os.environ.setdefault("OMP_NUM_THREADS", str(_clip_cpu_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(_clip_cpu_threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(_clip_cpu_threads))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(_clip_cpu_threads))
import torch
import argparse
import time
import warnings
import numpy as np
import logging
from datetime import datetime
from utils.result_utils import average_data
from utils.mem_utils import MemReporter
import random
#日志文件
# def set_seed(seed=0):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)
#     # 必须加上这两行！关闭 CuDNN 的自动调优，强制使用确定性算法
#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = False
#     # 在某些 PyTorch 版本中，还需要强制底层算子确定性
#     torch.use_deterministic_algorithms(True)
#     os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

def set_seed(seed=0):
    """
    固定宏观数据划分和初始化的随机性，但释放底层 CuDNN 算子的性能。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True   
    torch.backends.cudnn.deterministic = False 

logger = logging.getLogger()
logger.setLevel(logging.ERROR)

warnings.simplefilter("ignore")
torch.manual_seed(0) 
# set_seed(0)

def run(args):

    if args.algorithm == 'FedFewS':
        # Resolve baseline/base/model imports before establishing its RNG state,
        # as in the original entry. No lazy optional imports between seed and CNN.
        from flcore.servers.serverfedfews import FedFewS
        from utils.fedfews_options import prepare_fedfews_random
        prepare_fedfews_random(args)

    time_list = []
    reporter = MemReporter()
    args.save_file_paths = []
    input_size = 32
    cnn_width_extra = (f', hidden_width={args.cnn_hidden_width}' if getattr(args,'cnn_hidden_width',2000)!=2000 else '')
    if "Tiny" in args.dataset:
        input_size = 64


    for i in range(args.prev, args.times): # 可能跑多次取平均值
        print(f"\n============= Running time: {i}th =============")
        print("Creating server and clients ...")
        start = time.time()

        # Generate args.models  设置异构模型架构
        from utils import multi_resnet_svd as k1_resnet
        use_k1_resnet = args.algorithm == 'FedMultiGroupProj' and k1_resnet.enabled(args)
        if use_k1_resnet:
            args.models = [k1_resnet.describe_model(args, rate) for rate in args.multi_svd_effective_ratios]
            args.global_model = k1_resnet.describe_model(args, 1.0)
        elif args.model_family == "FedAvgCNN-plain":
            args.models = ['FedAvgCNN(in_features=3, num_classes=100, dim=1600)']
            args.global_model = args.models[0]
        elif args.model_family == "HtFE-img-2":
            args.models = [
                'FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600)', # for 32x32 img
                'torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes)', 
            ]

        elif args.model_family == "HtFE-img-3":
            args.models = [
                'resnet10(num_classes=args.num_classes)', 
                'torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet34(pretrained=False, num_classes=args.num_classes)', 
            ]

        elif args.model_family == "HtFE-img-4":
            args.models = [
                'FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600)', # for 32x32 img
                'torchvision.models.googlenet(pretrained=False, aux_logits=False, num_classes=args.num_classes)', 
                'mobilenet_v2(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes)'
            ]

        elif args.model_family == "HtFE-img-5":
            args.models = [
                'torchvision.models.googlenet(pretrained=False, aux_logits=False, num_classes=args.num_classes)', 
                'mobilenet_v2(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes)',
                'torchvision.models.resnet34(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet50(pretrained=False, num_classes=args.num_classes)', 
            ]

        elif args.model_family == "HtFE-img-8":
            args.models = [
                'FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600)', # for 32x32 img
                # 'FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=10816)', # for 64x64 img
                'torchvision.models.googlenet(pretrained=False, aux_logits=False, num_classes=args.num_classes)', 
                'mobilenet_v2(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet34(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet50(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet101(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet152(pretrained=False, num_classes=args.num_classes)'
            ]

        elif args.model_family == "HtFE-img-9":
            args.models = [
                'resnet4(num_classes=args.num_classes)', 
                'resnet6(num_classes=args.num_classes)', 
                'resnet8(num_classes=args.num_classes)', 
                'resnet10(num_classes=args.num_classes)', 
                'torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet34(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet50(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet101(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet152(pretrained=False, num_classes=args.num_classes)', 
            ]
        #这个是什么异构设置  异构特征提取器和异构特征分类器    两部分都异构
        elif args.model_family == "HtFE-img-8-HtC-img-4":
            args.models = [
                'FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600)', # for 32x32 img
                'torchvision.models.googlenet(pretrained=False, aux_logits=False, num_classes=args.num_classes)', 
                'mobilenet_v2(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet34(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet50(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet101(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet152(pretrained=False, num_classes=args.num_classes)'
            ]
            args.global_model = 'FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600)'# for 32x32 img
            args.heads = [
                'Head(hidden_dims=[512], num_classes=args.num_classes)', 
                'Head(hidden_dims=[512, 512], num_classes=args.num_classes)', 
                'Head(hidden_dims=[512, 256], num_classes=args.num_classes)', 
                'Head(hidden_dims=[512, 128], num_classes=args.num_classes)', 
            ]
        #同构特征提取器  异构分类器
        elif args.model_family == "Res34-HtC-img-4":
            args.models = [
                'torchvision.models.resnet34(pretrained=False, num_classes=args.num_classes)', 
            ]
            args.global_model = 'FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600)'# for 32x32 img
            args.heads = [
                'Head(hidden_dims=[512], num_classes=args.num_classes)', 
                'Head(hidden_dims=[512, 512], num_classes=args.num_classes)', 
                'Head(hidden_dims=[512, 256], num_classes=args.num_classes)', 
                'Head(hidden_dims=[512, 128], num_classes=args.num_classes)', 
            ]

        elif args.model_family == "HtM-img-10":
            args.models = [
                'FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600)', # for 32x32 img
                'torchvision.models.googlenet(pretrained=False, aux_logits=False, num_classes=args.num_classes)', 
                'mobilenet_v2(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet34(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet50(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet101(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.resnet152(pretrained=False, num_classes=args.num_classes)', 
                'torchvision.models.vit_b_16(image_size=32, num_classes=args.num_classes)', 
                'torchvision.models.vit_b_32(image_size=32, num_classes=args.num_classes)'
            ]
        #文本异构设置
        elif args.model_family == "HtFE-txt-2":
            args.models = [
                'fastText(hidden_dim=args.feature_dim, vocab_size=args.vocab_size, num_classes=args.num_classes)',
                'TextLogisticRegression(hidden_dim=args.feature_dim, vocab_size=args.vocab_size, num_classes=args.num_classes)'
            ]

        elif args.model_family == "HtFE-txt-4":
            args.models = [
                'fastText(hidden_dim=args.feature_dim, vocab_size=args.vocab_size, num_classes=args.num_classes)',
                'TextLogisticRegression(hidden_dim=args.feature_dim, vocab_size=args.vocab_size, num_classes=args.num_classes)',
                'LSTMNet(hidden_dim=args.feature_dim, vocab_size=args.vocab_size, num_classes=args.num_classes)',
                'BiLSTM_TextClassification(input_size=args.vocab_size, hidden_size=args.feature_dim, output_size=args.num_classes, num_layers=1, embedding_dropout=0, lstm_dropout=0, attention_dropout=0, embedding_length=args.feature_dim)'
            ]

        elif args.model_family == "HtFE-txt-5-1":
            args.models = [
                'TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=8, nlayers=1, num_classes=args.num_classes, max_len=args.max_len)',
                'TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=8, nlayers=2, num_classes=args.num_classes, max_len=args.max_len)',
                'TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=8, nlayers=4, num_classes=args.num_classes, max_len=args.max_len)',
                'TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=8, nlayers=8, num_classes=args.num_classes, max_len=args.max_len)',
                'TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=8, nlayers=16, num_classes=args.num_classes, max_len=args.max_len)',
            ]

        elif args.model_family == "HtFE-txt-5-2":
            args.models = [
                'TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=1, nlayers=4, num_classes=args.num_classes, max_len=args.max_len)',
                'TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=2, nlayers=4, num_classes=args.num_classes, max_len=args.max_len)',
                'TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=4, nlayers=4, num_classes=args.num_classes, max_len=args.max_len)',
                'TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=8, nlayers=4, num_classes=args.num_classes, max_len=args.max_len)',
                'TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=16, nlayers=4, num_classes=args.num_classes, max_len=args.max_len)',
            ]

        elif args.model_family == "HtFE-txt-5-3":
            args.models = [
                'TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=1, nlayers=1, num_classes=args.num_classes, max_len=args.max_len)',
                'TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=2, nlayers=2, num_classes=args.num_classes, max_len=args.max_len)',
                'TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=4, nlayers=4, num_classes=args.num_classes, max_len=args.max_len)',
                'TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=8, nlayers=8, num_classes=args.num_classes, max_len=args.max_len)',
                'TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=16, nlayers=16, num_classes=args.num_classes, max_len=args.max_len)',
            ]
        
        elif args.model_family == "HtFE-txt-6":
            args.models = [
                'fastText(hidden_dim=args.feature_dim, vocab_size=args.vocab_size, num_classes=args.num_classes)', 
                'LSTMNet(hidden_dim=args.feature_dim, vocab_size=args.vocab_size, num_classes=args.num_classes)', 
                'BiLSTM_TextClassification(input_size=args.vocab_size, hidden_size=args.feature_dim, output_size=args.num_classes, num_layers=1, embedding_dropout=0, lstm_dropout=0, attention_dropout=0, embedding_length=args.feature_dim)', 
                'TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=8, nlayers=2, num_classes=args.num_classes, max_len=args.max_len)',
                'TextLogisticRegression(hidden_dim=args.feature_dim, vocab_size=args.vocab_size, num_classes=args.num_classes)',
                'GRUNet(hidden_dim=args.feature_dim, vocab_size=args.vocab_size, num_classes=args.num_classes)'
            ]
        #
        elif args.model_family == "MLPs":
            args.models = [
                'AmazonMLP(feature_dim=[])', 
                'AmazonMLP(feature_dim=[500])', 
                'AmazonMLP(feature_dim=[1000, 500])', 
                'AmazonMLP(feature_dim=[1000, 500, 200])', 
            ]

        elif args.model_family == "MLP_1layer":
            args.models = [
                'AmazonMLP(feature_dim=[200])', 
                'AmazonMLP(feature_dim=[500])', 
            ]

        elif args.model_family == "MLP_layers":
            args.models = [
                'AmazonMLP(feature_dim=[500])', 
                'AmazonMLP(feature_dim=[1000, 500])', 
                'AmazonMLP(feature_dim=[1000, 500, 200])', 
            ]

        elif args.model_family == "HtFE-sen-2":
            args.models = [
                'HARCNN(9, dim_hidden=1664, num_classes=args.num_classes, stride=1)',
                'HARCNN(9, dim_hidden=1664, num_classes=args.num_classes, stride=2)',
            ]

        elif args.model_family == "HtFE-sen-3":
            args.models = [
                'HARCNN(9, dim_hidden=1664, num_classes=args.num_classes, stride=1)',
                'HARCNN(9, dim_hidden=1664, num_classes=args.num_classes, stride=2)',
                'HARCNN(9, dim_hidden=1664, num_classes=args.num_classes, stride=3)',
            ]

        elif args.model_family == "HtFE-sen-5":
            args.models = [
                'HARCNN(9, dim_hidden=1664, num_classes=args.num_classes, stride=1)',
                'HARCNN(9, dim_hidden=1664, num_classes=args.num_classes, stride=2)',
                'HARCNN(9, dim_hidden=1664, num_classes=args.num_classes, stride=3)',
                'HARCNN1(9, dim_hidden=832, num_classes=args.num_classes, stride=1)',
                'HARCNN3(9, dim_hidden=3328, num_classes=args.num_classes, stride=1)',
            ]

        elif args.model_family == "HtFE-sen-8":
            args.models = [
                'HARCNN(9, dim_hidden=1664, num_classes=args.num_classes, stride=1)',
                'HARCNN(9, dim_hidden=1664, num_classes=args.num_classes, stride=2)',
                'HARCNN(9, dim_hidden=1664, num_classes=args.num_classes, stride=3)',
                'HARCNN1(9, dim_hidden=832, num_classes=args.num_classes, stride=1)',
                'HARCNN1(9, dim_hidden=832, num_classes=args.num_classes, stride=2)',
                'HARCNN1(9, dim_hidden=832, num_classes=args.num_classes, stride=3)',
                'HARCNN3(9, dim_hidden=3328, num_classes=args.num_classes, stride=1)',
                'HARCNN3(9, dim_hidden=3328, num_classes=args.num_classes, stride=2)',
            ]
        elif args.model_family == "Decom_CNN-5":
            args.models = [
                'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=1.0)',
                'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.5)',
                'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.35)',
                'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.25)',
                'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.15)',

            ]
            args.global_model = 'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.15)'
        elif args.model_family == "CNN-5":
            args.models = [
                'CNN_1(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_2(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_3(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_4(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_5(in_channels=3, n_kernels=16, out_dim=args.num_classes)',

            ]
            args.global_model = 'CNN_5(in_channels=3, n_kernels=16, out_dim=args.num_classes)'
        elif args.model_family == "CNN-5-tiny":
            args.models = [
                'CNN_1_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_2_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_3_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_4_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_5_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
            ]
            args.global_model = 'CNN_5_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)'
        elif args.model_family == "Decom_CNN-5-tiny":
            args.models = [
                'Hyper_CNN_tiny(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=1.0)',
                'Hyper_CNN_tiny(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.4)',
                'Hyper_CNN_tiny(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.35)',
                'Hyper_CNN_tiny(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.29)',
                'Hyper_CNN_tiny(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.18)',

            ]
            args.global_model = 'Hyper_CNN_tiny(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.18)'
        #跑FedAFM使用的模型
        elif args.model_family == "CNN-5-AFM":
            args.models = [
                'CNN_1_hetero_AFM(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_2_hetero_AFM(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_3_hetero_AFM(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_4_hetero_AFM(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_5_hetero_AFM(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
            ]
            args.global_model = 'CNN_5_homo_AFM(in_channels=3, n_kernels=16, out_dim=args.num_classes)'
        elif args.model_family == "CNN-5-AFM-tiny":
            args.models = [
                'CNN_1_hetero_AFM_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_2_hetero_AFM_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_3_hetero_AFM_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_4_hetero_AFM_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_5_hetero_AFM_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
            ]
            args.global_model = 'CNN_5_homo_AFM_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)'
        elif args.model_family == "homo_FedavgCNN":
            args.models = [
                'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=1.0)'  
            ]
            args.global_model = 'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=1.0)'
        elif args.model_family == "FedavgCNN":
            args.models = [
                'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=0.5)'  
            ]
            args.global_model = 'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=0.5)'
        elif args.model_family == "FedavgCNN_AFM":
            args.models = [
                'FedAvgCNN_Hetero_AFM(in_features=3, num_classes=args.num_classes, dim=2000, ratio_LR=1.0)'  
            ]
            args.global_model = 'FedAvgCNN_Homo_AFM(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=1.0)'
        elif args.model_family == "SPU_CNN1":
            args.models = [
                'CNN_1_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)'  
            ]
            args.global_model = 'CNN_1(in_channels=3, n_kernels=16, out_dim=args.num_classes)'   
        elif args.model_family == "homo_FedavgCNN-tiny":
            args.models = [
                'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=10816, ratio_LR=1.0)'  
            ]
            args.global_model = 'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=10816, ratio_LR=1.0)'
        elif args.model_family == "Decom_FedavgCNN-tiny":
            args.models = [
                'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=10816, ratio_LR=0.5)'  
            ]
            args.global_model = 'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=10816, ratio_LR=0.5)'
        elif args.model_family == "FedavgCNN_AFM-tiny":
            args.models = [
                'FedAvgCNN_Hetero_AFM(in_features=3, num_classes=args.num_classes, dim=10816, ratio_LR=1.0)'  
            ]
            args.global_model = 'FedAvgCNN_Homo_AFM(in_features=3, num_classes=args.num_classes, dim=10816, ratio_LR=1.0)'
        elif args.model_family == "SPU_CNN1-tiny":
            args.models = [
                'CNN_1_512_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)'  
            ]
            args.global_model = 'CNN_1_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)'  
        elif args.model_family == "TT_CNN":
            args.models = [
                'Hyper_CNN_TT(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.5)',
            ]
            args.global_model = 'Hyper_CNN_TT(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.15)'
        elif args.model_family == "TT_CNN-tiny":
            args.models = [
                'Hyper_CNN_tiny_TT(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.4)',

            ]
            args.global_model = 'Hyper_CNN_tiny_TT(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.18)'
        # 不同系统异构程度实验
        elif args.model_family == "Level1-Decom_CNN":
            args.models = [
                'CNN_1(in_channels=3, n_kernels=16, out_dim=args.num_classes)'  
            ]
            args.global_model = 'CNN_1(in_channels=3, n_kernels=16, out_dim=args.num_classes)'
        elif args.model_family == "Level2-Decom_CNN":
            args.models = [
                'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=1.0)'  
            ]
            args.global_model = 'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=1.0)'
        elif args.model_family == "Level3-Decom_CNN":
            args.models = [
                'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=0.35)'  
            ]
            args.global_model = 'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=0.5)'
        elif args.model_family == "Level4-Decom_CNN":
            args.models = [
                'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=0.25)'  
            ]
            args.global_model = 'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=0.5)'
        elif args.model_family == "Level5-Decom_CNN":
            args.models = [
                'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=0.15)'  
            ]
            args.global_model = 'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=0.5)'
        elif args.model_family == "Level6-Decom_CNN":
            args.models = [
                'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=0.10)'  
            ]
            args.global_model = 'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=0.5)'
        elif args.model_family == "Level7-Decom_CNN":
            args.models = [
                'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=0.05)'  
            ]
            args.global_model = 'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=0.5)'
        elif args.model_family == "Level8-Decom_CNN":
            args.models = [
                'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=0.03)'  
            ]
            args.global_model = 'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=0.5)'
        elif args.model_family == "Level9-Decom_CNN":
            args.models = [
                'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=0.01)'  
            ]
            args.global_model = 'Decom_FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600, ratio_LR=0.5)'
        elif args.model_family == "Level10-Decom_CNN":
            args.models = [
                'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.0625)',
            ]
            args.global_model = 'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.3)'
        elif args.model_family == "Level11-Decom_CNN":
            args.models = [
                'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.0625)',
                'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.05)',
            ]
            args.global_model = 'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.3)'
        elif args.model_family == "Level12-Decom_CNN":
            args.models = [
                'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.05)',
            ]
            args.global_model = 'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.3)'
        elif args.model_family == "Levelf-Decom_CNN":
            args.models = [
                'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.5)',
            ]
            args.global_model = 'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.15)'
        elif args.model_family == "Level13-Decom_CNN":
            args.models = [
                'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.05)',
            ]
            args.global_model = 'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.05)'
        elif args.model_family == "Level14-Decom_CNN":
            args.models = [
                'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.03)',
            ]
            args.global_model = 'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.03)'
        elif args.model_family == "Level15-Decom_CNN":
            args.models = [
                'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.01)',
            ]
            args.global_model = 'Hyper_CNN(in_features=3,  num_classes=args.num_classes,n_kernels=16, ratio_LR=0.01)'
        elif args.model_family == "resnet":
            args.models = [
                'torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes)',
            ]
            args.global_model ='torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes)'   
        elif args.model_family == "low_rank_resnet":
            args.models = [
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=group_norm,has_norm = True,bn_block_num = 4, ratio_LR = 1.0)',
            ]
            args.global_model ='low_rank_resnet18_cifar(features=[64, 128, 256, 512],num_classes=args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation = None,norm_layer=group_norm, has_norm = True,bn_block_num = 4, ratio_LR = 1.0)'    
        elif args.model_family == "low_rank_resnet_mutil":
            args.models = [
                'low_rank_resnet18_cifar_MUTIL(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=group_norm,has_norm = True,bn_block_num = 4, ratio_LR = 1.0)',
            ]
            args.global_model ='low_rank_resnet18_cifar_MUTIL(features=[64, 128, 256, 512],num_classes=args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation = None,norm_layer=group_norm, has_norm = True,bn_block_num = 4, ratio_LR = 1.0)'   
        elif args.model_family == "low_rank_resnet_512":
            args.models = [
                'low_rank_resnet8_cifar_512(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=group_norm,has_norm = True,bn_block_num = 4, ratio_LR = 1.0)',
            ]
            args.global_model ='low_rank_resnet8_cifar_512(features=[64, 128, 256, 512],num_classes=args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation = None,norm_layer=group_norm, has_norm = True,bn_block_num = 4, ratio_LR = 1.0)'    
        elif args.model_family == "low_rank_resnet_5":
            args.models = [
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=None,has_norm = False,bn_block_num = 4, ratio_LR = 1.0)',
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=None,has_norm = False,bn_block_num = 4, ratio_LR = 0.4)',
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=None,has_norm = False,bn_block_num = 4, ratio_LR = 0.2)',
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=None,has_norm = False,bn_block_num = 4, ratio_LR = 0.12)',   
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=None,has_norm = False,bn_block_num = 4, ratio_LR = 0.05)',       
            ]
            args.global_model ='low_rank_resnet18_cifar(features=[64, 128, 256, 512],num_classes=args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation = None,norm_layer=None, has_norm = False,bn_block_num = 4, ratio_LR = 1.0)'
        elif args.model_family == "low_rank_resnet_5_bn":
            args.models = [
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=None,has_norm = True,bn_block_num = 4, ratio_LR = 1.0)',
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=None,has_norm = True,bn_block_num = 4, ratio_LR = 0.4)',
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=None,has_norm = True,bn_block_num = 4, ratio_LR = 0.2)',
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=None,has_norm = True,bn_block_num = 4, ratio_LR = 0.12)',
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=None,has_norm = True,bn_block_num = 4, ratio_LR = 0.05)',         
            ]
            args.global_model ='low_rank_resnet18_cifar(features=[64, 128, 256, 512],num_classes=args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation = None,norm_layer=None, has_norm = True,bn_block_num = 4, ratio_LR = 1.0)'
        elif args.model_family == "low_rank_resnet_5_in":
            args.models = [
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=instance_norm,has_norm = True,bn_block_num = 4, ratio_LR = 1.0)',
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=instance_norm,has_norm = True,bn_block_num = 4, ratio_LR = 0.4)',
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=instance_norm,has_norm = True,bn_block_num = 4, ratio_LR = 0.2)',
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=instance_norm,has_norm = True,bn_block_num = 4, ratio_LR = 0.12)',
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=instance_norm,has_norm = True,bn_block_num = 4, ratio_LR = 0.05)',         
            ]
            args.global_model ='low_rank_resnet18_cifar(features=[64, 128, 256, 512],num_classes=args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation = None,norm_layer=instance_norm, has_norm = True,bn_block_num = 4, ratio_LR = 1.0)'
        elif args.model_family == "low_rank_resnet_5_gn":
            args.models = [
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=group_norm,has_norm = True,bn_block_num = 4, ratio_LR = 1.0)',
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=group_norm,has_norm = True,bn_block_num = 4, ratio_LR = 0.4)',
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=group_norm,has_norm = True,bn_block_num = 4, ratio_LR = 0.2)',
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=group_norm,has_norm = True,bn_block_num = 4, ratio_LR = 0.12)',    
                'low_rank_resnet18_cifar(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=group_norm,has_norm = True,bn_block_num = 4, ratio_LR = 0.05)',                      
            ]
            args.global_model ='low_rank_resnet18_cifar(features=[64, 128, 256, 512],num_classes=args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation = None,norm_layer=group_norm, has_norm = True,bn_block_num = 4, ratio_LR = 1.0)'
        elif args.model_family == "resnet_5":
            args.models = [
                'low_rank_resnet18_cifar_512(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=None,has_norm = False,bn_block_num = 4, ratio_LR = 1.0)',
                'CNN_2_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'low_rank_resnet10_cifar_512(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=None,has_norm = False,bn_block_num = 4, ratio_LR = 1.0)',
                'CNN_5_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'low_rank_resnet8_cifar_512(features= [64, 128, 256, 512],num_classes = args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation=None,norm_layer=None,has_norm = False,bn_block_num = 4, ratio_LR = 1.0)',        
            ]
            args.global_model ='low_rank_resnet8_cifar_512(features=[64, 128, 256, 512],num_classes=args.num_classes,zero_init_residual = False,groups= 1,width_per_group=64,replace_stride_with_dilation = None,norm_layer= None, has_norm = False,bn_block_num = 4, ratio_LR = 1.0)'        
        elif args.model_family == "VIT":
            args.models = [
                'ViT(image_size=32,patch_size=4,num_classes=args.num_classes,dim=384,depth=1,heads=6,mlp_dim=1536,dim_head=64,dropout=0.3,emb_dropout=0.3,pool=\'cls\',channels=3)'
            ]
            args.global_model ='ViT(image_size=32,patch_size=4,num_classes=args.num_classes,dim=384,depth=1,heads=6,mlp_dim=1536,dim_head=64,dropout=0.3,emb_dropout=0.3,pool=\'cls\',channels=3,)'        
        elif args.model_family == "LOW_RANK_VIT":
            args.models = [
                'LOW_RANK_ViT(image_size=32,patch_size=4,num_classes=args.num_classes,dim=384,depth=6,heads=6,mlp_dim=1536,dim_head=64,dropout=0.0,emb_dropout=0.0,pool=\'mean\',channels=3,ratio_LR=1.0)'
            ]
            args.global_model ='LOW_RANK_ViT(image_size=32,patch_size=4,num_classes=args.num_classes,dim=384,depth=6,heads=6,mlp_dim=1536,dim_head=64,dropout=0.0,emb_dropout=0.0,pool=\'mean\',channels=3,ratio_LR=1.0)'        
        elif args.model_family == "Decom_LOW_RANK_VIT":
            args.models = [
                'LOW_RANK_ViT_Select(image_size=32,patch_size=4,num_classes=args.num_classes,dim=384,depth=1,heads=6,mlp_dim=1536,dim_head=64,dropout=0.3,emb_dropout=0.3,pool=\'cls\',channels=3,ratio_LR=0.5,decom_start_layer=2)'
            ]
            args.global_model ='LOW_RANK_ViT_Select(image_size=32,patch_size=4,num_classes=args.num_classes,dim=384,depth=1,heads=6,mlp_dim=1536,dim_head=64,dropout=0.3,emb_dropout=0.3,pool=\'cls\',channels=3,ratio_LR=0.15,decom_start_layer=2)'        
        elif args.model_family == "Decom_LOW_RANK_Swin":
            args.models = [
                'Low_Rank_SwinTransformer(img_size=32,patch_size=2,in_chans=3,num_classes=args.num_classes,embed_dim=64,depths=[2, 2, 2],num_heads=[2, 4, 8],window_size=4,mlp_ratio=4.0,drop_rate=0.0,attn_drop_rate=0.0,drop_path_rate=0.1,patch_norm=True,ratio_LR=1.0)'
            ]
            args.global_model ='Low_Rank_SwinTransformer(img_size=32,patch_size=2,in_chans=3,num_classes=args.num_classes,embed_dim=64,depths=[2, 2, 2],num_heads=[2, 4, 8],window_size=4,mlp_ratio=4.0,drop_rate=0.0,attn_drop_rate=0.0,drop_path_rate=0.1,patch_norm=True,ratio_LR=1.0)'        
        elif args.model_family == "Decom_CNN-5-512":
            args.models = [
                f'Hyper_CNN_512(in_features=3, num_classes=args.num_classes, n_kernels=16, ratio_LR=0.9, input_size={input_size}{cnn_width_extra})',
                f'Hyper_CNN_512(in_features=3, num_classes=args.num_classes, n_kernels=16, ratio_LR=0.37, input_size={input_size}{cnn_width_extra})',
                f'Hyper_CNN_512(in_features=3, num_classes=args.num_classes, n_kernels=16, ratio_LR=0.35, input_size={input_size}{cnn_width_extra})',
                f'Hyper_CNN_512(in_features=3, num_classes=args.num_classes, n_kernels=16, ratio_LR=0.25, input_size={input_size}{cnn_width_extra})',
                f'Hyper_CNN_512(in_features=3, num_classes=args.num_classes, n_kernels=16, ratio_LR=0.15, input_size={input_size}{cnn_width_extra})',
            ]
            args.global_model = f'Hyper_CNN_512(in_features=3, num_classes=args.num_classes, n_kernels=16, ratio_LR=0.15, input_size={input_size}{cnn_width_extra})'
        elif args.model_family == "CNN-512":
            args.models = [
                f'CNN_512(in_channels=3, n_kernels=16, out_dim=args.num_classes, input_size = {input_size})',
            ]
            args.global_model = f'CNN_512(in_channels=3, n_kernels=16, out_dim=args.num_classes, input_size = {input_size})'
        elif args.model_family == "CNN-5-512":
            args.models = [
                'CNN_1_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_2_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_3_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_4_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_5_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)', 
            ]
            args.global_model = 'CNN_5_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)' 
        elif args.model_family == "CNN-5-512-tiny":
            args.models = [
                'CNN_1_512_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_2_512_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_3_512_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_4_512_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_5_512_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)', 
            ]
            args.global_model = 'CNN_5_512_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)'
        elif args.model_family == "CNN-5-512-AFM-tiny":
            args.models = [
                'CNN_1_hetero_AFM_512_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_2_hetero_AFM_512_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_3_hetero_AFM_512_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_4_hetero_AFM_512_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_5_hetero_AFM_512_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
            ]
            args.global_model = 'CNN_5_homo_AFM_512_tiny(in_channels=3, n_kernels=16, out_dim=args.num_classes)'     
        elif args.model_family == "CNN-5-512-AFM":
            args.models = [
                'CNN_1_hetero_AFM_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_2_hetero_AFM_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_3_hetero_AFM_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_4_hetero_AFM_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
                'CNN_5_hetero_AFM_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
            ]
            args.global_model = 'CNN_5_homo_AFM_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)'
        elif args.model_family in ["ResNet18-5-AFM", "ResNet18-5"]:
            resnet18_widths = [64, 56, 48, 40, 32]
            resnet18_factory = "resnet18_afm" if args.model_family == "ResNet18-5-AFM" else "resnet18_family"
            args.models = [
                f'{resnet18_factory}(in_channels=3, num_classes=args.num_classes, base_width={width}, input_size={input_size}, feature_dim=args.feature_dim)'
                for width in resnet18_widths
            ]
            args.global_model = f'{resnet18_factory}(in_channels=3, num_classes=args.num_classes, base_width={min(resnet18_widths)}, input_size={input_size}, feature_dim=args.feature_dim)'
        elif args.model_family == "CNN-512-AFM":
            args.models = [
                'CNN_1_hetero_AFM_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)',
            ]
            args.global_model = 'CNN_homo_AFM_512(in_channels=3, n_kernels=16, out_dim=args.num_classes)'    
        elif args.model_family == "Decom_resnet18_5":
            args.models = [
                f'low_rank_resnet18_cifar(features=[64, 128, 256, 512], num_classes=args.num_classes, zero_init_residual=False, groups=1, width_per_group=64, replace_stride_with_dilation=None, norm_layer=layer_norm, has_norm=True, bn_block_num=4, ratio_LR=0.5, input_size={input_size})',
                f'low_rank_resnet18_cifar(features=[64, 128, 256, 512], num_classes=args.num_classes, zero_init_residual=False, groups=1, width_per_group=64, replace_stride_with_dilation=None, norm_layer=layer_norm, has_norm=True, bn_block_num=4, ratio_LR=0.4, input_size={input_size})',
                f'low_rank_resnet18_cifar(features=[64, 128, 256, 512], num_classes=args.num_classes, zero_init_residual=False, groups=1, width_per_group=64, replace_stride_with_dilation=None, norm_layer=layer_norm, has_norm=True, bn_block_num=4, ratio_LR=0.29, input_size={input_size})',
                f'low_rank_resnet18_cifar(features=[64, 128, 256, 512], num_classes=args.num_classes, zero_init_residual=False, groups=1, width_per_group=64, replace_stride_with_dilation=None, norm_layer=layer_norm, has_norm=True, bn_block_num=4, ratio_LR=0.2, input_size={input_size})',
                f'low_rank_resnet18_cifar(features=[64, 128, 256, 512], num_classes=args.num_classes, zero_init_residual=False, groups=1, width_per_group=64, replace_stride_with_dilation=None, norm_layer=layer_norm, has_norm=True, bn_block_num=4, ratio_LR=0.12, input_size={input_size})',
            ]
            args.global_model = f'low_rank_resnet18_cifar(features=[64, 128, 256, 512], num_classes=args.num_classes, zero_init_residual=False, groups=1, width_per_group=64, replace_stride_with_dilation=None, norm_layer=layer_norm, has_norm=True, bn_block_num=4, ratio_LR=1.0, input_size={input_size})'
        elif args.model_family in ["SPU_ResNet18_1"]:
            resnet18_widths = 64
            resnet18_factory = "resnet18_family"
            args.models = [
                f'{resnet18_factory}(in_channels=3, num_classes=args.num_classes, base_width={resnet18_widths}, input_size={input_size}, feature_dim=args.feature_dim)'
            ]
            args.global_model = f'{resnet18_factory}(in_channels=3, num_classes=args.num_classes, base_width={resnet18_widths}, input_size={input_size}, feature_dim=args.feature_dim)'
        else:
            raise NotImplementedError
        if args.algorithm == 'FedMultiGroupProj' and getattr(args, 'multi_svd', False) and not use_k1_resnet:
            # Descriptions only: the SVD engine constructs one full public
            # mother and decomposes copies, never random per-capacity shells.
            from utils.multi_group_svd import factorized_layers, model_spec, DEFAULT_FACTORIZED_LAYERS
            layers = factorized_layers(args)
            cnn_input_size = model_spec(args)['model_kwargs']['input_size']
            layer_extra = '' if layers == DEFAULT_FACTORIZED_LAYERS else f', factorized_layers={layers!r}'
            args.models = [f'Hyper_CNN_512(in_features=3, num_classes=args.num_classes, n_kernels=16, ratio_LR={r}, input_size={cnn_input_size}{cnn_width_extra}{layer_extra})'
                           for r in args.multi_svd_effective_ratios]
            args.global_model = f'Hyper_CNN_512(in_features=3, num_classes=args.num_classes, n_kernels=16, ratio_LR=1.0, input_size={cnn_input_size}{cnn_width_extra}{layer_extra})'
        #客户端不同的模型架构
        for model in args.models:
            print("-------------------------------------客户端使用的模型架构----------------------------------------")
            print(model)
        #全局模型架构
        if hasattr(args, 'global_model'):
            print('global_model:', args.global_model)
        #分类器设置
        if hasattr(args, 'heads'):
            for head in args.heads:
                print('head:', head)
        #在此添加算法
        # select algorithm
        if args.algorithm == 'FedFewS':
            from flcore.servers.serverfedfews import FedFewS
            server = FedFewS(args, i)
        elif args.algorithm == 'FedMultiGroupProj':
            from flcore.servers.serverMultiGroupProj import FedMultiGroupProj
            server = FedMultiGroupProj(args, i)
        elif args.algorithm == "Local":
            from flcore.servers.serverlocal import Local
            server = Local(args, i)

        elif args.algorithm == "FedProto":
            from flcore.servers.serverproto import FedProto
            server = FedProto(args, i)

        elif args.algorithm == "FedGen":
            from flcore.servers.servergen import FedGen
            server = FedGen(args, i)

        elif args.algorithm == "FD":
            from flcore.servers.serverfd import FD
            server = FD(args, i)

        elif args.algorithm == "LG-FedAvg":
            from flcore.servers.serverlg import LG_FedAvg
            server = LG_FedAvg(args, i)

        elif args.algorithm == "FML":
            from flcore.servers.serverfml import FML
            server = FML(args, i)

        elif args.algorithm == "FedKD":
            from flcore.servers.serverkd import FedKD
            server = FedKD(args, i)

        elif args.algorithm == "FedGH":
            from flcore.servers.servergh import FedGH
            server = FedGH(args, i)

        elif args.algorithm == "FedRE":
            from flcore.servers.serverre import FedRE
            server = FedRE(args, i)

        elif args.algorithm == "FedTGP":
            from flcore.servers.servertgp import FedTGP
            server = FedTGP(args, i)
            
        elif args.algorithm == "FedKTL-stylegan-xl":
            from flcore.servers.serverktl_stylegan_xl import FedKTL as FedKTL_stylegan_xl
            server = FedKTL_stylegan_xl(args, i)

        elif args.algorithm == "FedKTL-stylegan-3":
            from flcore.servers.serverktl_stylegan_3 import FedKTL as FedKTL_stylegan_3
            server = FedKTL_stylegan_3(args, i)

        elif args.algorithm == "FedKTL-stable-diffusion":
            from flcore.servers.serverktl_stable_diffusion import FedKTL as FedKTL_stable_diffusion
            server = FedKTL_stable_diffusion(args, i)

        elif args.algorithm == "FedMRL":
            from flcore.servers.servermrl import FedMRL
            server = FedMRL(args, i)
        #在此实现自己的算法
        elif args.algorithm == 'FedWZ':
            from flcore.servers.serverwz import FedWZ
            server = FedWZ(args, i)
        elif args.algorithm == 'FedHAS':
            from flcore.servers.serverHAS import FedHAS
            server = FedHAS(args, i)
        elif args.algorithm == 'PFedAFM':
            from flcore.servers.serverafm import PFedAFM
            server = PFedAFM(args, i)
        elif args.algorithm == 'ADRALPFL':
            from flcore.servers.serveradra import ADRALPFL
            server = ADRALPFL(args, i)
        elif args.algorithm == 'FedSPU':
            from flcore.servers.serverspu import FedSPU
            server = FedSPU(args, i)
        elif args.algorithm == 'FedARA2':
            from flcore.servers.serverARA2 import FedARA2
            server = FedARA2(args, i)
        elif args.algorithm == 'FedSCE':
            from flcore.servers.serversce import Fedsce
            server = Fedsce(args, i)
        elif args.algorithm == 'FedDAR':
            from flcore.servers.serverDAR import FedDAR
            server = FedDAR(args, i)
        elif args.algorithm == 'FedCLIP':
            from flcore.servers.serverCLIP import FedCLIP
            server = FedCLIP(args, i)
        elif args.algorithm == 'FedTargetProj':
            from flcore.servers.serverTargetProj import FedTargetProj
            server = FedTargetProj(args, i)
        elif args.algorithm == 'FedPer':
            from flcore.servers.serverPer import FedPer
            server = FedPer(args, i)
        elif args.algorithm == 'FedAVG':
            from flcore.servers.serveravg import Fedavg
            server = Fedavg(args, i)
        else:
            raise NotImplementedError

        server.train()

        time_list.append(time.time()-start)

    print(f"\nAverage time cost: {round(np.average(time_list), 2)}s.")
    

    # FedTargetProj reports its client/group post-local performance in train().
    # Avoid generic summaries that mix distinct accuracy scopes.
    if args.algorithm not in ('FedTargetProj', 'FedFewS', 'FedMultiGroupProj'):
        average_data(args.save_file_paths)

    print("All done!")

    reporter.report()


if __name__ == "__main__":
    total_start = time.time()

    parser = argparse.ArgumentParser()
    # general 通用参数  实验目标跑的时候设置为 train
    parser.add_argument('-go', "--goal", type=str, default="test", 
                        help="The goal for this experiment")
    #指定实验使用GPU还是CPU
    parser.add_argument('-dev', "--device", type=str, default="cuda",
                        choices=["cpu", "cuda"])
    #GPU号
    parser.add_argument('-did', "--device_id", type=str, default="0")
    #实验数据集
    parser.add_argument('-data', "--dataset", type=str, default="MNIST")
    #数据集类别数
    parser.add_argument('-ncl', "--num_classes", type=int, default=10)
    #指定客户端模型复杂度
    parser.add_argument('-m', "--model_family", type=str, default="HtM10")
    #本地批次大小
    parser.add_argument('-lbs', "--batch_size", type=int, default=10)
    #本地学习率
    parser.add_argument('-lr', "--local_learning_rate", type=float, default=0.01,
                        help="Local learning rate")
    #学习率衰减
    parser.add_argument('-ld', "--learning_rate_decay", type=bool, default=False)
    #衰减采纳数
    parser.add_argument('-ldg', "--learning_rate_decay_gamma", type=float, default=0.99)
    #全局通信轮次
    parser.add_argument('-gr', "--global_rounds", type=int, default=2000)
    #早停设置1轮次
    parser.add_argument('-tc', "--top_cnt", type=int, default=100, 
                        help="For auto_break")
    #本地训练轮次
    parser.add_argument('-ls', "--local_epochs", type=int, default=1, 
                        help="Multiple update steps in one local epoch.")
    #算法名称
    parser.add_argument('-algo', "--algorithm", type=str, default="FedAvg")
    parser.add_argument('--target_client_id', type=int, default=0,
                        help="Fixed target client for FedTargetProj.")
    parser.add_argument('--target_proj_mode', choices=['avg', 'target_only', 'projection', 'layer_mask', 'layer_mask_budget', 'layer_softmax', 'layer_relu', 'projection_local', 'layer_projection_global', 'layer_projection_local', 'projection_same_label', 'projection_cross_label', 'projection_softmax', 'projection_history_softmax', 'projection_relu', 'softmax_only', 'apa', 'apa_logit', 'dwa_soft', 'dwa_soft_projection', 'dwa_adaptive_self', 'dwa_adaptive_self_projection', 'meta_projection_fixed', 'group_avg_all', 'group_avg_only', 'group_projection_softmax', 'group_softmax_only', 'feedback_avg', 'feedback_avg_self', 'feedback_projection_self'],
                        default='projection', help="FedTargetProj server rule; feedback_projection_self is deferred pending a Projection reference definition.")
    parser.add_argument('--meta_c0_split', default='', help='Immutable C0 train/validation index manifest.')
    parser.add_argument('--projection_self_weight', type=float, default=None,
                        help='Softmax target mass; old modes omitted=sample weight; history mode omitted=.125.')
    parser.add_argument('--feedback_anchor_weight', type=float, default=None,
                        help='feedback_avg_self only: retained S_t fraction, default .125; not a C0 upload weight.')
    parser.add_argument('--target_prox_mu', type=float, default=0.,
                        help='Independent low-rank Prox coefficient for projection_softmax or feedback_avg+helpers; zero retains old training.')
    parser.add_argument('--target_prox_scope', choices=['helpers', 'all'], default='helpers')
    parser.add_argument('--target_head_mode', choices=['shared', 'local'], default='shared',
                        help='Local fc3 is supported only by synchronous avg or projection_softmax with self weight .125; default shares all parameters.')
    from utils.target_head_l2 import add_head_l2_options
    add_head_l2_options(parser)
    from utils.target_z2 import add_options as add_target_z2_options
    add_target_z2_options(parser)
    from utils.projection_history import add_options as add_history_options
    add_history_options(parser)
    from utils.target_c0_replay import add_options as add_target_replay_options
    from utils import target_curriculum
    target_curriculum.add_options(parser)
    add_target_replay_options(parser)
    parser.add_argument('--target_local_schedule', choices=['joint', 'fedrep'], default='joint')
    parser.add_argument('--fedrep_head_epochs', type=int, default=5,
                        help='FedRep-style avg/local only: five head epochs followed by -ls 5 backbone epochs; total ten data epochs.')
    parser.add_argument('--head_diag_collect', action='store_true', help='Save independent C0 post-local head diagnostic snapshots; no online retraining.')
    parser.add_argument('--head_diag_rounds', default='10,20,30', help='Completed rounds (loop_round+1) for head snapshots.')
    parser.add_argument('--head_diag_dir', default='', help='Independent head snapshot root, outside model/log trees.')
    parser.add_argument('--target_group_ids', default=None, help='Fixed group IDs; group modes default to 0,1,2,3,4,6,7.')
    parser.add_argument('--target_group_weight', type=float, default=None,
                        help='group_projection_softmax/group_softmax_only group mass; omitted uses train sample fraction.')
    parser.add_argument('--meta_collect_snapshots', action='store_true')
    parser.add_argument('--meta_snapshot_rounds', default='20,50,80,100')
    parser.add_argument('--meta_snapshot_dir', default='')
    parser.add_argument('--meta_weight_file', default='')
    parser.add_argument('--dwa_distance_eps', type=float, default=1e-12,
                        help='Positive epsilon added to DWA squared full-W distances.')
    parser.add_argument('--apa_logit_lr', type=float, default=0.01)
    parser.add_argument('--apa_server_lr', type=float, default=0.01)
    parser.add_argument('--apa_momentum', type=float, default=0.9)
    parser.add_argument('--apa_self_weight', type=float, default=0.5,
                        help="APA target weight set after clipping, BEFORE normalization.")
    parser.add_argument('--seed', type=int, default=0,
                        help="Comparison: public initialization and training seed; legacy FedTargetProj training seed. Original FedFewS random protocol is unchanged.")
    #参与比例
    parser.add_argument('-jr', "--join_ratio", type=float, default=1.0,
                        help="Ratio of clients per round")
    #是否设置随机参与
    parser.add_argument('-rjr', "--random_join_ratio", type=bool, default=False,
                        help="Random ratio of clients per round")
    #客户端个数
    parser.add_argument('-nc', "--num_clients", type=int, default=2,
                        help="Total number of clients")
    #
    parser.add_argument('-pv', "--prev", type=int, default=0,
                        help="Previous Running times")
    #
    parser.add_argument('-t', "--times", type=int, default=1,
                        help="Running times")
    #多少个通信轮次评估一次
    parser.add_argument('-eg', "--eval_gap", type=int, default=1,
                        help="Rounds gap for evaluation")
    #结果文件保存位置
    parser.add_argument('-sfn', "--save_folder_name", type=str, default='temp')
    parser.add_argument('--training_log_root', default='training_logs',
                        help='Log-only root, separate from checkpoints; each process creates a folder and ZIP.')
    parser.add_argument('--run_log_dir', default='',
                        help='Explicit process log folder; contains train.log and per-run metrics.')
    #是否早停
    parser.add_argument('-ab', "--auto_break", type=bool, default=False)
    #特征维度
    parser.add_argument('-fd', "--feature_dim", type=int, default=512)
    #文本任务  字典大小
    parser.add_argument('-vs', "--vocab_size", type=int, default=80, 
                        help="Set this for text tasks. 80 for Shakespeare. 32000 for AG_News and SogouNews.")
    #句子最大长度
    parser.add_argument('-ml', "--max_len", type=int, default=200)
    #模型存放文件夹
    parser.add_argument('-mfn', "--models_folder_name", type=str, default='',
                        help="The folder of pre-trained models")
    parser.add_argument("--final-model-root", type=str, default="./final_models",
                        help="Folder for isolated per-run final model snapshots grouped by dataset/algorithm/model/partition.")
    #从训练数据集采样部分数据？
    parser.add_argument('-fs', "--few_shot", type=int, default=0)
    # practical  模拟真实世界参数
    parser.add_argument('-cdr', "--client_drop_rate", type=float, default=0.0,
                        help="Rate for clients that train but drop out")
    parser.add_argument('-tsr', "--train_slow_rate", type=float, default=0.0,
                        help="The rate for slow clients when training locally")
    parser.add_argument('-ssr', "--send_slow_rate", type=float, default=0.0,
                        help="The rate for slow clients when sending global model")
    parser.add_argument('-ts', "--time_select", type=bool, default=False,
                        help="Whether to group and select clients at each round according to time cost")
    parser.add_argument('-tth', "--time_threthold", type=float, default=10000,
                        help="The threthold for droping slow clients")
    parser.add_argument('-exp_name', "--exp_name", type=str, default="FedAVG")

    # FedProto  特有参数
    parser.add_argument('-lam', "--lamda", type=float, default=1.0)
    # FedGen
    parser.add_argument('-nd', "--noise_dim", type=int, default=512)
    parser.add_argument('-glr', "--generator_learning_rate", type=float, default=0.005)
    parser.add_argument('-hd', "--hidden_dim", type=int, default=512)
    parser.add_argument('-se', "--server_epochs", type=int, default=100)
    # FML
    parser.add_argument('-al', "--alpha", type=float, default=1.0)
    parser.add_argument('-bt', "--beta", type=float, default=1.0)
    # FedKD
    parser.add_argument('-mlr', "--mentee_learning_rate", type=float, default=0.01)
    parser.add_argument('-Ts', "--T_start", type=float, default=0.95)
    parser.add_argument('-Te', "--T_end", type=float, default=0.98)
    # FedGH  服务器微调head的学习率
    parser.add_argument('-slr', "--server_learning_rate", type=float, default=0.01)
    # FedRE
    parser.add_argument('-re_samples', "--re_samples", type=int, default=1,
                        help="Number of entangled representations uploaded by each selected client.")
    parser.add_argument('-hbs', "--head_batch_size", type=int, default=10,
                        help="Batch size for FedRE server head training.")
    # FedTGP
    parser.add_argument('-mart', "--margin_threthold", type=float, default=100.0)
    # FedKTL
    parser.add_argument('-GPath', "--generator_path", type=str, default='stylegan/stylegan-xl-models/imagenet64.pkl')
    parser.add_argument('-prompt', "--stable_diffusion_prompt", type=str, default='a cat')
    parser.add_argument('-sbs', "--server_batch_size", type=int, default=100)
    parser.add_argument('-gbs', "--gen_batch_size", type=int, default=4,
                        help="Not related to the performance. A small value saves GPU memory.")
    parser.add_argument('-mu', "--mu", type=float, default=50.0)
    # FedMRL
    parser.add_argument('-sfd', "--sub_feature_dim", type=int, default=128)

    #FedWZ FedARA
    parser.add_argument('-align_epoch', "--align_epoch", type=int, default=1)
    parser.add_argument('-is_regular', "--is_regular", type=int, default=0)
    parser.add_argument('-regular_lamda', "--regular_lamda", type=float, default=5e-4)
    parser.add_argument('-align_lr', "--align_lr", type=float, default=0.01)
    parser.add_argument('-a_m', "--align_method", type=int, default=1)
    parser.add_argument('-klT', "--kl_Tim", type=int, default=1)
    parser.add_argument('-kl_lamda', "--kl_lamda", type=float, default=0.1)
    parser.add_argument('-mse_lamda', "--mse_lamda", type=float, default=1.0)
    #PFedAFM
    parser.add_argument('-alpha_lr', "--alpha_lr", type=float, default=0.01)
    #是否进行本地对齐
    parser.add_argument('-wo_local','--wo_local',  type=int, default=1)
    
    # FedSCE
    parser.add_argument('-rank','--rank', type=int, default=3, help="rank parameter")
    parser.add_argument('-l_i', "--layer_idx", type=int, default=30,help="layer number of subspace")
    parser.add_argument('-gap',"--gap", type=int, default=5, help="The gap between subspace update")
    parser.add_argument('-sce_lam', "--sce_lamda", type=float, default=0.1)
    
    #DAR 
    parser.add_argument('-Con_lamda','--Con_lamda',  type=float, default=1.0)
    parser.add_argument('-Rel_lamda','--Rel_lamda',  type=float, default=1.0) 
    parser.add_argument('-which_con','--which_con',  type=str, default='sim')
    parser.add_argument('-hard_negative_mining', '--hard_negative_mining', 
                    action='store_true', default=False,
                    help='是否使用硬负样本挖掘 (默认为False)') 
    parser.add_argument('-is_TT_Decom', '--is_TT_Decom', 
                    action='store_true', default=False,
                    help='是否使用TT分解 (默认为False)') 
    parser.add_argument('-topk','--topk',  type=int, default=5)
    parser.add_argument('-Con_T','--Con_T',  type=float, default=0.1) 

    # CLIP contrastive_lamda
    parser.add_argument('-Cos_lamda','--Cos_lamda',  type=float, default=1.0)
    parser.add_argument('-temperature','--temperature',  type=float, default=0.1)
    parser.add_argument('-struct_lamda','--struct_lamda',  type=float, default=0.1)
    parser.add_argument('-rel_lamda','--rel_lamda',  type=float, default=0.1)
    # === 新增：数据异构性控制参数 ===
    parser.add_argument('-niid', "--niid", type=int, default=1, help="1 for Non-IID, 0 for IID")
    parser.add_argument('-pt', "--partition", type=str, default="dir", choices=['dir', 'pat', 'exdir'], help="Partition strategy")
    parser.add_argument('-dir_alpha', "--dir_alpha", type=float, default=0.1, help="Dirichlet coefficient (alpha)")
    parser.add_argument('-cpc', "--class_per_client", type=int, default=6, help="Classes per client (for pat)")
    # === 新增：断点续训控制参数 ===
    parser.add_argument('-resume', '--resume', action='store_true', default=False, 
                        help="是否从上一次意外中断的 checkpoint 继续训练")
    parser.add_argument('-v_mse_lamda', "--v_mse_lamda", type=float, default=0.0, help="clip vision loss")
    parser.add_argument('-anchor_tau', "--anchor_tau", type=float, default=1.0, help="anchor loss tau")
    parser.add_argument(
        "--use_asymmetric_lr",
        type=int,
        choices=[0, 1],
        default=0,
        help=(
            "FedCLIP low-rank learning-rate mode: 0 uses matched learning "
            "rates; 1 uses u_lr_ratio*lr for U, v_lr_ratio*lr for V, "
            "and lr for other parameters."
        ),
    )
    parser.add_argument(
        "--u_lr_ratio",
        type=float,
        default=0.1,
        help="Learning-rate ratio for U parameters when asymmetric LR is enabled.",
    )
    parser.add_argument(
        "--v_lr_ratio",
        type=float,
        default=1.0,
        help="Learning-rate ratio for V parameters when asymmetric LR is enabled.",
    )
    parser.add_argument(
        "--resnet_clip_legacy",
        type=int,
        choices=[0, 1],
        default=0,
        help=(
            "Use the original four-stage depth-anchor ResNet CLIP alignment; "
            "disabled by default in favor of direct final-stage alignment."
        ),
    )
    parser.add_argument(
        "--resnet_clip_levels",
        type=int,
        choices=[0, 1, 2, 3, 4],
        default=1,
        help="Number of deepest ResNet stages used for CLIP alignment in non-legacy mode.",
    )
    parser.add_argument(
        "--resnet_clip_anchor_mode",
        type=str,
        choices=["depth", "final"],
        default="final",
        help="Use depth-matched or final CLIP text anchors for selected ResNet stages.",
    )
    parser.add_argument(
        "--resnet_clip_weighting",
        type=str,
        choices=["equal", "deep"],
        default="equal",
        help="Use equal or depth-increasing [1,2,4,8] ResNet stage loss weights.",
    )
    parser.add_argument(
        "--resnet_clip_final_projector",
        type=int,
        choices=[0, 1],
        default=0,
        help="Apply a trainable 512-to-512 projector to S4 in non-legacy mode.",
    )
    parser.add_argument(
        "--enable_ce_anchor_diagnostics",
        type=int,
        choices=[0, 1],
        default=0,
        help="Enable scheduled CE/anchor/regularization U/V gradient diagnostics.",
    )
    parser.add_argument(
        "--enable_virtual_step_diagnostics",
        type=int,
        choices=[0, 1],
        default=0,
        help="Enable scheduled virtual one-step cross-loss diagnostics.",
    )
    parser.add_argument(
        "--diagnostic_rounds",
        type=str,
        default="1,20,50",
        help="Comma-separated one-based communication rounds to diagnose; empty means all rounds.",
    )
    parser.add_argument(
        "--diagnostic_client_ids",
        type=str,
        default="0,10,19",
        help="Comma-separated client IDs to diagnose; empty means all selected clients.",
    )
    parser.add_argument(
        "--enable_agg_path_diagnostics",
        type=int,
        choices=[0, 1],
        default=0,
        help=(
            "Log cross-client U/V full-W path consistency, post-Avg SVD "
            "truncation, and pre-local downloaded-model accuracy."
        ),
    )
    parser.add_argument(
        "--agg_diagnostic_rounds",
        type=str,
        default="1,5,10,20,30,40,50,60,70,80,90,100",
        help=(
            "Comma-separated one-based human communication rounds for "
            "aggregation-path diagnostics; empty means every round. Path and "
            "truncation from loop i are labeled i+1, while the next pre-local "
            "send is aligned to that aggregation round. Initial pre-local "
            "evaluation at round 0 is always recorded when enabled."
        ),
    )
    parser.add_argument(
        "--agg_diagnostic_output_dir",
        type=str,
        default="",
        help=(
            "Directory for aggregation diagnostic CSV files. Empty uses "
            "FEDCLIP_TRAIN_LOG_DIR (the train.log directory), then redirected "
            "stdout, then the isolated run directory."
        ),
    )
    parser.add_argument(
        "--virtual_step_scale",
        type=float,
        default=1.0,
        help="Scale applied to the current U/V learning rate for virtual diagnostic steps.",
    )
    parser.add_argument(
        "--use_loss_specific_u_scaling",
        type=int,
        choices=[0, 1],
        default=0,
        help="Use independently scaled CE/anchor/regularization gradients for U factors.",
    )
    parser.add_argument(
        "--u_ce_grad_scale",
        type=float,
        default=1.0,
        help="Scale for the CE contribution to U gradients.",
    )
    parser.add_argument(
        "--u_anchor_grad_scale",
        type=float,
        default=1.0,
        help="Scale for the CLIP-anchor contribution to U gradients.",
    )
    parser.add_argument(
        "--u_reg_grad_scale",
        type=float,
        default=1.0,
        help="Scale for the regularization contribution to U gradients.",
    )
    parser.add_argument("--h5_result_root", type=str, default="./h5_results",
                        help="Structured root directory for H5 convergence/result files")
    parser.add_argument('-clip_cpu_threads', "--clip_cpu_threads", type=int, default=4, help="Max CPU threads used by FedCLIP CLIP-anchor helpers; set 0 to disable")
    from utils.fedfews_options import add_fedfews_arguments
    add_fedfews_arguments(parser)
    from utils.cnn512_control import add_control_arguments, validate_control
    add_control_arguments(parser)
    from utils.multi_group_options import add_multi_group_arguments
    add_multi_group_arguments(parser)

    if parser.parse_known_args()[0].algorithm == 'FedMultiGroupProj':
        # Defaults only for this new entry; explicit CLI values still override.
        parser.set_defaults(model_family='CNN-512', dataset='Cifar100', num_classes=100, num_clients=20,
            local_epochs=5, batch_size=16, local_learning_rate=.005, global_rounds=100, eval_gap=1,
            partition='pat', class_per_client=20, join_ratio=1., seed=0, control_eval_scope='all')

    if parser.parse_known_args()[0].algorithm == "FedTargetProj" and not parser.parse_known_args()[0].cnn512_control:
        parser.set_defaults(is_regular=1)
    args = parser.parse_args()
    args._target_curriculum_explicit=any(arg.startswith('--target_curriculum_') for arg in sys.argv)
    try:
        target_curriculum.validate(args)
        target_curriculum.ensure_names(args)
    except ValueError as error:
        parser.error(str(error))
    from utils.target_z2 import validate as validate_target_z2,ensure_names as ensure_target_z2_names,enabled as target_z2_enabled
    from utils.target_c0_replay import validate as validate_target_replay,ensure_names as ensure_target_replay_names
    try:
        validate_target_z2(args)
        validate_target_replay(args)
        from utils.projection_history import validate as validate_history
        validate_history(args)
    except ValueError as error:
        parser.error(str(error))
    from utils.target_head_l2 import validate_head_l2, ensure_head_l2_names
    try:
        validate_head_l2(args)
    except ValueError as error:
        parser.error(str(error))
    from utils.fedfews_options import validate_fedfews
    try:
        validate_control(args)
        validate_fedfews(args)
    except ValueError as error:
        parser.error(str(error))
    from utils.target_local_schedule import validate_local_schedule, ensure_schedule_names
    try:
        validate_local_schedule(args)
    except ValueError as error:
        parser.error(str(error))
    from utils.head_diagnostic_options import validate_head_diagnostic, ensure_head_diagnostic_names
    try:
        validate_head_diagnostic(args)
    except ValueError as error:
        parser.error(str(error))
    from utils.target_head import validate_target_head, ensure_head_names
    try:
        validate_target_head(args)
    except ValueError as error:
        parser.error(str(error))
    from utils.feedback_options import FEEDBACK_MODES, feedback_tag, ensure_feedback_names, validate_feedback_options
    try:
        validate_feedback_options(args)
    except ValueError as error:
        parser.error(str(error))
    from utils.target_prox_options import validate_target_prox, ensure_prox_names
    try:
        validate_target_prox(args.target_prox_mu, args.target_prox_scope, args.algorithm,
            args.target_proj_mode, args.target_client_id, args.projection_self_weight,
            args.meta_c0_split, args.meta_collect_snapshots)
    except ValueError as error:
        parser.error(str(error))
    args.target_prox_experiment = not args.cnn512_control and (args.target_prox_mu > 0 or (
        args.algorithm == 'FedTargetProj' and args.target_proj_mode == 'projection_softmax'
        and any(arg in ('--target_prox_mu', '--target_prox_scope') or arg.startswith(
            ('--target_prox_mu=', '--target_prox_scope=')) for arg in sys.argv)))
    from utils.target_group_options import GROUP_MODES, validate_group_options, group_tag
    if args.target_proj_mode in GROUP_MODES or args.target_group_ids is not None or args.target_group_weight is not None:
        try:
            if args.algorithm != "FedTargetProj":
                raise ValueError("Group options require algorithm FedTargetProj.")
            members = validate_group_options(args.target_group_ids, args.target_group_weight,
                args.target_proj_mode, args.num_clients, args.meta_c0_split, args.meta_collect_snapshots)
            args.target_group_ids = members
        except ValueError as error:
            parser.error(str(error))
    if args.projection_self_weight is not None:
        from utils.projection_self_weight import validate_projection_self_weight
        try:
            if args.algorithm != "FedTargetProj":
                raise ValueError("projection_self_weight requires FedTargetProj with a supported single-target softmax mode.")
            validate_projection_self_weight(args.projection_self_weight, args.target_proj_mode, args.meta_c0_split)
        except ValueError as error:
            parser.error(str(error))

    if args.clip_cpu_threads > 0 and args.algorithm != 'FedFewS':
        torch.set_num_threads(args.clip_cpu_threads)
        try:
            torch.set_num_interop_threads(max(1, min(args.clip_cpu_threads, 4)))
        except RuntimeError:
            pass

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id

    if args.device == "cuda" and not torch.cuda.is_available():
        print("\ncuda is not avaiable.\n")
        args.device = "cpu"
    # 获取当前时间并格式化为 "YYYY-MM-DD HH:MM:SS"
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if args.projection_self_weight is not None:
        from utils.projection_self_weight import self_weight_tag
        tag = self_weight_tag(args.projection_self_weight)
        named = any(arg in ("-exp_name", "--exp_name") or arg.startswith(("-exp_name=", "--exp_name=")) for arg in sys.argv)
        provided_name = args.exp_name if named else f"algo_{args.algorithm}-dataset{args.dataset}-{current_time}"
        if args.target_proj_mode == "softmax_only" and "softmax_only" not in provided_name:
            provided_name += "-softmax_only"
        args.exp_name = provided_name if tag in provided_name else f"{provided_name}-{tag}"
    elif args.algorithm == "FedTargetProj" and args.target_proj_mode in FEEDBACK_MODES:
        named = any(arg in ("-exp_name", "--exp_name") or arg.startswith(("-exp_name=", "--exp_name=")) for arg in sys.argv)
        tag = feedback_tag(args.target_proj_mode, args.feedback_anchor_weight)
        provided_name = args.exp_name if named else f"target0_seed{args.seed}-{current_time}"
        args.exp_name = provided_name if tag in provided_name else f"{provided_name}-{tag}"
    elif args.algorithm == "FedTargetProj" and args.target_proj_mode in GROUP_MODES:
        named = any(arg in ("-exp_name", "--exp_name") or arg.startswith(("-exp_name=", "--exp_name=")) for arg in sys.argv)
        if not named:
            args.exp_name = f"{group_tag(args.target_group_ids)}_seed{args.seed}_{args.target_proj_mode}-{current_time}"
        if args.target_proj_mode == "group_softmax_only":
            tag = "beta_sample" if args.target_group_weight is None else "beta" + str(args.target_group_weight).replace(".", "p")
            if "group_softmax_only" not in args.exp_name:
                args.exp_name += "-group_softmax_only"
            if tag not in args.exp_name:
                args.exp_name += "-" + tag
    elif target_z2_enabled(args):
        named = any(arg in ('-exp_name', '--exp_name') or arg.startswith(('-exp_name=', '--exp_name=')) for arg in sys.argv)
        if not named:
            args.exp_name = f'target{args.target_client_id}_seed{args.seed}_{args.target_proj_mode}-{current_time}'
    elif args.algorithm == 'FedTargetProj' and args.target_head_l2_lambda > 0:
        named = any(arg in ('-exp_name', '--exp_name') or arg.startswith(('-exp_name=', '--exp_name=')) for arg in sys.argv)
        if not named:
            args.exp_name = f'target{args.target_client_id}_seed{args.seed}_avg_local_head-{current_time}'
    elif args.algorithm == 'FedMultiGroupProj':
        named = any(arg in ('-exp_name', '--exp_name') or arg.startswith(('-exp_name=', '--exp_name=')) for arg in sys.argv)
        if not named:
            args.exp_name = f'MultiGroup_K{args.num_server_models}_{args.multi_group_mode}_seed{args.seed}-{current_time}'
    elif args.algorithm == 'FedFewS' or args.cnn512_control:
        named = any(arg in ('-exp_name', '--exp_name') or arg.startswith(('-exp_name=', '--exp_name=')) for arg in sys.argv)
        if not named:
            args.exp_name = f'FedFewS-{args.dataset}-{current_time}'
    else:
        args.exp_name = f"algo_{args.algorithm}-dataset{args.dataset}-{current_time}"
    ensure_prox_names(args)
    ensure_feedback_names(args)
    ensure_head_names(args)
    ensure_head_l2_names(args)
    ensure_target_z2_names(args)
    ensure_target_replay_names(args)
    from utils.projection_history import ensure_names as ensure_history_names
    ensure_history_names(args)
    ensure_schedule_names(args)
    ensure_head_diagnostic_names(args)
    from utils.multi_group_kd_options import ensure_kd_name
    ensure_kd_name(args)
    from utils.multi_group_proto_options import ensure_proto_name
    ensure_proto_name(args)
    from utils.multi_group_head import ensure_names as ensure_multi_head_names
    ensure_multi_head_names(args)

    if args.algorithm == 'FedMultiGroupProj' and (args.multi_preview or args.control_preview):
        import json
        from utils.multi_group_options import multi_preview
        from common.experiment import jsonable
        print(json.dumps(jsonable(multi_preview(args)), ensure_ascii=False, indent=2))
        sys.exit(0)
    if args.cnn512_control and (args.control_preview or (args.algorithm == 'FedFewS' and args.fedfews_preview)):
        import json
        from utils.cnn512_control import preview_control
        from common.experiment import jsonable
        print(json.dumps(jsonable(preview_control(args)), ensure_ascii=False, indent=2))
        sys.exit(0)
    if args.algorithm == 'FedFewS' and args.fedfews_preview:
        import json
        from common.client_data import audit_image_clients
        from common.experiment import jsonable, environment
        print(json.dumps(jsonable(dict(training_started=False, args=vars(args), data=audit_image_clients(args),
                         environment=environment(), model='common.models.CNN_512' if args.model_family == 'CNN-512' else 'common.models.FedAvgCNN',
                         objective=f'CE only; SGD momentum=0, weight_decay=0; clip={args.local_grad_clip}; no F/Prox/SVD',
                         data_epochs_per_client=args.num_server_models * args.local_epochs,
                         actual_train_count=args.global_rounds+1)), ensure_ascii=False, indent=2))
        sys.exit(0)


    # if args.dataset == "mnist" or args.dataset == "fmnist":
    #     generate_mnist('../dataset/mnist/', args.num_clients, 10, args.niid)
    # elif args.dataset == "Cifar10" or args.dataset == "Cifar100":
    #     generate_cifar10('../dataset/Cifar10/', args.num_clients, 10, args.niid)
    # else:
    #     generate_synthetic('../dataset/synthetic/', args.num_clients, 10, args.niid)

    # with torch.profiler.profile(
    #     activities=[
    #         torch.profiler.ProfilerActivity.CPU,
    #         torch.profiler.ProfilerActivity.CUDA],
    #     profile_memory=True, 
    #     on_trace_ready=torch.profiler.tensorboard_trace_handler('./log')
    #     ) as prof:
    # with torch.autograd.profiler.profile(profile_memory=True) as prof:
    from utils.training_logs import training_log_session
    with training_log_session(args):
        print("=" * 50)
        for arg in vars(args):
            print(arg, '=', getattr(args, arg))
        print("=" * 50)
        run(args)

    
    # print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=20))
    # print(f"\nTotal time cost: {round(time.time()-total_start, 2)}s.")
