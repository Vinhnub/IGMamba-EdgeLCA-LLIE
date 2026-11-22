import argparse


def _str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def resolve_fg_mode(opt) -> str:
    """
    Resolve FocusingGradientLoss mode ('dark' | 'light' | 'balance').
    `--fg_mode` takes precedence when provided; otherwise falls back to `--dark_focus`.
    """
    if getattr(opt, 'fg_mode', None) is not None:
        return opt.fg_mode.lower()
    if opt.dark_focus is True:
        return 'dark'
    if opt.dark_focus is False:
        return 'light'
    return 'balance'


def option():
    parser = argparse.ArgumentParser(description='IGELNet / CIDNet Training Options')

    # Training settings
    parser.add_argument('--batchSize', type=int, default=8, help='training batch size per process')
    parser.add_argument('--cropSize', type=int, default=384, help='image crop size (patch size)')
    parser.add_argument('--nEpochs', type=int, default=1000, help='number of epochs to train')
    parser.add_argument('--start_epoch', type=int, default=0, help='resume from checkpoint epoch (>0)')
    parser.add_argument('--snapshots', type=int, default=10, help='checkpoint & validation interval (epochs)')
    parser.add_argument('--lr', type=float, default=1e-4, help='initial learning rate')
    parser.add_argument('--gpu_mode', type=_str2bool, default=True)
    parser.add_argument('--shuffle', type=_str2bool, default=True)
    parser.add_argument('--threads', type=int, default=4, help='number of dataloader workers')

    # Model & Ablation selection
    parser.add_argument(
        '--model_arch',
        type=str,
        default='igelnet',
        choices=['igelnet', 'wo_edge', 'wo_three', 'sa_mamba', 'lca_mamba'],
        help=(
            'Model architecture to train: '
            'igelnet (EdgeLCA + IGMamba), wo_edge (I_LCA + IGMamba), '
            'wo_three (I_LCA + StandardMamba), sa_mamba (Self-Attention vs. StandardMamba ablation), '
            'lca_mamba (Cross-LCA vs. StandardMamba ablation).'
        ),
    )
    parser.add_argument(
        '--ablation_case',
        type=str,
        default='mamba_sa',
        help=(
            'Variant key when --model_arch is sa_mamba '
            '(mamba_mamba, sa_sa, sa_mamba, mamba_sa) or lca_mamba '
            '(mamba_mamba, lca_lca, mamba_lca, lca_mamba).'
        ),
    )
    parser.add_argument('--use_delta_mod', type=_str2bool, default=True, help='Enable Delta modulation in IGMamba')
    parser.add_argument('--use_c_mod', type=_str2bool, default=True, help='Enable C query modulation in IGMamba')

    # LR Scheduler
    parser.add_argument('--cos_restart_cyclic', type=_str2bool, default=False)
    parser.add_argument('--cos_restart', type=_str2bool, default=True)
    parser.add_argument('--warmup_epochs', type=int, default=3, help='LR warmup epochs')
    parser.add_argument('--start_warmup', type=_str2bool, default=True, help='enable LR warmup')

    # Training datasets
    parser.add_argument('--data_train_lol_blur', type=str, default='./datasets/LOL_blur/train')
    parser.add_argument('--data_train_lol_v1', type=str, default='/kaggle/input/datasets/vinhnub/lolv1111/LOLv1/train')
    parser.add_argument('--data_train_lolv2_real', type=str, default='/kaggle/input/datasets/vinhnub/lolv2-real/LOLv2-real/Train')
    parser.add_argument('--data_train_lolv2_syn', type=str, default='/kaggle/input/datasets/vinhnub/lolv2-synthetic/Train')
    parser.add_argument('--data_train_SID', type=str, default='C:/Users/admin/Downloads/Sony_total_dark/Sony_total_dark/train')
    parser.add_argument('--data_train_SICE', type=str, default='./datasets/SICE/Dataset/train')
    parser.add_argument('--data_train_fivek', type=str, default='./datasets/FiveK/train')
    parser.add_argument('--data_train_small', type=str, default='./dataset/SMALL/train')

    # Validation inputs
    parser.add_argument('--data_val_lol_blur', type=str, default='./datasets/LOL_blur/eval/low_blur')
    parser.add_argument('--data_val_lol_v1', type=str, default='/kaggle/input/datasets/vinhnub/lolv1111/LOLv1/test/low')
    parser.add_argument('--data_val_lolv2_real', type=str, default='/kaggle/input/datasets/vinhnub/lolv2-real/LOLv2-real/Test/Input')
    parser.add_argument('--data_val_lolv2_syn', type=str, default='/kaggle/input/datasets/vinhnub/lolv2-synthetic/Test/Input')
    parser.add_argument('--data_val_SID', type=str, default='C:/Users/admin/Downloads/Sony_total_dark/Sony_total_dark/eval/short')
    parser.add_argument('--data_val_SICE_mix', type=str, default='./datasets/SICE/Dataset/eval/test')
    parser.add_argument('--data_val_SICE_grad', type=str, default='./datasets/SICE/Dataset/eval/test')
    parser.add_argument('--data_test_fivek', type=str, default='./datasets/FiveK/test/input')
    parser.add_argument('--data_val_small', type=str, default='./dataset/SMALL/val/low')

    # Validation ground truth
    parser.add_argument('--data_valgt_lol_blur', type=str, default='./datasets/LOL_blur/eval/high_sharp_scaled/')
    parser.add_argument('--data_valgt_lol_v1', type=str, default='/kaggle/input/datasets/vinhnub/lolv1111/LOLv1/test/high/')
    parser.add_argument('--data_valgt_lolv2_real', type=str, default='/kaggle/input/datasets/vinhnub/lolv2-real/LOLv2-real/Test/GT/')
    parser.add_argument('--data_valgt_lolv2_syn', type=str, default='/kaggle/input/datasets/vinhnub/lolv2-synthetic/Test/GT/')
    parser.add_argument('--data_valgt_SID', type=str, default='C:/Users/admin/Downloads/Sony_total_dark/Sony_total_dark/eval/long/')
    parser.add_argument('--data_valgt_SICE_mix', type=str, default='./datasets/SICE/Dataset/eval/target/')
    parser.add_argument('--data_valgt_SICE_grad', type=str, default='./datasets/SICE/Dataset/eval/target/')
    parser.add_argument('--data_valgt_fivek', type=str, default='./datasets/FiveK/test/target/')
    parser.add_argument('--data_valgt_small', type=str, default='./dataset/SMALL/val/high/')

    parser.add_argument('--val_folder', default='./results/', help='location to save validation images')

    # Loss weights & FocusingGradientLoss mode
    parser.add_argument('--HVI_weight', type=float, default=1.0)
    parser.add_argument('--L1_weight', type=float, default=1.0)
    parser.add_argument('--L2_weight', type=float, default=0.0)
    parser.add_argument('--D_weight', type=float, default=0.5)
    parser.add_argument('--E_weight', type=float, default=50.0)
    parser.add_argument('--P_weight', type=float, default=0.01)
    parser.add_argument('--LSGD_weight', type=float, default=1.0)
    parser.add_argument(
        '--fg_mode',
        type=str,
        default=None,
        choices=['dark', 'light', 'balance'],
        help='FocusingGradientLoss weighting mode (overrides --dark_focus if set)',
    )
    parser.add_argument(
        '--dark_focus',
        type=_str2bool,
        default=True,
        help='Legacy flag for FocusingGradientLoss (True -> dark, False -> light; use --fg_mode balance for uniform)',
    )
    parser.add_argument(
        '--number_warmup_epoch', '--number_warmup_epochs',
        type=int, default=0,
        help='epochs where Edge and FocusingGradientLoss weights are 0',
    )
    parser.add_argument(
        '--number_transition_epoch', '--number_transition_epochs',
        type=int, default=0,
        help='epochs to linearly ramp Edge and FocusingGradientLoss weights from 0 to 1',
    )

    # Random gamma augmentation
    parser.add_argument('--gamma', type=_str2bool, default=False)
    parser.add_argument('--start_gamma', type=int, default=60)
    parser.add_argument('--end_gamma', type=int, default=120)

    # Gradient diagnostics & clipping
    parser.add_argument('--grad_detect', type=_str2bool, default=False, help='enable autograd anomaly detection')
    parser.add_argument('--grad_clip', type=_str2bool, default=True, help='clip gradient L2 norm after backward()')
    parser.add_argument('--grad_clip_norm', type=float, default=1.0, help='max L2 norm for gradient clipping')

    # Dataset selector
    parser.add_argument(
        '--dataset',
        type=str,
        default='lol_v1',
        choices=[
            'lol_v1', 'lolv2_real', 'lolv2_syn', 'lol_blur',
            'SID', 'SICE_mix', 'SICE_grad', 'fivek', 'small',
        ],
        help='target training dataset (default: %(default)s)',
    )

    return parser
