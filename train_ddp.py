import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import random
import warnings
from datetime import datetime

warnings.filterwarnings('ignore', message='.*Grad strides do not match bucket view strides.*')

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms
from tqdm import tqdm

from data.data import *
from data.options import option, resolve_fg_mode
from data.scheduler import *
from eval import eval
from loss.losses import *
from measure import metrics
from net.CIDNet_Mamba_separable_learning_edge import CIDNet

opt = option().parse_args()


def is_master() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def get_rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def get_world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def seed_torch():
    seed = random.randint(1, 1000000) if is_master() else 0
    if dist.is_initialized():
        seed_tensor = torch.tensor([seed], dtype=torch.long, device='cuda')
        dist.broadcast(seed_tensor, src=0)
        seed = seed_tensor.item() + get_rank()
    else:
        seed = 42 + get_rank()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def train_init():
    if 'LOCAL_RANK' in os.environ:
        local_rank = int(os.environ['LOCAL_RANK'])
        backend = 'gloo' if os.name == 'nt' else 'nccl'
        dist.init_process_group(backend=backend)
        torch.cuda.set_device(local_rank)
    else:
        local_rank = 0
        if torch.cuda.is_available():
            torch.cuda.set_device(0)

    seed_torch()
    cudnn.benchmark = False
    cudnn.deterministic = True
    if opt.gpu_mode and not torch.cuda.is_available():
        raise Exception("No GPU found, please run without --gpu_mode True")
    return local_rank


def get_model_module(model):
    if isinstance(model, (torch.nn.DataParallel, DDP)):
        return model.module
    return model


def create_network():
    if opt.model_arch == 'igelnet':
        return CIDNet(use_delta_mod=opt.use_delta_mod, use_c_mod=opt.use_c_mod)
    if opt.model_arch == 'wo_edge':
        from net.CIDNet_Mamba_separable_learning import CIDNet as CIDNetWoEdge
        return CIDNetWoEdge(use_delta_mod=opt.use_delta_mod, use_c_mod=opt.use_c_mod)
    if opt.model_arch == 'wo_three':
        from net.CIDNet_Mamba_separable_learning_edge_wo_three import CIDNet as CIDNetWoThree
        return CIDNetWoThree()
    if opt.model_arch == 'sa_mamba':
        from net.CIDNet_SA_Mamba_ablation import build_sa_mamba_ablation
        return build_sa_mamba_ablation(opt.ablation_case)
    if opt.model_arch == 'lca_mamba':
        from net.CIDNet_ablation import build_ablation_model
        return build_ablation_model(opt.ablation_case)
    raise ValueError(f"Unsupported --model_arch: {opt.model_arch}")


def train(epoch, local_rank):
    model.train()
    loss_print = 0.0
    pic_cnt = 0
    loss_last_10 = 0.0

    l1_sum = 0.0
    l2_sum = 0.0
    d_sum = 0.0
    p_sum = 0.0
    e_sum = 0.0
    lsgd_sum = 0.0
    exp_sum = 0.0

    pic_last_10 = 0
    train_len = len(training_data_loader)
    step = 0
    torch.autograd.set_detect_anomaly(opt.grad_detect)

    if (
        dist.is_initialized()
        and hasattr(training_data_loader, 'sampler')
        and isinstance(training_data_loader.sampler, DistributedSampler)
    ):
        training_data_loader.sampler.set_epoch(epoch)

    data_iterator = tqdm(training_data_loader) if is_master() else training_data_loader

    for batch in data_iterator:
        im1, im2 = batch[0].cuda(), batch[1].cuda()

        if opt.gamma:
            gamma = random.randint(opt.start_gamma, opt.end_gamma) / 100.0
            input_low = im1 ** gamma
        else:
            input_low = im1

        output_rgb = model(input_low)
        gt_rgb = im2

        model_module = get_model_module(model)
        output_hvi = model_module.HVIT(output_rgb)
        gt_hvi = model_module.HVIT(gt_rgb)

        warmup_epochs = opt.number_warmup_epoch
        transition_epochs = opt.number_transition_epoch
        if epoch <= warmup_epochs:
            warm_up_multiplier = 0.0
        else:
            warm_up_multiplier = min(1.0, (epoch - warmup_epochs) / (transition_epochs + 1e-8))

        l1_rgb = L1_loss(output_rgb, gt_rgb)
        l2_rgb = L2_loss(output_rgb, gt_rgb)
        d_rgb = D_loss(output_rgb, gt_rgb)
        p_rgb = opt.P_weight * P_loss(output_rgb, gt_rgb)[0]
        e_rgb = warm_up_multiplier * E_loss(output_rgb, gt_rgb)
        lsgd_rgb = warm_up_multiplier * LSGD_loss(output_rgb, gt_rgb)
        loss_rgb = l1_rgb + l2_rgb + d_rgb + p_rgb + e_rgb + lsgd_rgb

        l1_hvi = L1_loss(output_hvi, gt_hvi)
        l2_hvi = L2_loss(output_hvi, gt_hvi)
        d_hvi = D_loss(output_hvi, gt_hvi)
        p_hvi = opt.P_weight * P_loss(output_hvi, gt_hvi)[0]
        e_hvi = warm_up_multiplier * E_loss(output_hvi, gt_hvi)
        lsgd_hvi = warm_up_multiplier * LSGD_loss(output_hvi, gt_hvi, is_hvi=True)
        exp_hvi = EXP_loss(output_hvi[:, 2:3, :, :])
        loss_hvi = l1_hvi + l2_hvi + d_hvi + p_hvi + e_hvi + lsgd_hvi + exp_hvi

        loss = loss_rgb + opt.HVI_weight * loss_hvi

        # Optimization step with gradient clipping AFTER backward() and BEFORE step()
        optimizer.zero_grad()
        loss.backward()
        if opt.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), opt.grad_clip_norm, norm_type=2)
        optimizer.step()

        l1_sum += l1_rgb.item() + opt.HVI_weight * l1_hvi.item()
        l2_sum += l2_rgb.item() + opt.HVI_weight * l2_hvi.item()
        d_sum += d_rgb.item() + opt.HVI_weight * d_hvi.item()
        p_sum += p_rgb.item() + opt.HVI_weight * p_hvi.item()
        e_sum += e_rgb.item() + opt.HVI_weight * e_hvi.item()
        lsgd_sum += lsgd_rgb.item() + opt.HVI_weight * lsgd_hvi.item()
        exp_sum += opt.HVI_weight * exp_hvi.item()

        step += 1
        loss_print += loss.item()
        loss_last_10 += loss.item()
        pic_cnt += 1
        pic_last_10 += 1

        if step == train_len and is_master():
            print(
                "===> Epoch[{}]: Total Loss: {:.4f} || L1: {:.4f} | L2: {:.4f} | D(SSIM): {:.4f} | "
                "P(VGG): {:.4f} | Edge: {:.4f} | FG: {:.4f} | EXP: {:.4f} || lr={}.".format(
                    epoch,
                    loss_last_10 / pic_last_10,
                    l1_sum / pic_cnt,
                    l2_sum / pic_cnt,
                    d_sum / pic_cnt,
                    p_sum / pic_cnt,
                    e_sum / pic_cnt,
                    lsgd_sum / pic_cnt,
                    exp_sum / pic_cnt,
                    optimizer.param_groups[0]['lr'],
                )
            )
            loss_last_10 = 0.0
            pic_last_10 = 0
            train_vis_dir = os.path.join(opt.val_folder, 'training')
            os.makedirs(train_vis_dir, exist_ok=True)
            output_img = transforms.ToPILImage()(output_rgb[0].detach().cpu().clamp(0.0, 1.0))
            gt_img = transforms.ToPILImage()(gt_rgb[0].detach().cpu().clamp(0.0, 1.0))
            output_img.save(os.path.join(train_vis_dir, 'test.png'))
            gt_img.save(os.path.join(train_vis_dir, 'gt.png'))

    detailed_losses = {
        'total': loss_print / pic_cnt if pic_cnt > 0 else 0.0,
        'l1': l1_sum / pic_cnt if pic_cnt > 0 else 0.0,
        'l2': l2_sum / pic_cnt if pic_cnt > 0 else 0.0,
        'd': d_sum / pic_cnt if pic_cnt > 0 else 0.0,
        'p': p_sum / pic_cnt if pic_cnt > 0 else 0.0,
        'e': e_sum / pic_cnt if pic_cnt > 0 else 0.0,
        'lsgd': lsgd_sum / pic_cnt if pic_cnt > 0 else 0.0,
        'exp': exp_sum / pic_cnt if pic_cnt > 0 else 0.0,
    }
    return loss_print, pic_cnt, detailed_losses


def checkpoint(epoch, lr=None):
    model_out_path = f"./weights/train/epoch_{epoch}.pth"
    if not is_master():
        return model_out_path

    os.makedirs("./weights/train", exist_ok=True)
    current_lr = lr if lr is not None else optimizer.param_groups[0]['lr']
    checkpoint_dict = {
        'epoch': epoch,
        'state_dict': get_model_module(model).state_dict(),
        'lr': current_lr,
        'optimizer': optimizer.state_dict(),
        'model_arch': opt.model_arch,
        'ablation_case': opt.ablation_case,
        'fg_mode': resolve_fg_mode(opt),
    }
    torch.save(checkpoint_dict, model_out_path)
    print(f"Checkpoint saved to {model_out_path} (lr: {current_lr:.8f})")
    return model_out_path


def load_datasets():
    if is_master():
        print(f'===> Loading datasets: {opt.dataset}')

    if opt.dataset == 'lol_v1':
        train_set = get_lol_training_set(opt.data_train_lol_v1, size=opt.cropSize)
        test_set = get_eval_set(opt.data_val_lol_v1)
    elif opt.dataset == 'lol_blur':
        train_set = get_training_set_blur(opt.data_train_lol_blur, size=opt.cropSize)
        test_set = get_eval_set(opt.data_val_lol_blur)
    elif opt.dataset == 'lolv2_real':
        train_set = get_lol_v2_training_set(opt.data_train_lolv2_real, size=opt.cropSize)
        test_set = get_eval_set(opt.data_val_lolv2_real)
    elif opt.dataset == 'lolv2_syn':
        train_set = get_lol_v2_syn_training_set(opt.data_train_lolv2_syn, size=opt.cropSize)
        test_set = get_eval_set(opt.data_val_lolv2_syn)
    elif opt.dataset == 'SID':
        train_set = get_SID_training_set(opt.data_train_SID, size=opt.cropSize)
        test_set = get_eval_set(opt.data_val_SID)
    elif opt.dataset == 'SICE_mix':
        train_set = get_SICE_training_set(opt.data_train_SICE, size=opt.cropSize)
        test_set = get_SICE_eval_set(opt.data_val_SICE_mix)
    elif opt.dataset == 'SICE_grad':
        train_set = get_SICE_training_set(opt.data_train_SICE, size=opt.cropSize)
        test_set = get_SICE_eval_set(opt.data_val_SICE_grad)
    elif opt.dataset == 'fivek':
        train_set = get_fivek_training_set(opt.data_train_fivek, size=opt.cropSize)
        test_set = get_fivek_eval_set(opt.data_val_fivek)
    elif opt.dataset == 'small':
        train_set = get_small_training_set(opt.data_train_small, size=opt.cropSize)
        test_set = get_small_eval_set(opt.data_val_small)
    else:
        raise Exception("should choose a dataset")

    if dist.is_initialized():
        train_sampler = DistributedSampler(train_set, shuffle=opt.shuffle)
        training_data_loader = DataLoader(
            dataset=train_set,
            num_workers=opt.threads,
            batch_size=opt.batchSize,
            sampler=train_sampler,
            shuffle=False,
        )
    else:
        training_data_loader = DataLoader(
            dataset=train_set,
            num_workers=opt.threads,
            batch_size=opt.batchSize,
            shuffle=opt.shuffle,
        )

    testing_data_loader = DataLoader(
        dataset=test_set, num_workers=opt.threads, batch_size=1, shuffle=False
    )
    return training_data_loader, testing_data_loader


def build_model(local_rank):
    if is_master():
        print(f'===> Building model: arch={opt.model_arch} (ablation_case={opt.ablation_case})')
    model = create_network().cuda()

    checkpoint_data = None
    if opt.start_epoch > 0:
        pth = f"./weights/train/epoch_{opt.start_epoch}.pth"
        if not os.path.exists(pth):
            if is_master():
                raise FileNotFoundError(f"Checkpoint not found at: {pth}")
            return None, None
        checkpoint_data = torch.load(pth, map_location=lambda storage, loc: storage)
        raw_state_dict = checkpoint_data
        if isinstance(checkpoint_data, dict) and 'state_dict' in checkpoint_data:
            raw_state_dict = checkpoint_data['state_dict']
        elif isinstance(checkpoint_data, dict) and 'model' in checkpoint_data:
            raw_state_dict = checkpoint_data['model']
        new_state_dict = {
            (k[7:] if k.startswith('module.') else k): v for k, v in raw_state_dict.items()
        }
        model.load_state_dict(new_state_dict, strict=False)
        if is_master():
            print(f"Loaded weights from {pth}")

    if dist.is_initialized():
        if is_master():
            print(f"===> Using DistributedDataParallel (DDP) across {get_world_size()} GPUs (find_unused_parameters=False)")
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )

    return model, checkpoint_data


def make_scheduler(lr=None):
    train_lr = lr if lr is not None else opt.lr
    optimizer = optim.Adam(model.parameters(), lr=train_lr)
    if opt.cos_restart_cyclic:
        if opt.start_warmup and opt.start_epoch == 0:
            scheduler_step = CosineAnnealingRestartCyclicLR(
                optimizer=optimizer,
                periods=[(opt.nEpochs // 4) - opt.warmup_epochs, (opt.nEpochs * 3) // 4],
                restart_weights=[1, 1],
                eta_mins=[0.0002, 0.0000001],
            )
            scheduler = GradualWarmupScheduler(
                optimizer, multiplier=1, total_epoch=opt.warmup_epochs, after_scheduler=scheduler_step
            )
        else:
            scheduler = CosineAnnealingRestartCyclicLR(
                optimizer=optimizer,
                periods=[opt.nEpochs // 4, (opt.nEpochs * 3) // 4],
                restart_weights=[1, 1],
                eta_mins=[0.0002, 0.0000001],
            )
    elif opt.cos_restart:
        if opt.start_warmup and opt.start_epoch == 0:
            scheduler_step = CosineAnnealingRestartLR(
                optimizer=optimizer,
                periods=[opt.nEpochs - opt.warmup_epochs],
                restart_weights=[1],
                eta_min=1e-7,
            )
            scheduler = GradualWarmupScheduler(
                optimizer, multiplier=1, total_epoch=opt.warmup_epochs, after_scheduler=scheduler_step
            )
        else:
            remaining_epochs = max(1, opt.nEpochs - opt.start_epoch)
            scheduler = CosineAnnealingRestartLR(
                optimizer=optimizer,
                periods=[remaining_epochs],
                restart_weights=[1],
                eta_min=1e-7,
            )
    else:
        raise Exception("should choose a scheduler")
    return optimizer, scheduler


def init_loss():
    fg_mode = resolve_fg_mode(opt)
    if is_master():
        print(f"===> FocusingGradientLoss mode: {fg_mode} (normalized per-sample weight)")
    L1_loss = L1Loss(loss_weight=opt.L1_weight, reduction='mean').cuda()
    L2_loss = L2Loss(loss_weight=opt.L2_weight, reduction='mean').cuda()
    D_loss = SSIM(weight=opt.D_weight).cuda()
    E_loss = EdgeLoss(loss_weight=opt.E_weight).cuda()
    P_loss = PerceptualLoss(
        {'conv1_2': 1, 'conv2_2': 1, 'conv3_4': 1, 'conv4_4': 1},
        perceptual_weight=1.0,
        criterion='mse',
    ).cuda()
    LSGD_loss = FocusingGradientLoss(
        loss_weight=opt.LSGD_weight,
        focus_mode=fg_mode,
        normalize_weight=True,
    ).cuda()
    EXP_loss = ExposureControlLoss(patch_size=16, mean_val=0.6, loss_weight=0.0).cuda()

    return L1_loss, L2_loss, P_loss, E_loss, D_loss, LSGD_loss, EXP_loss


if __name__ == '__main__':
    local_rank = train_init()
    training_data_loader, testing_data_loader = load_datasets()
    model, checkpoint_data = build_model(local_rank)

    resume_lr = None
    if opt.start_epoch > 0:
        if isinstance(checkpoint_data, dict):
            resume_lr = checkpoint_data.get('lr', None)
        if resume_lr is not None:
            if is_master():
                print(f"===> [Resume] Loaded lr from epoch_{opt.start_epoch}: {resume_lr:.8f}")
        else:
            resume_lr = opt.lr
            if is_master():
                print(f"===> [Resume] No lr in checkpoint epoch_{opt.start_epoch}, using default lr: {opt.lr}")
    else:
        if is_master():
            print(f"===> Starting training from epoch 1 with lr: {opt.lr}")

    optimizer, scheduler = make_scheduler(lr=resume_lr)

    if isinstance(checkpoint_data, dict) and 'optimizer' in checkpoint_data:
        try:
            optimizer.load_state_dict(checkpoint_data['optimizer'])
            target_lr = resume_lr if resume_lr is not None else opt.lr
            for param_group in optimizer.param_groups:
                param_group['lr'] = target_lr
            if is_master():
                print("===> Restored optimizer state from checkpoint")
        except Exception as e:
            if is_master():
                print(f"===> Could not restore optimizer state ({e}), using fresh optimizer")

    L1_loss, L2_loss, P_loss, E_loss, D_loss, LSGD_loss, EXP_loss = init_loss()

    psnr, ssim, lpips = [], [], []
    start_epoch = opt.start_epoch if opt.start_epoch > 0 else 0

    fg_mode = resolve_fg_mode(opt)
    metrics_path = None
    if is_master():
        os.makedirs(opt.val_folder, exist_ok=True)
        os.makedirs("./results/training", exist_ok=True)
        now = datetime.now().strftime("%Y-%m-%d-%H%M%S")
        metrics_path = f"./results/training/metrics{now}.md"
        with open(metrics_path, "w") as f:
            f.write(f"dataset: {opt.dataset}\n")
            f.write(f"model_arch: {opt.model_arch}\n")
            if opt.model_arch in ('sa_mamba', 'lca_mamba'):
                f.write(f"ablation_case: {opt.ablation_case}\n")
            f.write(f"use_delta_mod: {opt.use_delta_mod}\n")
            f.write(f"use_c_mod: {opt.use_c_mod}\n")
            f.write(f"lr: {optimizer.param_groups[0]['lr']}\n")
            f.write(f"batch size (per GPU): {opt.batchSize} (world_size={get_world_size()})\n")
            f.write(f"crop size: {opt.cropSize}\n")
            f.write(f"grad_clip: {opt.grad_clip} (max_norm={opt.grad_clip_norm})\n")
            f.write(f"HVI_weight: {opt.HVI_weight}\n")
            f.write(f"L1_weight: {opt.L1_weight}\n")
            f.write(f"L2_weight: {opt.L2_weight}\n")
            f.write(f"D_weight: {opt.D_weight}\n")
            f.write(f"E_weight: {opt.E_weight}\n")
            f.write(f"P_weight: {opt.P_weight}\n")
            f.write(f"LSGD_weight: {opt.LSGD_weight}\n")
            f.write(f"fg_mode: {fg_mode}\n")
            f.write("| Epochs | Total Loss | L1 | L2 | D(SSIM) | P(VGG) | Edge | FG | EXP | PSNR | SSIM | LPIPS | Note |\n")
            f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")

    for epoch in range(start_epoch + 1, opt.nEpochs + start_epoch + 1):
        current_lr = optimizer.param_groups[0]['lr']
        epoch_loss, pic_num, detailed_losses = train(epoch, local_rank)
        scheduler.step()

        if epoch % opt.snapshots == 0:
            model_out_path = checkpoint(epoch, lr=current_lr)

            if is_master():
                norm_size = True
                if opt.dataset == 'lol_v1':
                    output_folder, label_dir = 'LOLv1/', opt.data_valgt_lol_v1
                elif opt.dataset == 'lolv2_real':
                    output_folder, label_dir = 'LOLv2_real/', opt.data_valgt_lolv2_real
                elif opt.dataset == 'lolv2_syn':
                    output_folder, label_dir = 'LOLv2_syn/', opt.data_valgt_lolv2_syn
                elif opt.dataset == 'lol_blur':
                    output_folder, label_dir = 'LOL_blur/', opt.data_valgt_lol_blur
                elif opt.dataset == 'SID':
                    output_folder, label_dir = 'SID/', opt.data_valgt_SID
                elif opt.dataset == 'SICE_mix':
                    output_folder, label_dir, norm_size = 'SICE_mix/', opt.data_valgt_SICE_mix, False
                elif opt.dataset == 'SICE_grad':
                    output_folder, label_dir, norm_size = 'SICE_grad/', opt.data_valgt_SICE_grad, False
                elif opt.dataset == 'fivek':
                    output_folder, label_dir, norm_size = 'fivek/', opt.data_valgt_fivek, False
                elif opt.dataset == 'small':
                    output_folder, label_dir, norm_size = 'SMALL/', opt.data_valgt_small, False

                im_dir = opt.val_folder + output_folder + '*.png'
                is_lol_v1 = (opt.dataset == 'lol_v1')
                is_lolv2_real = (opt.dataset == 'lolv2_real')

                eval(
                    get_model_module(model),
                    testing_data_loader,
                    model_out_path,
                    opt.val_folder + output_folder,
                    norm_size=norm_size,
                    LOL=is_lol_v1,
                    v2=is_lolv2_real,
                    alpha=0.8,
                )

                avg_psnr, avg_ssim, avg_lpips = metrics(im_dir, label_dir, use_GT_mean=False)
                print("===> Avg.PSNR: {:.4f} dB ".format(avg_psnr))
                print("===> Avg.SSIM: {:.4f} ".format(avg_ssim))
                print("===> Avg.LPIPS: {:.4f} ".format(avg_lpips))
                psnr.append(avg_psnr)
                ssim.append(avg_ssim)
                lpips.append(avg_lpips)

                with open(metrics_path, "a") as f:
                    f.write(
                        f"| {epoch} | {detailed_losses['total']:.4f} | {detailed_losses['l1']:.4f} | "
                        f"{detailed_losses['l2']:.4f} | {detailed_losses['d']:.4f} | {detailed_losses['p']:.4f} | "
                        f"{detailed_losses['e']:.4f} | {detailed_losses['lsgd']:.4f} | {detailed_losses['exp']:.4f} | "
                        f"{avg_psnr:.4f} | {avg_ssim:.4f} | {avg_lpips:.4f} | - |\n"
                    )

        if dist.is_initialized():
            dist.barrier()
        torch.cuda.empty_cache()
