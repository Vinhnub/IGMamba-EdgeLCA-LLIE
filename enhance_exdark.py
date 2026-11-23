"""
Script tăng cường ánh sáng (Low-Light Image Enhancement) cho toàn bộ bộ dữ liệu ExDark
(từng tập train / val / test) sử dụng mô hình IGMamba-EdgeLCA-LLIE (CIDNet).

Đặc điểm hỗ trợ riêng cho cấu trúc ExDark (YOLO format):
- Giữ nguyên cấu trúc thư mục images/{train,val,test}, giữ nguyên tên file & định dạng đuôi
  (.jpg, .JPG, .jpeg, .JPEG, .png) và kích thước gốc (W, H) để khớp 100% với labels & labels_raw.
- Tự động xử lý an toàn các ảnh không phải RGB trong ExDark (L - grayscale, RGBA, P - palette).
- Hỗ trợ chạy Tiled Inference (chia ô chồng lấn + trộn mượt feathering) và tự động bắt lỗi
  CUDA OutOfMemory để không bị crash trên các ảnh độ phân giải rất lớn (lên tới 4372x4000).
- Hỗ trợ Resume (--skip_existing mặc định bật) + ghi file nguyên tử (atomic save) để có thể dừng
  và chạy tiếp bất cứ lúc nào mà không tạo ảnh lỗi.
- Tùy chọn tự động sao chép labels/, labels_raw/, train.txt, val.txt, test.txt, imageclasslist.txt
  và tạo file exdark.yaml mới (bỏ qua file cache cũ *.cache.pt) để train/eval YOLO ngay lập tức.

Ví dụ chạy (nhớ kích hoạt môi trường có PyTorch, ví dụ: conda activate ai_gpu):
    # Test nhanh 3 ảnh mỗi tập để kiểm tra chất lượng & cấu trúc đầu ra
    python enhance_exdark.py --unpaired --limit 3

    # Tăng sáng toàn bộ 3 tập train, val, test bằng trọng số Unpaired (khuyên dùng cho ExDark)
    python enhance_exdark.py --unpaired

    # Dùng trọng số LOLv2-Real best_PSNR
    python enhance_exdark.py --lol_v2_real

    # Chỉ chạy tập val và test, dùng trọng số tự chọn
    python enhance_exdark.py --splits val test --weight pretrained_models/Unpaired/best_NIQE.pth
"""

import argparse
import importlib
import os
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# Đảm bảo console Windows hỗ trợ UTF-8
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Đảm bảo import được thư mục net/ từ gốc dự án
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

DEFAULT_EXDARK_DIR = r"E:\PythonFile\Project\Low-Light-Object-Detection\dataset\ExDark"
DEFAULT_OUTPUT_DIR = r"E:\PythonFile\Project\Low-Light-Object-Detection\dataset\ExDark_Enhanced"

EXDARK_CLASSES = [
    "Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
    "Chair", "Cup", "Dog", "Motorbike", "People", "Table",
]


def is_image_file(filename: str) -> bool:
    return filename.lower().endswith(IMG_EXTENSIONS)


def has_compiled_mamba_cuda() -> bool:
    """Kiểm tra xem mamba_ssm có kernel CUDA biên dịch thật hay đang fallback Pure-PyTorch."""
    try:
        from mamba_ssm.ops import selective_scan_interface
        return getattr(selective_scan_interface, "selective_scan_cuda", None) is not None
    except Exception:
        return False


def resolve_default_tile_size(device: torch.device, tile_size: Optional[int]) -> int:
    """
    Chọn tile_size hợp lý nếu người dùng không chỉ định:
    - Nếu không có kernel selective_scan_cuda (Windows Pure-PyTorch fallback) và VRAM <= 6GB:
      dùng tile_size=384 (~3.1 GB VRAM, tránh tràn sang RAM hệ thống gây chậm).
    - Nếu có kernel CUDA thật hoặc GPU VRAM lớn (> 6GB):
      dùng tile_size=1024 (chạy full-image cho ~85% ảnh ExDark, chỉ chia ô ảnh siêu lớn).
    """
    if tile_size is not None:
        return tile_size

    if device.type != "cuda":
        return 384

    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    fast_mamba = has_compiled_mamba_cuda()

    if not fast_mamba and vram_gb <= 6.0:
        return 384
    if vram_gb <= 6.0:
        return 640
    return 1024


def _import_model_class(module_candidates: List[str]):
    """Import lớp mô hình (CIDNet / IGELNet) từ danh sách tên module khả dụng."""
    last_err = None
    for mod_name in module_candidates:
        try:
            mod = importlib.import_module(mod_name)
            for cls_name in ("IGELNet", "CIDNet"):
                if hasattr(mod, cls_name):
                    return getattr(mod, cls_name), mod_name
        except ModuleNotFoundError as exc:
            last_err = exc
    raise ImportError(
        f"Không thể import mô hình từ các module {module_candidates}: {last_err}"
    )


def load_model(
    weight_path: str,
    device: torch.device,
    lol: bool = False,
    v2: bool = False,
    unpaired: bool = False,
    alpha: float = 1.0,
    alpha_s: float = 1.3,
    dark_focus: bool = True,
) -> torch.nn.Module:
    """Khởi tạo đúng kiến trúc mô hình (IGELNet / CIDNet) dựa theo checkpoint và nạp trọng số."""
    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"Không tìm thấy file trọng số: {weight_path}")

    print(f"[*] Đang tải weights từ: {weight_path}")
    state_dict = torch.load(weight_path, map_location="cpu")

    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    elif isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]

    # Loại bỏ prefix 'module.' nếu checkpoint được lưu từ DDP/DataParallel
    cleaned_state = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }

    keys = cleaned_state.keys()
    if any("edge_extractor" in k for k in keys):
        ModelCls, mod_name = _import_model_class([
            "net.igelnet",
            "net.CIDNet_Mamba_separable_learning_edge",
        ])
        print(f"[*] Kiến trúc phát hiện: IGMamba + EdgeLCA ({mod_name}.{ModelCls.__name__})")
        model = ModelCls(dark_focus=dark_focus)
    elif any("IG_Mamba" in k for k in keys):
        ModelCls, mod_name = _import_model_class([
            "net.igelnet_wo_edgelca",
            "net.CIDNet_Mamba_separable_learning",
        ])
        print(f"[*] Kiến trúc phát hiện: IGMamba không EdgeLCA ({mod_name}.{ModelCls.__name__})")
        model = ModelCls(dark_focus=dark_focus)
    else:
        ModelCls, mod_name = _import_model_class(["net.CIDNet_base", "net.CIDNet"])
        print(f"[*] Kiến trúc phát hiện: CIDNet tiêu chuẩn ({mod_name}.{ModelCls.__name__})")
        model = ModelCls()

    missing, unexpected = model.load_state_dict(cleaned_state, strict=False)
    if missing:
        print(f"[!] Các key dùng giá trị mặc định (missing={len(missing)}): {missing}")
    if unexpected:
        print(f"[!] Các key thừa trong checkpoint (unexpected={len(unexpected)}): {unexpected}")

    model = model.to(device).eval()

    # Thiết lập cờ gated / alpha cho biến đổi HVI giống eval.py và infer_single.py
    if hasattr(model, "trans"):
        if lol:
            model.trans.gated = True
            model.trans.alpha_s = alpha_s
            print(f"[*] Chế độ LOLv1: gated=True, alpha_s={alpha_s}")
        elif v2:
            model.trans.gated2 = True
            model.trans.alpha = alpha
            print(f"[*] Chế độ LOLv2: gated2=True, alpha={alpha}")
        elif unpaired:
            model.trans.gated2 = True
            model.trans.alpha = alpha
            print(f"[*] Chế độ Unpaired: gated2=True, alpha={alpha}")
        else:
            if alpha != 1.0:
                model.trans.gated2 = True
                model.trans.alpha = alpha
                print(f"[*] Tùy chỉnh: gated2=True, alpha={alpha}")
            if alpha_s != 1.3:
                model.trans.gated = True
                model.trans.alpha_s = alpha_s
                print(f"[*] Tùy chỉnh: gated=True, alpha_s={alpha_s}")

    return model


def _pad_to_factor(tensor: torch.Tensor, factor: int = 8) -> Tuple[torch.Tensor, int, int]:
    """Pad ảnh để chiều H, W chia hết cho factor (mặc định 8 do mạng downsample 3 lần)."""
    _, _, h, w = tensor.shape
    pad_h = (factor - h % factor) % factor
    pad_w = (factor - w % factor) % factor
    if pad_h > 0 or pad_w > 0:
        mode = "reflect" if (pad_h < h and pad_w < w) else "replicate"
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)
    return tensor, h, w


def _forward_single_tensor(
    model: torch.nn.Module,
    tensor_in: torch.Tensor,
    gamma: float = 1.0,
    pad_factor: int = 8,
) -> torch.Tensor:
    """Chạy forward trên một tensor [1, 3, H, W] có tự động pad và crop lại kích thước gốc."""
    padded, orig_h, orig_w = _pad_to_factor(tensor_in, pad_factor)
    model_in = padded if gamma == 1.0 else (padded.clamp(min=0.0) ** gamma)
    out = model(model_in)
    out = torch.clamp(out, 0.0, 1.0)
    return out[:, :, :orig_h, :orig_w]


def _make_blend_weight(h: int, w: int, overlap: int, device: torch.device) -> torch.Tensor:
    """Tạo mặt nạ trọng số chuyển mượt ở biên (feathering) để ghép các tile không lộ đường nối."""
    if overlap <= 0:
        return torch.ones((1, 1, h, w), device=device, dtype=torch.float32)

    wy = torch.ones(h, device=device, dtype=torch.float32)
    wx = torch.ones(w, device=device, dtype=torch.float32)

    ramp_y = min(overlap, h // 2)
    ramp_x = min(overlap, w // 2)

    if ramp_y > 0:
        ramp = torch.linspace(0.05, 1.0, steps=ramp_y, device=device)
        wy[:ramp_y] = ramp
        wy[-ramp_y:] = ramp.flip(0)
    if ramp_x > 0:
        ramp = torch.linspace(0.05, 1.0, steps=ramp_x, device=device)
        wx[:ramp_x] = ramp
        wx[-ramp_x:] = ramp.flip(0)

    return (wy[:, None] * wx[None, :]).unsqueeze(0).unsqueeze(0)


def _compute_tile_starts(length: int, tile_size: int, overlap: int) -> List[int]:
    """Tính danh sách tọa độ bắt đầu cho từng tile dọc theo 1 chiều."""
    if length <= tile_size:
        return [0]
    stride = max(1, tile_size - overlap)
    starts = list(range(0, length - tile_size, stride))
    starts.append(length - tile_size)
    return starts


def infer_tensor_tiled(
    model: torch.nn.Module,
    tensor_cpu: torch.Tensor,
    device: torch.device,
    tile_size: int,
    tile_overlap: int = 32,
    gamma: float = 1.0,
    pad_factor: int = 8,
) -> torch.Tensor:
    """
    Tăng sáng ảnh bằng phương pháp chia ô chồng lấn (overlap-tiling + blending).
    Giữ tensor tích lũy trên CPU để tiết kiệm tối đa VRAM cho các ảnh độ phân giải lớn.
    """
    _, _, H, W = tensor_cpu.shape
    eff_tile_h = min(tile_size, H)
    eff_tile_w = min(tile_size, W)

    ys = _compute_tile_starts(H, eff_tile_h, tile_overlap)
    xs = _compute_tile_starts(W, eff_tile_w, tile_overlap)

    output_acc = torch.zeros((1, 3, H, W), dtype=torch.float32)
    weight_acc = torch.zeros((1, 1, H, W), dtype=torch.float32)

    for y in ys:
        y2 = y + eff_tile_h
        for x in xs:
            x2 = x + eff_tile_w
            patch = tensor_cpu[:, :, y:y2, x:x2].to(device, non_blocking=True)
            out_patch = _forward_single_tensor(model, patch, gamma=gamma, pad_factor=pad_factor)
            out_patch_cpu = out_patch.float().cpu()

            w_mask = _make_blend_weight(eff_tile_h, eff_tile_w, tile_overlap, device=torch.device("cpu"))
            output_acc[:, :, y:y2, x:x2] += out_patch_cpu * w_mask
            weight_acc[:, :, y:y2, x:x2] += w_mask

            del patch, out_patch, out_patch_cpu

    return torch.clamp(output_acc / weight_acc.clamp(min=1e-6), 0.0, 1.0)


@torch.inference_mode()
def enhance_image(
    model: torch.nn.Module,
    input_path: str,
    device: torch.device,
    gamma: float = 1.0,
    pad_factor: int = 8,
    tile_size: int = 384,
    tile_overlap: int = 32,
) -> Image.Image:
    """
    Đọc 1 ảnh từ ExDark, chuẩn hóa sang RGB (không xoay EXIF để giữ nguyên hệ tọa độ nhãn),
    chạy mô hình (tự động chia tile nếu ảnh lớn hơn tile_size hoặc nếu gặp OOM) và trả về PIL Image.
    """
    with Image.open(input_path) as im:
        rgb_img = im.convert("RGB")
    tensor_cpu = transforms.ToTensor()(rgb_img).unsqueeze(0)  # [1, 3, H, W]
    _, _, H, W = tensor_cpu.shape

    use_tiling = tile_size > 0 and (H > tile_size or W > tile_size)

    if not use_tiling:
        try:
            tensor_dev = tensor_cpu.to(device, non_blocking=True)
            out = _forward_single_tensor(model, tensor_dev, gamma=gamma, pad_factor=pad_factor)
            out_cpu = out.squeeze(0).cpu()
            del tensor_dev, out
            return transforms.ToPILImage()(out_cpu)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            fallback_tile = min(tile_size if tile_size > 0 else 384, 384)
            print(f"\n[!] GPU OOM với ảnh {os.path.basename(input_path)} ({W}x{H}), tự động chuyển sang tiling={fallback_tile}...")
            out_tiled = infer_tensor_tiled(
                model, tensor_cpu, device,
                tile_size=fallback_tile,
                tile_overlap=min(tile_overlap, fallback_tile // 4),
                gamma=gamma,
                pad_factor=pad_factor,
            )
            return transforms.ToPILImage()(out_tiled.squeeze(0))

    # Chạy tiled inference và tự giảm tile nếu vẫn OOM
    cur_tile = tile_size
    while True:
        try:
            out_tiled = infer_tensor_tiled(
                model, tensor_cpu, device,
                tile_size=cur_tile,
                tile_overlap=min(tile_overlap, cur_tile // 4),
                gamma=gamma,
                pad_factor=pad_factor,
            )
            return transforms.ToPILImage()(out_tiled.squeeze(0))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_tile <= 128:
                raise
            cur_tile = max(128, (cur_tile // 2 // pad_factor) * pad_factor)
            print(f"\n[!] GPU OOM với tile lớn, tự động giảm tile_size xuống {cur_tile} cho {os.path.basename(input_path)}...")


def save_image_atomic(pil_img: Image.Image, dst_path: str, jpeg_quality: int = 95) -> None:
    """Lưu ảnh an toàn qua file tạm rồi đổi tên, giữ nguyên định dạng gốc (JPEG/PNG/...)."""
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    ext = os.path.splitext(dst_path)[1].lower()
    tmp_path = dst_path + ".tmp"

    save_kwargs = {}
    if ext in (".jpg", ".jpeg"):
        fmt = "JPEG"
        save_kwargs = {"quality": jpeg_quality, "subsampling": 0}
    elif ext == ".png":
        fmt = "PNG"
    elif ext == ".bmp":
        fmt = "BMP"
    elif ext == ".webp":
        fmt = "WEBP"
        save_kwargs = {"quality": jpeg_quality}
    elif ext in (".tif", ".tiff"):
        fmt = "TIFF"
    else:
        fmt = "PNG"

    pil_img.save(tmp_path, format=fmt, **save_kwargs)
    os.replace(tmp_path, dst_path)


def sync_exdark_metadata(src_root: str, dst_root: str, splits: List[str]) -> None:
    """
    Sao chép nhãn và metadata từ ExDark sang thư mục đích để dùng trực tiếp cho YOLO:
    - labels/{split}/*.txt
    - labels_raw/{split}/*.txt (bỏ qua file cache .gt_cache_exdark.json)
    - train.txt, val.txt, test.txt, imageclasslist.txt
    - Tạo mới exdark.yaml trỏ đúng về dst_root (không copy *.cache.pt cũ).
    """
    print("[*] Đang đồng bộ labels và metadata sang thư mục đích...")
    for split in splits:
        for label_folder in ("labels", "labels_raw"):
            src_lbl_dir = os.path.join(src_root, label_folder, split)
            dst_lbl_dir = os.path.join(dst_root, label_folder, split)
            if not os.path.isdir(src_lbl_dir):
                continue
            os.makedirs(dst_lbl_dir, exist_ok=True)
            for fname in os.listdir(src_lbl_dir):
                # Bỏ qua file cache để YOLO tự tạo cache mới sạch sẽ
                if fname.endswith(".json") or fname.endswith(".cache") or fname.endswith(".pt"):
                    continue
                src_f = os.path.join(src_lbl_dir, fname)
                dst_f = os.path.join(dst_lbl_dir, fname)
                if os.path.isfile(src_f) and not os.path.exists(dst_f):
                    shutil.copy2(src_f, dst_f)

    for meta_file in ("imageclasslist.txt", "train.txt", "val.txt", "test.txt"):
        src_m = os.path.join(src_root, meta_file)
        dst_m = os.path.join(dst_root, meta_file)
        if os.path.isfile(src_m) and not os.path.exists(dst_m):
            shutil.copy2(src_m, dst_m)

    # Tạo exdark.yaml tương thích YOLO / Ultralytics
    yaml_path = os.path.join(dst_root, "exdark.yaml")
    dst_root_posix = Path(os.path.abspath(dst_root)).as_posix()
    yaml_lines = [
        "# ExDark Enhanced Dataset Configuration for YOLO",
        f"path: {dst_root_posix}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "# Classes (12 categories)",
        "names:",
    ]
    for idx, cls_name in enumerate(EXDARK_CLASSES):
        yaml_lines.append(f"  {idx}: {cls_name}")

    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("\n".join(yaml_lines) + "\n")
    print(f"[✓] Đã đồng bộ nhãn và tạo cấu hình YOLO tại: {yaml_path}")


def resolve_weight_and_alpha(args: argparse.Namespace) -> Tuple[str, float]:
    """Xác định file trọng số mặc định và hệ số alpha theo preset."""
    weight_path = args.weight
    alpha = args.alpha

    if args.unpaired:
        if weight_path is None:
            weight_path = os.path.join(CURRENT_DIR, "pretrained_models", "Unpaired", "best_NIQE.pth")
        if alpha is None:
            alpha = 1.0
    elif args.lol_v2_real:
        if weight_path is None:
            weight_path = os.path.join(CURRENT_DIR, "pretrained_models", "LOLv2_Real", "best_PSNR.pth")
        if alpha is None:
            alpha = 0.8
    elif args.lol_v2_syn:
        if weight_path is None:
            weight_path = os.path.join(CURRENT_DIR, "pretrained_models", "LOLv2_Syn", "best_PSNR.pth")
        if alpha is None:
            alpha = 1.0
    elif args.lol:
        if weight_path is None:
            weight_path = os.path.join(CURRENT_DIR, "pretrained_models", "LOLv1", "best_PSNR.pth")
        if alpha is None:
            alpha = 1.0
    else:
        if weight_path is None:
            # Mặc định ưu tiên trọng số Unpaired vì ExDark là bộ dữ liệu ảnh chụp thực tế không có cặp
            candidates = [
                os.path.join(CURRENT_DIR, "pretrained_models", "Unpaired", "best_NIQE.pth"),
                os.path.join(CURRENT_DIR, "pretrained_models", "LOLv2_Real", "best_PSNR.pth"),
                os.path.join(CURRENT_DIR, "pretrained_models", "LOLv1", "best_PSNR.pth"),
            ]
            for c in candidates:
                if os.path.isfile(c):
                    weight_path = c
                    break
            if weight_path is None:
                raise ValueError("Không tìm thấy trọng số mặc định. Vui lòng truyền --weight <đường_dẫn>.")
        if alpha is None:
            alpha = 1.0

    return weight_path, alpha


def process_split(
    model: torch.nn.Module,
    src_root: str,
    dst_root: str,
    split: str,
    device: torch.device,
    args: argparse.Namespace,
    tile_size: int,
) -> Tuple[int, int, int]:
    """Chạy tăng sáng toàn bộ ảnh trong 1 tập (train / val / test)."""
    src_img_dir = os.path.join(src_root, "images", split)
    dst_img_dir = os.path.join(dst_root, "images", split)

    if not os.path.isdir(src_img_dir):
        print(f"[!] Bỏ qua tập '{split}': không tìm thấy thư mục {src_img_dir}")
        return 0, 0, 0

    os.makedirs(dst_img_dir, exist_ok=True)
    img_files = sorted(f for f in os.listdir(src_img_dir) if is_image_file(f))
    if args.limit is not None and args.limit > 0:
        img_files = img_files[: args.limit]

    processed = 0
    skipped = 0
    failed = 0
    failed_files: List[Tuple[str, str]] = []

    pbar = tqdm(img_files, desc=f"Enhancing [{split}]", unit="img")
    for fname in pbar:
        src_path = os.path.join(src_img_dir, fname)
        dst_path = os.path.join(dst_img_dir, fname)

        if args.skip_existing and os.path.isfile(dst_path) and os.path.getsize(dst_path) > 0:
            skipped += 1
            continue

        try:
            enhanced_pil = enhance_image(
                model=model,
                input_path=src_path,
                device=device,
                gamma=args.gamma,
                pad_factor=args.pad_factor,
                tile_size=tile_size,
                tile_overlap=args.tile_overlap,
            )
            save_image_atomic(enhanced_pil, dst_path, jpeg_quality=args.jpeg_quality)
            processed += 1
        except Exception as exc:
            failed += 1
            failed_files.append((fname, str(exc)))
            pbar.write(f"[ERROR] {split}/{fname}: {exc}")
        finally:
            if device.type == "cuda" and (processed % 10 == 0):
                torch.cuda.empty_cache()

    if failed_files:
        err_log = os.path.join(dst_root, f"failed_{split}.log")
        with open(err_log, "w", encoding="utf-8") as f:
            for fn, msg in failed_files:
                f.write(f"{fn}\t{msg}\n")
        print(f"[!] Danh sách ảnh lỗi tập '{split}' đã lưu tại: {err_log}")

    return processed, skipped, failed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tăng cường sáng cho toàn bộ bộ dữ liệu ExDark (train/val/test) bằng IGMamba-EdgeLCA-LLIE"
    )
    parser.add_argument("--input_dir", type=str, default=DEFAULT_EXDARK_DIR,
                        help="Đường dẫn thư mục gốc ExDark đầu vào")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR,
                        help="Đường dẫn thư mục ExDark đầu ra sau khi tăng sáng")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                        choices=["train", "val", "test"],
                        help="Các tập dữ liệu cần xử lý (mặc định: train val test)")

    # Trọng số & preset mô hình
    parser.add_argument("--weight", "-w", type=str, default=None,
                        help="Đường dẫn file checkpoint .pth")
    parser.add_argument("--unpaired", action="store_true",
                        help="Preset Unpaired (pretrained_models/Unpaired/best_NIQE.pth, gated2=True)")
    parser.add_argument("--lol_v2_real", action="store_true",
                        help="Preset LOLv2-Real (pretrained_models/LOLv2_Real/best_PSNR.pth, alpha=0.8)")
    parser.add_argument("--lol_v2_syn", action="store_true",
                        help="Preset LOLv2-Syn (pretrained_models/LOLv2_Syn/best_PSNR.pth)")
    parser.add_argument("--lol", action="store_true",
                        help="Preset LOLv1 (pretrained_models/LOLv1/best_PSNR.pth, gated=True)")

    # Tham số tăng sáng & kiến trúc
    parser.add_argument("--alpha", type=float, default=None,
                        help="Hệ số khuếch đại sáng alpha (dùng khi gated2=True)")
    parser.add_argument("--alpha_s", type=float, default=1.3,
                        help="Hệ số bão hòa màu alpha_s (dùng khi gated=True)")
    parser.add_argument("--gamma", type=float, default=1.0,
                        help="Hệ số gamma đầu vào (input ** gamma, mặc định: 1.0)")
    parser.add_argument("--no_dark_focus", action="store_true",
                        help="Tắt cờ dark_focus (chỉ dùng nếu trọng số được train với dark_focus=False)")

    # Tiling, bộ nhớ và thiết bị
    parser.add_argument("--tile_size", type=int, default=None,
                        help="Kích thước tile chia ô (0 = chạy toàn ảnh; mặc định tự chọn theo GPU/VRAM)")
    parser.add_argument("--tile_overlap", type=int, default=32,
                        help="Độ chồng lấn giữa các tile để ghép mượt (mặc định: 32)")
    parser.add_argument("--pad_factor", type=int, default=8,
                        help="Bội số padding cho mạng U-Net 3 tầng (mặc định: 8)")
    parser.add_argument("--jpeg_quality", type=int, default=95,
                        help="Chất lượng lưu ảnh JPEG (1-100, mặc định: 95)")
    parser.add_argument("--cpu", action="store_true",
                        help="Ép chạy trên CPU")

    # Tiện ích chạy hàng loạt
    parser.add_argument("--no_skip_existing", dest="skip_existing", action="store_false",
                        help="Ghi đè ảnh đã tồn tại thay vì bỏ qua để resume")
    parser.set_defaults(skip_existing=True)
    parser.add_argument("--no_copy_metadata", dest="copy_metadata", action="store_false",
                        help="Không sao chép labels/, labels_raw/, *.txt và exdark.yaml")
    parser.set_defaults(copy_metadata=True)
    parser.add_argument("--limit", type=int, default=None,
                        help="Giới hạn số ảnh mỗi tập (dùng để chạy thử nhanh)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    src_abs = os.path.abspath(args.input_dir)
    dst_abs = os.path.abspath(args.output_dir)
    if src_abs == dst_abs:
        raise ValueError(
            "Thư mục đầu ra (--output_dir) không được trùng với thư mục ExDark gốc (--input_dir) "
            "để tránh ghi đè dữ liệu gốc!"
        )

    # 1. Thiết bị
    if args.cpu or not torch.cuda.is_available():
        device = torch.device("cpu")
        print("[*] Thiết bị: CPU")
    else:
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        fast_mamba = has_compiled_mamba_cuda()
        print(f"[*] Thiết bị: GPU {gpu_name} ({vram_gb:.1f} GB VRAM) | mamba_ssm CUDA kernel: {fast_mamba}")
        if not fast_mamba:
            print("[!] Lưu ý: mamba_ssm đang chạy fallback Pure-PyTorch (chưa có kernel CUDA biên dịch). "
                  "Chế độ chia ô (tiling) sẽ giúp tránh tràn VRAM.")

    tile_size = resolve_default_tile_size(device, args.tile_size)
    print(f"[*] Cấu hình Tiling: tile_size={tile_size} (0=full image), tile_overlap={args.tile_overlap}")

    # 2. Nạp trọng số & mô hình
    weight_path, alpha = resolve_weight_and_alpha(args)
    use_unpaired = args.unpaired or (
        not args.lol and not args.lol_v2_real and not args.lol_v2_syn and args.weight is None
    )

    model = load_model(
        weight_path=weight_path,
        device=device,
        lol=args.lol,
        v2=(args.lol_v2_real or args.lol_v2_syn),
        unpaired=use_unpaired,
        alpha=alpha,
        alpha_s=args.alpha_s,
        dark_focus=(not args.no_dark_focus),
    )

    # 3. Đồng bộ nhãn & file cấu hình YOLO (nếu bật)
    os.makedirs(dst_abs, exist_ok=True)
    if args.copy_metadata:
        sync_exdark_metadata(src_abs, dst_abs, args.splits)

    # 4. Chạy tăng sáng qua từng tập train / val / test
    t_start = time.time()
    total_proc = total_skip = total_fail = 0

    for split in args.splits:
        print(f"\n================ TẬP: {split.upper()} ================")
        p, s, f = process_split(model, src_abs, dst_abs, split, device, args, tile_size)
        total_proc += p
        total_skip += s
        total_fail += f
        print(f"[✓] Xong tập '{split}': đã xử lý={p}, bỏ qua (đã có)={s}, lỗi={f}")

    elapsed = time.time() - t_start
    print("\n===================================================")
    print(f"[✓] HOÀN TẤT EXDARK ENHANCEMENT trong {elapsed:.1f}s")
    print(f"    - Đã xử lý mới : {total_proc} ảnh")
    print(f"    - Đã bỏ qua    : {total_skip} ảnh")
    print(f"    - Lỗi          : {total_fail} ảnh")
    print(f"    - Thư mục đích : {dst_abs}")
    print("===================================================")


if __name__ == "__main__":
    main()
