"""Train SRDF detectors; select checkpoints using development-set EER.

TCSE-AASIST: python -m src.train --config configs/tcse_aasist.json --dataset_root PATH
Class-balanced sampling, cross-entropy and the original step-decay schedule
are retained. Feature arguments support controlled AASIST input variants.
"""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

if __package__:
    from .dataset import StereoSpoofDataset
    from .metrics import compute_accuracy, compute_eer
    from .model import FEATURE_MODES, BaselineModel
else:
    from dataset import StereoSpoofDataset
    from metrics import compute_accuracy, compute_eer
    from model import FEATURE_MODES, BaselineModel


# train.tsv 和 metrics.tsv 表头
METRICS_TSV_HEADER = [
    "epoch", "train_loss", "train_acc",
    "dev_loss", "dev_acc", "dev_eer", "dev_threshold",
    "dev_eer_S0", "dev_eer_S1", "dev_eer_S2",
    "lr", "epoch_time_sec", "timestamp",
]

STEP_TSV_HEADER = ["epoch", "step", "global_step", "loss", "batch_acc", "lr"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs/tcse_aasist.json"),
                   help="JSON recipe; defaults to TCSE-AASIST; explicit arguments override it")
    p.add_argument(
        "--train_protocol",
        default="data/protocol_train.tsv.gz",
    )
    p.add_argument(
        "--dev_protocol",
        default="data/protocol_dev.tsv.gz",
    )
    p.add_argument(
        "--dataset_root",
        required=True,
    )
    p.add_argument("--output_dir", default="runs/tcse_aasist")
    p.add_argument("--target_seconds", type=float, default=4.0)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--prefetch_factor", type=int, default=4)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr_decay", type=float, default=0.5,
                   help="Step-decay multiplier; 1.0 disables decay")
    p.add_argument("--lr_decay_interval", type=int, default=10,
                   help="Learning-rate decay interval in epochs")
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--samples_per_epoch", type=int, default=None,
        help="Samples per epoch for balanced sampling; default: training-set size",
    )
    p.add_argument(
        "--log_step_interval", type=int, default=20,
        help="Log batch loss to steps.tsv every N steps",
    )
    p.add_argument(
        "--feature_mode",
        choices=list(FEATURE_MODES),
        default="spatial",
        help="Input representation: downmixed Mel, stereo Mel, or spatial cues",
    )
    # 模型超参 (与 spatial_branch 默认一致)
    p.add_argument("--n_fft", type=int, default=1024)
    p.add_argument("--hop_length", type=int, default=512)
    p.add_argument("--win_length", type=int, default=1024)
    p.add_argument("--n_mels", type=int, default=128)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.5)
    # spatial 子特征 leave-one-out 开关 (仅 feature_mode=spatial 时生效)
    p.add_argument("--no_mel", action="store_true", help="Exclude Mel features in spatial mode")
    p.add_argument("--no_ild", action="store_true", help="Exclude ILD in spatial mode")
    p.add_argument("--no_ipd", action="store_true", help="Exclude IPD in spatial mode")
    p.add_argument("--no_ipd_stats", action="store_true", help="Exclude wrapped-IPD statistics")
    p.add_argument("--enable_fbsa", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--ipd_cos_sin", action="store_true",
                   help="Use unit-circle IPD (cos, sin) instead of a wrapped scalar")
    p.add_argument("--classifier", choices=["aasist"], default="aasist",
                   help="Fixed AASIST classifier backend")
    p.add_argument("--loss", choices=["ce"], default="ce",
                   help="Two-class cross-entropy used in the paper")
    p.add_argument("--natural_sampling", action="store_true",
                   help="Use natural class proportions instead of balanced sampling")
    p.add_argument("--resume", default=None, help="Resume a training checkpoint")
    p.add_argument("--allow_pickle_checkpoint", action="store_true",
                   help="Allow legacy pickle objects in a trusted resume checkpoint")
    p.add_argument(
        "--max_train_items", type=int, default=None,
        help="Limit training items for debugging",
    )
    p.add_argument(
        "--max_dev_items", type=int, default=None,
        help="Limit development items for debugging",
    )
    preliminary, _ = p.parse_known_args(argv)
    if preliminary.config:
        with open(preliminary.config, encoding="utf-8-sig") as stream:
            defaults = json.load(stream)
        allowed = {action.dest for action in p._actions} - {"config", "help", "allow_pickle_checkpoint"}
        if not isinstance(defaults, dict) or set(defaults) - allowed:
            p.error("configuration must be a JSON object containing known training arguments")
        p.set_defaults(**defaults)
    args = p.parse_args(argv)
    if args.classifier != "aasist" or args.loss != "ce" or args.enable_fbsa:
        p.error("The paper release uses classifier=aasist, loss=ce and enable_fbsa=false")
    for name in ("batch_size", "epochs", "patience", "lr_decay_interval", "target_seconds", "log_step_interval"):
        if getattr(args, name) <= 0:
            p.error(f"--{name} must be positive")
    if args.num_workers < 0:
        p.error("--num_workers must be nonnegative")
    if args.resume and not Path(args.resume).is_file():
        p.error(f"resume checkpoint not found: {args.resume}")
    return args


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def adjust_lr(optimizer, base_lr: float, decay: float, interval: int, epoch: int) -> float:
    """ADD 风格 step decay: lr = base_lr * decay ** ((epoch-1) // interval).
    epoch 从 1 开始, 因此 epoch 1..interval 段 lr=base_lr, interval+1..2*interval 段 lr=base_lr*decay, 以此类推.
    """
    steps = max((epoch - 1) // interval, 0)
    new_lr = base_lr * (decay ** steps)
    for g in optimizer.param_groups:
        g["lr"] = new_lr
    return new_lr


def build_loaders(args):
    train_set = StereoSpoofDataset(
        protocol_path=args.train_protocol,
        dataset_root=args.dataset_root,
        target_seconds=args.target_seconds,
        sample_rate=16000,
        mode="train",
        return_meta=False,
        max_items=args.max_train_items,
    )
    dev_set = StereoSpoofDataset(
        protocol_path=args.dev_protocol,
        dataset_root=args.dataset_root,
        target_seconds=args.target_seconds,
        sample_rate=16000,
        mode="eval",
        return_meta=False,
        max_items=args.max_dev_items,
    )
    for name, dataset in (("train", train_set), ("dev", dev_set)):
        if set(dataset.labels) != {0, 1}:
            raise ValueError(f"{name} protocol must contain both bonafide and spoof samples")
    if len(train_set) < args.batch_size:
        raise ValueError("Training set is smaller than batch_size (drop_last=True). Reduce --batch_size.")

    common_loader_kwargs = dict(
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )
    if args.natural_sampling:
        # 自然采样: 用数据集原始类别比例 (protocol_train.tsv 真1:假3), 不做逆频率平衡.
        # shuffle=True 走原 DataLoader 的随机 shuffle, drop_last 保证固定 batch 大小.
        sampler = None
        shuffle = True
        num_samples = len(train_set)
    else:
        # 历史行为: WeightedRandomSampler 逆频率加权 → 1:1 类别平衡.
        sample_weights = train_set.compute_sample_weights()
        num_samples = args.samples_per_epoch or len(train_set)
        sampler = WeightedRandomSampler(
            weights=sample_weights, num_samples=num_samples, replacement=True
        )
        shuffle = False
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=shuffle,
        drop_last=True,
        **common_loader_kwargs,
    )
    if not len(train_loader):
        raise ValueError("No training batches; increase samples_per_epoch or reduce batch_size")
    dev_loader = DataLoader(
        dev_set,
        batch_size=args.batch_size,
        shuffle=False,
        **common_loader_kwargs,
    )
    return train_loader, dev_loader, train_set, dev_set


def build_model(args, device):
    model = BaselineModel(
        feature_mode=args.feature_mode,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        win_length=args.win_length,
        n_mels=args.n_mels,
        sample_rate=16000,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        enable_mel=not args.no_mel,
        enable_ild=not args.no_ild,
        enable_ipd=not args.no_ipd,
        enable_ipd_stats=not args.no_ipd_stats,
        classifier_type=args.classifier,
        enable_fbsa=args.enable_fbsa,
        enable_ipd_cos_sin=args.ipd_cos_sin,
    ).to(device)
    return model


@torch.no_grad()
def evaluate(model, loader, device, dev_set):
    """
    返回 dict 包含:
        overall: loss / accuracy / eer / threshold
        per_system: {system_id: eer}    (system_id 从 dev_set.items 取)
    """
    model.eval()
    all_scores, all_labels, all_losses = [], [], []
    criterion = nn.CrossEntropyLoss(reduction="sum")
    n = 0
    for wav, label in loader:
        wav = wav.to(device, non_blocking=True)
        label_t = label.to(device, non_blocking=True)
        logits = model(wav)
        loss = criterion(logits, label_t)
        all_losses.append(loss.item())
        score = (logits[:, 0] - logits[:, 1]).cpu().numpy()
        all_scores.append(score)
        all_labels.append(label.numpy())
        n += wav.size(0)
    scores = np.concatenate(all_scores)
    labels = np.concatenate(all_labels)
    bona = scores[labels == 0]
    spoof = scores[labels == 1]
    eer, thr = compute_eer(bona, spoof)
    acc = compute_accuracy(scores, labels, threshold=thr)
    avg_loss = sum(all_losses) / max(n, 1)

    # per-system EER (bona vs 单个 spoof system)
    per_system = {}
    sys_ids = [r["system_id"] for r in dev_set.items[: len(scores)]]
    by_system = defaultdict(list)
    for s, l, sid in zip(scores, labels, sys_ids):
        if l == 1:
            by_system[sid].append(float(s))
    for sid, sys_scores in by_system.items():
        sys_eer, _ = compute_eer(bona, np.array(sys_scores))
        per_system[sid] = sys_eer

    return {
        "eer": eer,
        "accuracy": acc,
        "loss": avg_loss,
        "threshold": thr,
        "per_system": per_system,
    }


def save_checkpoint(path, model, optimizer, epoch, dev_metrics, config):
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "dev_metrics": dev_metrics,
        "config": config,
    }
    torch.save(payload, path)


def update_pointer(src: Path, dst: Path):
    """把 dst 指向 src 的同名 ckpt (用拷贝, 避免读 ckpt 的代码不识别 symlink)."""
    import shutil
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    shutil.copy2(src, dst)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    if not args.resume and (output_dir / "config.json").exists():
        raise FileExistsError(f"Existing run: {output_dir}. Choose a new --output_dir or use --resume.")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 持久化 config
    config = vars(args).copy()
    config["sample_rate"] = 16000
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    # 三种 log 文件:
    #   train.log    - 人读, 每个事件一行带时间戳
    #   metrics.tsv  - 机读, 每 epoch 一行 (train + dev 指标 + per-system EER)
    #   steps.tsv    - 机读, 每 N 个 step 一行 batch loss/acc
    log_file = open(output_dir / "train.log", "a", encoding="utf-8")
    metrics_file = open(output_dir / "metrics.tsv", "a", encoding="utf-8")
    steps_file = open(output_dir / "steps.tsv", "a", encoding="utf-8")

    def log(msg: str):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    def write_metrics_header_if_empty():
        if metrics_file.tell() == 0:
            metrics_file.write("\t".join(METRICS_TSV_HEADER) + "\n")
            metrics_file.flush()

    def write_steps_header_if_empty():
        if steps_file.tell() == 0:
            steps_file.write("\t".join(STEP_TSV_HEADER) + "\n")
            steps_file.flush()

    write_metrics_header_if_empty()
    write_steps_header_if_empty()

    log("=" * 80)
    log(f"START TRAINING")
    log(f"output_dir = {output_dir}")
    log(f"device     = {device}")
    log(f"args       = {json.dumps(config, ensure_ascii=False)}")

    train_loader, dev_loader, train_set, dev_set = build_loaders(args)
    log(
        f"train: {len(train_set)} (bona={int((train_set.labels == 0).sum())}, "
        f"spoof={int((train_set.labels == 1).sum())})"
    )
    log(
        f"dev:   {len(dev_set)} (bona={int((dev_set.labels == 0).sum())}, "
        f"spoof={int((dev_set.labels == 1).sum())})"
    )

    model = build_model(args, device)
    n_params = sum(p.numel() for p in model.parameters())
    log(
        f"feature_mode = {args.feature_mode} | input_dim = {model.input_dim} | "
        f"total params = {n_params:,}"
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    if args.natural_sampling:
        log("sampling = natural class proportions")
    else:
        log("sampling = inverse-frequency WeightedRandomSampler (balanced in expectation)")

    start_epoch = 1
    best_eer = float("inf")
    best_epoch = -1
    patience_left = args.patience
    global_step = 0

    if args.resume and os.path.exists(args.resume):
        log(f"resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=not args.allow_pickle_checkpoint)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_eer = ckpt.get("dev_metrics", {}).get("eer", float("inf"))
        log(f"resumed at epoch {start_epoch}, best_eer = {best_eer * 100:.3f}%")

    for epoch in range(start_epoch, args.epochs + 1):
        log("-" * 80)
        lr_now = adjust_lr(
            optimizer, args.lr, args.lr_decay, args.lr_decay_interval, epoch
        )
        log(f"epoch {epoch}/{args.epochs} START  lr={lr_now:.6e}")
        epoch_start = time.time()
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for step, (wav, label) in enumerate(pbar, start=1):
            wav = wav.to(device, non_blocking=True)
            label_t = label.to(device, non_blocking=True)
            logits = model(wav)
            loss = criterion(logits, label_t)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            with torch.no_grad():
                pred = logits.argmax(dim=-1)
                batch_correct = (pred == label_t).sum().item()
                batch_acc = batch_correct / label_t.size(0)
                correct += batch_correct
                total += label_t.size(0)
            epoch_loss += loss.item() * wav.size(0)
            global_step += 1

            if global_step % args.log_step_interval == 0:
                lr_now = optimizer.param_groups[0]["lr"]
                steps_file.write(
                    f"{epoch}\t{step}\t{global_step}\t{loss.item():.6f}\t"
                    f"{batch_acc:.6f}\t{lr_now:.6e}\n"
                )
                steps_file.flush()
            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.3f}")

        train_loss = epoch_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        train_time = time.time() - epoch_start
        log(
            f"epoch {epoch} TRAIN: loss={train_loss:.4f} acc={train_acc:.4f} "
            f"steps={total} time={train_time:.1f}s"
        )

        # ---- dev evaluate ----
        dev_start = time.time()
        dev_metrics = evaluate(model, dev_loader, device, dev_set)
        dev_time = time.time() - dev_start
        per_sys = dev_metrics["per_system"]
        sys_str = " ".join(
            f"{sid}={per_sys[sid]*100:.2f}%" if sid in per_sys else f"{sid}=NA"
            for sid in ("S0", "S1", "S2", "S3", "S4", "S5", "S6")
            if sid in per_sys
        )
        log(
            f"epoch {epoch} DEV:   loss={dev_metrics['loss']:.4f} "
            f"acc={dev_metrics['accuracy']*100:.3f}% "
            f"EER={dev_metrics['eer']*100:.3f}% thr={dev_metrics['threshold']:.4f} "
            f"time={dev_time:.1f}s"
        )
        log(f"epoch {epoch} DEV per-system: {sys_str}")

        # ---- 写 metrics.tsv (一行) ----
        lr_now = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "train_loss": f"{train_loss:.6f}",
            "train_acc": f"{train_acc:.6f}",
            "dev_loss": f"{dev_metrics['loss']:.6f}",
            "dev_acc": f"{dev_metrics['accuracy']:.6f}",
            "dev_eer": f"{dev_metrics['eer']:.6f}",
            "dev_threshold": f"{dev_metrics['threshold']:.6f}",
            "dev_eer_S0": f"{per_sys.get('S0', float('nan')):.6f}",
            "dev_eer_S1": f"{per_sys.get('S1', float('nan')):.6f}",
            "dev_eer_S2": f"{per_sys.get('S2', float('nan')):.6f}",
            "lr": f"{lr_now:.6e}",
            "epoch_time_sec": f"{(train_time + dev_time):.1f}",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        metrics_file.write("\t".join(str(row[k]) for k in METRICS_TSV_HEADER) + "\n")
        metrics_file.flush()

        # ---- 保存 epoch ckpt + last + best ----
        ckpt_dir = output_dir / "ckpts"
        ckpt_dir.mkdir(exist_ok=True)
        epoch_ckpt = ckpt_dir / f"epoch_{epoch:03d}.pt"
        save_checkpoint(epoch_ckpt, model, optimizer, epoch, dev_metrics, config)
        update_pointer(epoch_ckpt, output_dir / "last.pt")
        if dev_metrics["eer"] < best_eer:
            best_eer = dev_metrics["eer"]
            best_epoch = epoch
            patience_left = args.patience
            update_pointer(epoch_ckpt, output_dir / "best.pt")
            log(f"epoch {epoch} ** NEW BEST ** dev EER = {best_eer*100:.3f}%")
        else:
            patience_left -= 1
            log(
                f"epoch {epoch} no improvement (best={best_eer*100:.3f}% @ ep{best_epoch}), "
                f"patience_left = {patience_left}"
            )
            if patience_left <= 0:
                log("early stopping triggered")
                break

    log("=" * 80)
    log(f"training finished. best dev EER = {best_eer*100:.3f}% @ epoch {best_epoch}")
    log_file.close()
    metrics_file.close()
    steps_file.close()


if __name__ == "__main__":
    main()
