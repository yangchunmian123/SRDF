"""
立体声鉴伪 protocol dataset.

协议文件为 11 列 TSV (支持 .tsv.gz):
    path  dataset  split  source_id  duration  sample_rate
    channels  label  system_id  system_name  method_subset
"""

import random
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

if __package__:
    from .protocols import read_protocol
else:
    from protocols import read_protocol


class StereoSpoofDataset(Dataset):
    """
    Args:
        protocol_path: protocol_{train,dev,eval}.tsv 绝对路径
        dataset_root:  数据集根目录, protocol 中 path 是相对该路径
        target_seconds: 训练/评测固定音频长度 (秒)
        sample_rate:    期望采样率 (16000), 与协议一致
        mode:           'train' / 'eval'
            train: 随机裁剪 + 随机起点
            eval:  中心裁剪
        return_meta:    是否返回 (utt_id, system_id), 评测时需要
    """

    def __init__(
        self,
        protocol_path: str,
        dataset_root: str,
        target_seconds: float = 4.0,
        sample_rate: int = 16000,
        mode: str = "train",
        return_meta: bool = False,
        max_items: Optional[int] = None,
    ):
        if mode not in {"train", "eval"}:
            raise ValueError("mode must be 'train' or 'eval'")
        if target_seconds <= 0 or sample_rate <= 0:
            raise ValueError("target_seconds and sample_rate must be positive")
        if max_items is not None and max_items <= 0:
            raise ValueError("max_items must be positive")
        self.dataset_root = Path(dataset_root)
        self.target_samples = int(target_seconds * sample_rate)
        self.sample_rate = sample_rate
        self.mode = mode
        self.return_meta = return_meta

        self.items = read_protocol(protocol_path)
        if max_items is not None:
            self.items = self.items[:max_items]

        self.labels = np.array(
            [1 if r["label"] == "spoof" else 0 for r in self.items],
            dtype=np.int64,
        )

    def __len__(self) -> int:
        return len(self.items)

    def _load_and_crop(self, abs_path: Path) -> np.ndarray:
        # 用 soundfile 读 wav, dtype=float32 直接归一化到 [-1, 1]
        audio, sr = sf.read(str(abs_path), dtype="float32", always_2d=True)
        # audio: [T, C]
        if sr != self.sample_rate:
            raise RuntimeError(
                f"sample_rate mismatch in {abs_path}: got {sr}, expected {self.sample_rate}"
            )
        if audio.shape[1] != 2:
            raise RuntimeError(f"expected stereo audio in {abs_path}, got {audio.shape[1]} channels")
        if audio.shape[0] == 0 or not np.isfinite(audio).all():
            raise RuntimeError(f"empty or non-finite audio in {abs_path}")

        T = audio.shape[0]
        tgt = self.target_samples
        if T < tgt:
            pad = tgt - T
            audio = np.pad(audio, ((0, pad), (0, 0)), mode="constant")
        elif T > tgt:
            if self.mode == "train":
                start = random.randint(0, T - tgt)
            else:
                start = (T - tgt) // 2
            audio = audio[start : start + tgt, :]

        return audio.T  # [2, target_samples]

    def __getitem__(self, idx: int):
        row = self.items[idx]
        abs_path = self.dataset_root / row["path"]
        wav = self._load_and_crop(abs_path)  # [2, T]
        wav_tensor = torch.from_numpy(wav)
        label = int(self.labels[idx])
        if self.return_meta:
            utt_id = Path(row["path"]).stem
            return wav_tensor, label, utt_id, row["system_id"], row["system_name"]
        return wav_tensor, label

    def compute_sample_weights(self) -> torch.Tensor:
        """逆频率权重, 用于 WeightedRandomSampler 平衡 bonafide / spoof."""
        counts = np.bincount(self.labels, minlength=2).astype(np.float64)
        # 防止除零
        counts = np.maximum(counts, 1.0)
        class_weights = 1.0 / counts
        sample_weights = class_weights[self.labels]
        return torch.from_numpy(sample_weights).double()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument(
        "--dataset_root",
        required=True,
    )
    parser.add_argument("--n", type=int, default=4)
    args = parser.parse_args()

    ds = StereoSpoofDataset(
        protocol_path=args.protocol,
        dataset_root=args.dataset_root,
        mode="eval",
        return_meta=True,
    )
    print(f"total items: {len(ds)}")
    print(f"label distribution: {np.bincount(ds.labels)}")
    for i in range(min(args.n, len(ds))):
        wav, label, utt, sys_id, sys_name = ds[i]
        print(
            f"[{i}] shape={tuple(wav.shape)} label={label} "
            f"system={sys_id}/{sys_name} utt={utt}"
        )
