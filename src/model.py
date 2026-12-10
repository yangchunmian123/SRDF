"""SRDF feature extractors and detector backends.

TCSE-AASIST uses spatial features (ILD, cos IPD, sin IPD), without Mel or
wrapped-IPD statistics. Mono-Mel, stereo-Mel and optional spatial features
remain available for controlled baselines. Model operations and state_dict
keys for the retained AASIST models preserve the supplied implementation.

AASIST-derived layers: Copyright (c) 2021-present NAVER Corp., MIT License.
See THIRD_PARTY_NOTICES.md for the upstream source and full license notice.
"""

from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T


# ---------------------------------------------------------------------------
# Downmixed log-Mel features
# ---------------------------------------------------------------------------
class MonoMelExtractor(nn.Module):
    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 512,
        win_length: int = 1024,
        n_mels: int = 128,
        sample_rate: int = 16000,
    ):
        super().__init__()
        self.n_mels = n_mels
        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
            power=2.0,
        )

    @property
    def feature_dim(self) -> int:
        return self.n_mels

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform: [B, 2, T]  -> mean(L, R) -> [B, T]
        mono = waveform.mean(dim=1)
        mel = self.mel_transform(mono)            # [B, n_mels, T_mel]
        mel = 10 * torch.log10(mel + 1e-9)
        return mel.transpose(1, 2)                # [B, T_mel, n_mels]


# ---------------------------------------------------------------------------
# Concatenated left/right log-Mel features
# ---------------------------------------------------------------------------
class StereoMelExtractor(nn.Module):
    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 512,
        win_length: int = 1024,
        n_mels: int = 128,
        sample_rate: int = 16000,
    ):
        super().__init__()
        self.n_mels = n_mels
        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
            power=2.0,
        )

    @property
    def feature_dim(self) -> int:
        return 2 * self.n_mels

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform: [B, 2, T]
        B, C, _ = waveform.shape
        assert C == 2, f"stereo mode expects 2 channels, got {C}"
        mels = []
        for c in range(C):
            mel_c = self.mel_transform(waveform[:, c, :])     # [B, n_mels, T_mel]
            mel_c = 10 * torch.log10(mel_c + 1e-9)
            mels.append(mel_c)
        mel = torch.cat(mels, dim=1)                          # [B, 2*n_mels, T_mel]
        return mel.transpose(1, 2)                            # [B, T_mel, 2*n_mels]


# ---------------------------------------------------------------------------
# Spatial features: Mel, ILD, IPD, and wrapped-IPD statistics
# ---------------------------------------------------------------------------
class SpatialExtractor(nn.Module):
    """
    Independently selectable Mel, ILD, IPD and wrapped-IPD statistics.

    The extractor defaults to all features (2308 dimensions with wrapped IPD).
    TCSEModel and the paper recipe select ILD + unit-circle IPD (1539).
    """

    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 512,
        win_length: int = 1024,
        n_mels: int = 128,
        sample_rate: int = 16000,
        enable_mel: bool = True,
        enable_ild: bool = True,
        enable_ipd: bool = True,
        enable_ipd_stats: bool = True,
        enable_ipd_cos_sin: bool = False,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.enable_mel = enable_mel
        self.enable_ild = enable_ild
        self.enable_ipd = enable_ipd
        self.enable_ipd_stats = enable_ipd_stats
        # IPD 连续表征: 用 (cos, sin) 双通道替代 atan2 单通道 (±π 不连续),
        # 默认 False 保持与历史实验逐字节一致. 无可学习参数, 不影响 strict load.
        self.enable_ipd_cos_sin = enable_ipd_cos_sin
        if not (enable_mel or enable_ild or enable_ipd or enable_ipd_stats):
            raise ValueError("at least one of mel/ild/ipd/ipd_stats must be enabled")

        # MelSpectrogram 是 nn.Module, 不需要时不初始化以省显存
        if enable_mel:
            self.mel_transform = T.MelSpectrogram(
                sample_rate=sample_rate,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                n_mels=n_mels,
                power=2.0,
            )
        else:
            self.mel_transform = None
        self.register_buffer("window", torch.hann_window(win_length))

    @property
    def freq_bins(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def feature_dim(self) -> int:
        d = 0
        if self.enable_mel:       d += 2 * self.n_mels
        if self.enable_ild:       d += self.freq_bins
        if self.enable_ipd:
            # cos/sin 双通道占 2*F; 默认 atan2 单通道占 F (与历史实验一致)
            d += 2 * self.freq_bins if self.enable_ipd_cos_sin else self.freq_bins
        if self.enable_ipd_stats: d += 2 * self.freq_bins
        return d

    def _compute_stft(self, waveform: torch.Tensor) -> torch.Tensor:
        B, C, _ = waveform.shape
        stft_list = []
        for c in range(C):
            stft_c = torch.stft(
                waveform[:, c, :],
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                return_complex=True,
                center=True,
                normalized=False,
            )
            stft_list.append(stft_c)
        return torch.stack(stft_list, dim=1)                  # [B, C, F, T_stft]

    def _compute_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        B, C, _ = waveform.shape
        mels = []
        for c in range(C):
            mel_c = self.mel_transform(waveform[:, c, :])
            mel_c = 10 * torch.log10(mel_c + 1e-9)
            mels.append(mel_c)
        mel = torch.cat(mels, dim=1)                          # [B, 2*n_mels, T_mel]
        return mel.transpose(1, 2)                            # [B, T_mel, 2*n_mels]

    def _compute_ild(self, stft: torch.Tensor) -> torch.Tensor:
        mag = torch.abs(stft)
        ild = 10 * torch.log10(
            (mag[:, 0, :, :] + 1e-9) / (mag[:, 1, :, :] + 1e-9)
        )
        return ild.transpose(1, 2)                            # [B, T_stft, F]

    def _compute_ipd(self, stft: torch.Tensor) -> torch.Tensor:
        lp = torch.angle(stft[:, 0, :, :])
        rp = torch.angle(stft[:, 1, :, :])
        ipd = torch.atan2(torch.sin(lp - rp), torch.cos(lp - rp))
        return ipd.transpose(1, 2)                            # [B, T_stft, F]

    def _compute_ipd_cos_sin(self, stft: torch.Tensor) -> torch.Tensor:
        """IPD 连续表征: cat([cos(delta), sin(delta)]), delta = ∠L - ∠R.

        atan2 会在 ±π 处不连续 (179° 与 -179° 数值相距最远), 对线性投影不友好;
        (cos, sin) 是单位圆上的连续坐标, 跨边界无跳变. 无可学习参数. [B, T, 2F]
        """
        lp = torch.angle(stft[:, 0, :, :])
        rp = torch.angle(stft[:, 1, :, :])
        delta = lp - rp
        cos_ipd = torch.cos(delta).transpose(1, 2)            # [B, T, F]
        sin_ipd = torch.sin(delta).transpose(1, 2)            # [B, T, F]
        return torch.cat([cos_ipd, sin_ipd], dim=2)           # [B, T, 2F]

    def _compute_ipd_stats(self, ipd: torch.Tensor) -> torch.Tensor:
        mean = torch.mean(ipd, dim=1, keepdim=True).expand_as(ipd)
        var = torch.var(ipd, dim=1, keepdim=True).expand_as(ipd)
        return torch.cat([mean, var], dim=2)                  # [B, T_stft, 2*F]

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        B, C, _ = waveform.shape
        assert C == 2, f"spatial mode expects 2 channels, got {C}"
        feats = []
        # 仅在需要时算 STFT (mel 单独算, 不依赖 stft)
        need_stft = self.enable_ild or self.enable_ipd or self.enable_ipd_stats
        stft = self._compute_stft(waveform) if need_stft else None
        if self.enable_mel:
            feats.append(self._compute_mel(waveform))
        if self.enable_ild:
            feats.append(self._compute_ild(stft))
        if self.enable_ipd or self.enable_ipd_stats:
            # IPD-stats 始终基于 atan2 相位统计 (物理含义不变);
            # 原始 IPD 通道按开关选 atan2(默认, 与历史一致) 或 cos/sin(连续表征).
            need_atan2_ipd = self.enable_ipd_stats or (
                self.enable_ipd and not self.enable_ipd_cos_sin
            )
            ipd = self._compute_ipd(stft) if need_atan2_ipd else None
            if self.enable_ipd:
                if self.enable_ipd_cos_sin:
                    feats.append(self._compute_ipd_cos_sin(stft))
                else:
                    feats.append(ipd)
            if self.enable_ipd_stats:
                feats.append(self._compute_ipd_stats(ipd))
        # STFT 与 Mel 在 hop=win_length//2 时帧数一致
        return torch.cat(feats, dim=2)   # [B, T, feature_dim]



# ---------------------------------------------------------------------------
# AASIST graph-attention backend; see THIRD_PARTY_NOTICES.md
# ---------------------------------------------------------------------------


class _GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, **kwargs):
        super().__init__()
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_weight = self._init_new_params(out_dim, 1)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = kwargs.get("temperature", 1.0)

    def forward(self, x):
        x = self.input_drop(x)
        att_map = self._derive_att_map(x)
        x = self._project(x, att_map)
        x = self._apply_BN(x)
        x = self.act(x)
        return x

    def _pairwise_mul_nodes(self, x):
        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        x_mirror = x.transpose(1, 2)
        return x * x_mirror

    def _derive_att_map(self, x):
        att_map = self._pairwise_mul_nodes(x)
        att_map = torch.tanh(self.att_proj(att_map))
        att_map = torch.matmul(att_map, self.att_weight)
        att_map = att_map / self.temp
        att_map = F.softmax(att_map, dim=-2)
        return att_map

    def _project(self, x, att_map):
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)
        return x1 + x2

    def _apply_BN(self, x):
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        x = x.view(org_size)
        return x

    def _init_new_params(self, *size):
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        return out


class _HtrgGraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, **kwargs):
        super().__init__()
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)
        self.att_weight11 = self._init_new_params(out_dim, 1)
        self.att_weight22 = self._init_new_params(out_dim, 1)
        self.att_weight12 = self._init_new_params(out_dim, 1)
        self.att_weightM = self._init_new_params(out_dim, 1)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = kwargs.get("temperature", 1.0)

    def forward(self, x1, x2, master=None):
        num_type1 = x1.size(1)
        num_type2 = x2.size(1)
        x1 = self.proj_type1(x1)
        x2 = self.proj_type2(x2)
        x = torch.cat([x1, x2], dim=1)
        if master is None:
            master = torch.mean(x, dim=1, keepdim=True)
        x = self.input_drop(x)
        att_map = self._derive_att_map(x, num_type1, num_type2)
        master = self._update_master(x, master)
        x = self._project(x, att_map)
        x = self._apply_BN(x)
        x = self.act(x)
        x1 = x.narrow(1, 0, num_type1)
        x2 = x.narrow(1, num_type1, num_type2)
        return x1, x2, master

    def _update_master(self, x, master):
        att_map = self._derive_att_map_master(x, master)
        master = self._project_master(x, master, att_map)
        return master

    def _pairwise_mul_nodes(self, x):
        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        x_mirror = x.transpose(1, 2)
        return x * x_mirror

    def _derive_att_map_master(self, x, master):
        att_map = x * master
        att_map = torch.tanh(self.att_projM(att_map))
        att_map = torch.matmul(att_map, self.att_weightM)
        att_map = att_map / self.temp
        att_map = F.softmax(att_map, dim=-2)
        return att_map

    def _derive_att_map(self, x, num_type1, num_type2):
        att_map = self._pairwise_mul_nodes(x)
        att_map = torch.tanh(self.att_proj(att_map))
        att_board = torch.zeros_like(att_map[:, :, :, 0]).unsqueeze(-1)
        att_board[:, :num_type1, :num_type1, :] = torch.matmul(
            att_map[:, :num_type1, :num_type1, :], self.att_weight11)
        att_board[:, num_type1:, num_type1:, :] = torch.matmul(
            att_map[:, num_type1:, num_type1:, :], self.att_weight22)
        att_board[:, :num_type1, num_type1:, :] = torch.matmul(
            att_map[:, :num_type1, num_type1:, :], self.att_weight12)
        att_board[:, num_type1:, :num_type1, :] = torch.matmul(
            att_map[:, num_type1:, :num_type1, :], self.att_weight12)
        att_map = att_board / self.temp
        att_map = F.softmax(att_map, dim=-2)
        return att_map

    def _project(self, x, att_map):
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)
        return x1 + x2

    def _project_master(self, x, master, att_map):
        x1 = self.proj_with_attM(torch.matmul(
            att_map.squeeze(-1).unsqueeze(1), x))
        x2 = self.proj_without_attM(master)
        return x1 + x2

    def _apply_BN(self, x):
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        x = x.view(org_size)
        return x

    def _init_new_params(self, *size):
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        return out


class _GraphPool(nn.Module):
    def __init__(self, k: float, in_dim: int, p: Union[float, int]):
        super().__init__()
        self.k = k
        self.sigmoid = nn.Sigmoid()
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p=p) if p > 0 else nn.Identity()

    def forward(self, h):
        Z = self.drop(h)
        weights = self.proj(Z)
        scores = self.sigmoid(weights)
        return self._top_k_graph(scores, h, self.k)

    def _top_k_graph(self, scores, h, k):
        _, n_nodes, n_feat = h.size()
        n_nodes = max(int(n_nodes * k), 1)
        _, idx = torch.topk(scores, n_nodes, dim=1)
        idx = idx.expand(-1, -1, n_feat)
        h = h * scores
        h = torch.gather(h, 1, idx)
        return h


class _Residual_block(nn.Module):
    def __init__(self, nb_filts, first=False):
        super().__init__()
        self.first = first
        if not self.first:
            self.bn1 = nn.BatchNorm2d(num_features=nb_filts[0])
        self.conv1 = nn.Conv2d(in_channels=nb_filts[0], out_channels=nb_filts[1],
                               kernel_size=(2, 3), padding=(1, 1), stride=1)
        self.selu = nn.SELU(inplace=True)
        self.bn2 = nn.BatchNorm2d(num_features=nb_filts[1])
        self.conv2 = nn.Conv2d(in_channels=nb_filts[1], out_channels=nb_filts[1],
                               kernel_size=(2, 3), padding=(0, 1), stride=1)
        if nb_filts[0] != nb_filts[1]:
            self.downsample = True
            self.conv_downsample = nn.Conv2d(in_channels=nb_filts[0], out_channels=nb_filts[1],
                                             padding=(0, 1), kernel_size=(1, 3), stride=1)
        else:
            self.downsample = False

    def forward(self, x):
        identity = x
        if not self.first:
            out = self.bn1(x)
            out = self.selu(out)
        else:
            out = x
        out = self.conv1(x)
        out = self.bn2(out)
        out = self.selu(out)
        out = self.conv2(out)
        if self.downsample:
            identity = self.conv_downsample(identity)
        out += identity
        return out


class AASISTBackend(nn.Module):
    """AASIST backend: [batch, frames, input_dim] -> [batch, 2] logits."""

    def __init__(self, input_dim: int):
        super().__init__()
        filts = [128, [1, 32], [32, 32], [32, 64], [64, 64]]
        gat_dims = [64, 32]
        pool_ratios = [0.5, 0.5, 0.5, 0.5]
        temperatures = [2.0, 2.0, 100.0, 100.0]

        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.first_bn1 = nn.BatchNorm2d(num_features=64)
        self.drop = nn.Dropout(0.5, inplace=True)
        self.drop_way = nn.Dropout(0.2, inplace=True)
        self.selu = nn.SELU(inplace=True)

        self.encoder = nn.Sequential(
            nn.Sequential(_Residual_block(nb_filts=filts[1], first=True)),
            nn.Sequential(_Residual_block(nb_filts=filts[2])),
            nn.Sequential(_Residual_block(nb_filts=filts[3])),
            nn.Sequential(_Residual_block(nb_filts=filts[4])),
            nn.Sequential(_Residual_block(nb_filts=filts[4])),
            nn.Sequential(_Residual_block(nb_filts=filts[4])),
        )
        self.LL = nn.Linear(input_dim, 128)

        self.attention = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(1, 1)),
            nn.SELU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 64, kernel_size=(1, 1)),
        )

        self.pos_S = nn.Parameter(torch.randn(1, 42, filts[-1][-1]))
        self.master1 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.master2 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))

        self.GAT_layer_S = _GraphAttentionLayer(filts[-1][-1], gat_dims[0], temperature=temperatures[0])
        self.GAT_layer_T = _GraphAttentionLayer(filts[-1][-1], gat_dims[0], temperature=temperatures[1])

        self.HtrgGAT_layer_ST11 = _HtrgGraphAttentionLayer(gat_dims[0], gat_dims[1], temperature=temperatures[2])
        self.HtrgGAT_layer_ST12 = _HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temperature=temperatures[2])
        self.HtrgGAT_layer_ST21 = _HtrgGraphAttentionLayer(gat_dims[0], gat_dims[1], temperature=temperatures[2])
        self.HtrgGAT_layer_ST22 = _HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temperature=temperatures[2])

        self.pool_S = _GraphPool(pool_ratios[0], gat_dims[0], 0.3)
        self.pool_T = _GraphPool(pool_ratios[1], gat_dims[0], 0.3)
        self.pool_hS1 = _GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT1 = _GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hS2 = _GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT2 = _GraphPool(pool_ratios[2], gat_dims[1], 0.3)

        self.out_layer = nn.Linear(5 * gat_dims[1], 2)

    def forward(self, x):
        # x: [B, T, input_dim]
        x = self.LL(x)                   # [B, T, 128]
        x = x.transpose(1, 2)            # [B, 128, T]
        x = x.unsqueeze(dim=1)           # [B, 1, 128, T]
        x = F.max_pool2d(x, (3, 3))      # [B, 1, 42, T']
        x = self.first_bn(x)
        x = self.selu(x)

        x = self.encoder(x)              # [B, 64, H, T'']
        x = self.first_bn1(x)
        x = self.selu(x)

        w = self.attention(x)

        # Spectral path
        w1 = F.softmax(w, dim=-1)
        m = torch.sum(x * w1, dim=-1)
        e_S = m.transpose(1, 2) + self.pos_S

        gat_S = self.GAT_layer_S(e_S)
        out_S = self.pool_S(gat_S)

        # Temporal path
        w2 = F.softmax(w, dim=-2)
        m1 = torch.sum(x * w2, dim=-2)
        e_T = m1.transpose(1, 2)

        gat_T = self.GAT_layer_T(e_T)
        out_T = self.pool_T(gat_T)

        # Heterogeneous GAT
        out_T1, out_S1, master1 = self.HtrgGAT_layer_ST11(out_T, out_S, master=self.master1)
        out_S1 = self.pool_hS1(out_S1)
        out_T1 = self.pool_hT1(out_T1)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST12(out_T1, out_S1, master=master1)
        out_T1 = out_T1 + out_T_aug
        out_S1 = out_S1 + out_S_aug
        master1 = master1 + master_aug

        out_T2, out_S2, master2 = self.HtrgGAT_layer_ST21(out_T, out_S, master=self.master2)
        out_S2 = self.pool_hS2(out_S2)
        out_T2 = self.pool_hT2(out_T2)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST22(out_T2, out_S2, master=master2)
        out_T2 = out_T2 + out_T_aug
        out_S2 = out_S2 + out_S_aug
        master2 = master2 + master_aug

        out_T1 = self.drop_way(out_T1)
        out_T2 = self.drop_way(out_T2)
        out_S1 = self.drop_way(out_S1)
        out_S2 = self.drop_way(out_S2)
        master1 = self.drop_way(master1)
        master2 = self.drop_way(master2)

        out_T = torch.max(out_T1, out_T2)
        out_S = torch.max(out_S1, out_S2)
        master = torch.max(master1, master2)

        T_max, _ = torch.max(torch.abs(out_T), dim=1)
        T_avg = torch.mean(out_T, dim=1)
        S_max, _ = torch.max(torch.abs(out_S), dim=1)
        S_avg = torch.mean(out_S, dim=1)

        last_hidden = torch.cat([T_max, T_avg, S_max, S_avg, master.squeeze(1)], dim=1)
        last_hidden = self.drop(last_hidden)
        return self.out_layer(last_hidden)  # [B, 2]

    def forward_with_rep(self, x):
        """与 forward 相同, 但额外返回 last_hidden (160d) 用于 pair loss."""
        x = self.LL(x)
        x = x.transpose(1, 2)
        x = x.unsqueeze(dim=1)
        x = F.max_pool2d(x, (3, 3))
        x = self.first_bn(x)
        x = self.selu(x)

        x = self.encoder(x)
        x = self.first_bn1(x)
        x = self.selu(x)

        w = self.attention(x)

        w1 = F.softmax(w, dim=-1)
        m = torch.sum(x * w1, dim=-1)
        e_S = m.transpose(1, 2) + self.pos_S

        gat_S = self.GAT_layer_S(e_S)
        out_S = self.pool_S(gat_S)

        w2 = F.softmax(w, dim=-2)
        m1 = torch.sum(x * w2, dim=-2)
        e_T = m1.transpose(1, 2)

        gat_T = self.GAT_layer_T(e_T)
        out_T = self.pool_T(gat_T)

        out_T1, out_S1, master1 = self.HtrgGAT_layer_ST11(out_T, out_S, master=self.master1)
        out_S1 = self.pool_hS1(out_S1)
        out_T1 = self.pool_hT1(out_T1)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST12(out_T1, out_S1, master=master1)
        out_T1 = out_T1 + out_T_aug
        out_S1 = out_S1 + out_S_aug
        master1 = master1 + master_aug

        out_T2, out_S2, master2 = self.HtrgGAT_layer_ST21(out_T, out_S, master=self.master2)
        out_S2 = self.pool_hS2(out_S2)
        out_T2 = self.pool_hT2(out_T2)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST22(out_T2, out_S2, master=master2)
        out_T2 = out_T2 + out_T_aug
        out_S2 = out_S2 + out_S_aug
        master2 = master2 + master_aug

        out_T1 = self.drop_way(out_T1)
        out_T2 = self.drop_way(out_T2)
        out_S1 = self.drop_way(out_S1)
        out_S2 = self.drop_way(out_S2)
        master1 = self.drop_way(master1)
        master2 = self.drop_way(master2)

        out_T = torch.max(out_T1, out_T2)
        out_S = torch.max(out_S1, out_S2)
        master = torch.max(master1, master2)

        T_max, _ = torch.max(torch.abs(out_T), dim=1)
        T_avg = torch.mean(out_T, dim=1)
        S_max, _ = torch.max(torch.abs(out_S), dim=1)
        S_avg = torch.mean(out_S, dim=1)

        last_hidden = torch.cat([T_max, T_avg, S_max, S_avg, master.squeeze(1)], dim=1)
        last_hidden = self.drop(last_hidden)
        logits = self.out_layer(last_hidden)
        return logits, last_hidden

    def forward_with_rep_and_content(self, x):
        """
        与 forward_with_rep 相同, 但额外返回 content_feat = self.LL(x)  (GAT 前, [B, T, 128]).
        用于一致性正则 (consistency regularization): 在 GAT 前的内容/时频层做同源 bona-spoof 一致,
        避开在 readout 后的 last_hidden (160d, 含空间判别) 上做一致性会与 CE 矛盾的问题.

        注意: 此方法为新增, forward_with_rep 保持原样不动 (Star/SCL 仍用它),
        旧 ckpt 复现/评测逐字节不受影响.
        """
        content_feat = self.LL(x)              # [B, T, 128]  ← GAT 前内容层, 一致性目标
        x = content_feat
        x = x.transpose(1, 2)
        x = x.unsqueeze(dim=1)
        x = F.max_pool2d(x, (3, 3))
        x = self.first_bn(x)
        x = self.selu(x)

        x = self.encoder(x)
        x = self.first_bn1(x)
        x = self.selu(x)

        w = self.attention(x)

        w1 = F.softmax(w, dim=-1)
        m = torch.sum(x * w1, dim=-1)
        e_S = m.transpose(1, 2) + self.pos_S

        gat_S = self.GAT_layer_S(e_S)
        out_S = self.pool_S(gat_S)

        w2 = F.softmax(w, dim=-2)
        m1 = torch.sum(x * w2, dim=-2)
        e_T = m1.transpose(1, 2)

        gat_T = self.GAT_layer_T(e_T)
        out_T = self.pool_T(gat_T)

        out_T1, out_S1, master1 = self.HtrgGAT_layer_ST11(out_T, out_S, master=self.master1)
        out_S1 = self.pool_hS1(out_S1)
        out_T1 = self.pool_hT1(out_T1)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST12(out_T1, out_S1, master=master1)
        out_T1 = out_T1 + out_T_aug
        out_S1 = out_S1 + out_S_aug
        master1 = master1 + master_aug

        out_T2, out_S2, master2 = self.HtrgGAT_layer_ST21(out_T, out_S, master=self.master2)
        out_S2 = self.pool_hS2(out_S2)
        out_T2 = self.pool_hT2(out_T2)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST22(out_T2, out_S2, master=master2)
        out_T2 = out_T2 + out_T_aug
        out_S2 = out_S2 + out_S_aug
        master2 = master2 + master_aug

        out_T1 = self.drop_way(out_T1)
        out_T2 = self.drop_way(out_T2)
        out_S1 = self.drop_way(out_S1)
        out_S2 = self.drop_way(out_S2)
        master1 = self.drop_way(master1)
        master2 = self.drop_way(master2)

        out_T = torch.max(out_T1, out_T2)
        out_S = torch.max(out_S1, out_S2)
        master = torch.max(master1, master2)

        T_max, _ = torch.max(torch.abs(out_T), dim=1)
        T_avg = torch.mean(out_T, dim=1)
        S_max, _ = torch.max(torch.abs(out_S), dim=1)
        S_avg = torch.mean(out_S, dim=1)

        last_hidden = torch.cat([T_max, T_avg, S_max, S_avg, master.squeeze(1)], dim=1)
        last_hidden = self.drop(last_hidden)
        logits = self.out_layer(last_hidden)
        return logits, last_hidden, content_feat


# ---------------------------------------------------------------------------
# Dispatcher: feature_mode -> extractor
# ---------------------------------------------------------------------------
FEATURE_MODES = ("mono", "stereo", "spatial")


def build_feature_extractor(
    feature_mode: str,
    n_fft: int = 1024,
    hop_length: int = 512,
    win_length: int = 1024,
    n_mels: int = 128,
    sample_rate: int = 16000,
    enable_mel: bool = True,
    enable_ild: bool = True,
    enable_ipd: bool = True,
    enable_ipd_stats: bool = True,
    enable_ipd_cos_sin: bool = False,
) -> nn.Module:
    kwargs = dict(
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
        sample_rate=sample_rate,
    )
    if feature_mode == "mono":
        return MonoMelExtractor(**kwargs)
    if feature_mode == "stereo":
        return StereoMelExtractor(**kwargs)
    if feature_mode == "spatial":
        return SpatialExtractor(
            **kwargs,
            enable_mel=enable_mel,
            enable_ild=enable_ild,
            enable_ipd=enable_ipd,
            enable_ipd_stats=enable_ipd_stats,
            enable_ipd_cos_sin=enable_ipd_cos_sin,
        )
    raise ValueError(
        f"unknown feature_mode = {feature_mode!r}, expected one of {FEATURE_MODES}"
    )


CLASSIFIER_TYPES = ("aasist",)


class BaselineModel(nn.Module):
    """TCSE or controlled input features with the fixed AASIST backend.

    The default representation is ILD + cos(IPD) + sin(IPD). Legacy scalar
    arguments are accepted for loading the author's configuration; hidden_dim
    and dropout do not override AASIST's fixed layer dimensions/dropouts.
    """

    def __init__(
        self,
        feature_mode: str = "spatial",
        n_fft: int = 1024,
        hop_length: int = 512,
        win_length: int = 1024,
        n_mels: int = 128,
        sample_rate: int = 16000,
        hidden_dim: int = 128,
        dropout: float = 0.5,
        enable_mel: bool = False,
        enable_ild: bool = True,
        enable_ipd: bool = True,
        enable_ipd_stats: bool = False,
        classifier_type: str = "aasist",
        enable_fbsa: bool = False,
        enable_ipd_cos_sin: bool = True,
    ):
        super().__init__()
        if classifier_type != "aasist":
            raise ValueError("This release supports the AASIST backend; use classifier='aasist'.")
        if enable_fbsa:
            raise ValueError("FBSA is outside the paper's TCSE model and is not included.")
        self.feature_mode = feature_mode
        self.classifier_type = classifier_type
        self.feature_extractor = build_feature_extractor(
            feature_mode=feature_mode,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
            sample_rate=sample_rate,
            enable_mel=enable_mel,
            enable_ild=enable_ild,
            enable_ipd=enable_ipd,
            enable_ipd_stats=enable_ipd_stats,
            enable_ipd_cos_sin=enable_ipd_cos_sin,
        )
        self.input_dim = self.feature_extractor.feature_dim
        self.classifier = AASISTBackend(input_dim=self.input_dim)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(waveform)
        return self.classifier(features)


# Descriptive public name; BaselineModel is retained for checkpoint/API compatibility.
TCSEModel = BaselineModel


if __name__ == "__main__":
    model = TCSEModel().eval()
    waveform = torch.randn(1, 2, 16000 * 4)
    with torch.no_grad():
        logits = model(waveform)
    print(f"TCSE-AASIST: features={model.input_dim}, "
          f"parameters={sum(p.numel() for p in model.parameters()):,}, "
          f"logits={tuple(logits.shape)}")
