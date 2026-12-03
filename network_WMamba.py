import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from mamba_simple import Mamba


def dwt(x):
    x01 = x[:, :, 0::2, :] / 2
    x02 = x[:, :, 1::2, :] / 2
    x1 = x01[:, :, :, 0::2]
    x2 = x02[:, :, :, 0::2]
    x3 = x01[:, :, :, 1::2]
    x4 = x02[:, :, :, 1::2]
    return torch.cat((
        x1 + x2 + x3 + x4,
        -x1 - x2 + x3 + x4,
        -x1 + x2 - x3 + x4,
        x1 - x2 - x3 + x4,
    ), dim=0)


def iwt(x):
    n = x.shape[0] // 4
    ll, hl, lh, hh = x[:n] / 2, x[n:2*n] / 2, x[2*n:3*n] / 2, x[3*n:] / 2
    out = x.new_empty(n, x.shape[1], x.shape[2] * 2, x.shape[3] * 2)
    out[:, :, 0::2, 0::2] = ll - hl - lh + hh
    out[:, :, 1::2, 0::2] = ll - hl + lh - hh
    out[:, :, 0::2, 1::2] = ll + hl - lh - hh
    out[:, :, 1::2, 1::2] = ll + hl + lh + hh
    return out


class LayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        h, w = x.shape[-2:]
        tokens = rearrange(x, 'b c h w -> b (h w) c')
        tokens = nn.functional.layer_norm(tokens, (x.shape[1],), self.weight, self.bias)
        return rearrange(tokens, 'b (h w) c -> b c h w', h=h, w=w)


class SingleMambaBlock(nn.Module):
    def __init__(self, channels, height, width):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.block = Mamba(channels, expand=1, d_state=8, bimamba_type='v6',
                           if_devide_out=True, use_norm=True,
                           input_h=height, input_w=width)

    def forward(self, tokens):
        return tokens + self.block(self.norm(tokens))


class WaveletResidual(nn.Module):
    def __init__(self, channels, height=32, width=32):
        super().__init__()
        self.channels = channels
        self.reduce = nn.Identity() if channels == 192 else nn.Conv2d(channels, 192, 1)
        self.norm = LayerNorm(192)
        self.low = nn.Sequential(
            nn.Conv2d(192, 192, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(192, 192, 3, padding=1),
        )
        self.high = SingleMambaBlock(192, height, width)
        self.expand = nn.Conv2d(192, channels, 1)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(channels, channels // 4), nn.ReLU(inplace=True),
            nn.Linear(channels // 4, channels), nn.Sigmoid(),
        )
        nn.init.normal_(self.expand.weight, std=1e-2)
        nn.init.zeros_(self.expand.bias)
        nn.init.zeros_(self.gate[-2].weight)
        nn.init.constant_(self.gate[-2].bias, -1.1)

    def forward(self, x):
        bands = dwt(self.norm(self.reduce(x)))
        n = x.shape[0]
        ll, high = bands[:n], bands[n:]
        h, w = high.shape[-2:]
        if (h, w) != (self.high.block.input_h, self.high.block.input_w):
            raise ValueError('WaveletResidual high bands must match the configured Mamba scan shape')
        tokens = rearrange(high, 'b c h w -> b (h w) c')
        high_delta = rearrange(self.high.block(self.high.norm(tokens)),
                               'b (h w) c -> b c h w', h=h, w=w)
        delta = iwt(torch.cat((self.low(ll) - ll, high_delta), dim=0))
        return x + self.gate(x).view(n, self.channels, 1, 1) * self.expand(delta)


class CrossModalWindowBlock(nn.Module):
    def __init__(self, channels=192, window=8, heads=4, shift=0):
        super().__init__()
        self.window = window
        self.heads = heads
        self.shift = shift
        self.norm_a = nn.LayerNorm(channels)
        self.norm_b = nn.LayerNorm(channels)
        self.q_a = nn.Linear(channels, channels)
        self.q_b = nn.Linear(channels, channels)
        self.kv_a = nn.Linear(channels, channels * 2)
        self.kv_b = nn.Linear(channels, channels * 2)
        self.out_a = nn.Linear(channels, channels)
        self.out_b = nn.Linear(channels, channels)
        self.scale_a = nn.Parameter(torch.tensor(0.1))
        self.scale_b = nn.Parameter(torch.tensor(0.1))

    def _windows(self, x):
        n, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1).contiguous()
        return x.view(n, h // self.window, self.window, w // self.window,
                      self.window, c).permute(0, 1, 3, 2, 4, 5).reshape(
                          -1, self.window * self.window, c)

    def _image(self, tokens, n, h, w):
        c = tokens.shape[-1]
        return tokens.view(n, h // self.window, w // self.window,
                           self.window, self.window, c).permute(
                               0, 1, 3, 2, 4, 5).reshape(n, h, w, c).permute(
                                   0, 3, 1, 2).contiguous()

    def _mask(self, h, w, device):
        if not self.shift:
            return None
        labels = torch.zeros((1, h, w, 1), device=device)
        hs = (slice(0, -self.window), slice(-self.window, -self.shift),
              slice(-self.shift, None))
        ws = (slice(0, -self.window), slice(-self.window, -self.shift),
              slice(-self.shift, None))
        index = 0
        for rows in hs:
            for cols in ws:
                labels[:, rows, cols, :] = index
                index += 1
        labels = labels.view(1, h // self.window, self.window,
                             w // self.window, self.window, 1).permute(
                                 0, 1, 3, 2, 4, 5).reshape(
                                     -1, self.window * self.window)
        return labels.unsqueeze(1) != labels.unsqueeze(2)

    def _attend(self, q, kv, projection, mask, n):
        batches, length, channels = q.shape
        width = channels // self.heads
        q = q.reshape(batches, length, self.heads, width).transpose(1, 2)
        k, v = kv.chunk(2, dim=-1)
        k = k.reshape(batches, length, self.heads, width).transpose(1, 2)
        v = v.reshape(batches, length, self.heads, width).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) * (width ** -0.5)
        if mask is not None:
            scores = scores.masked_fill(mask.repeat(n, 1, 1).unsqueeze(1), -100.0)
        weights = scores.float().softmax(dim=-1).to(v.dtype)
        result = (weights @ v).transpose(1, 2).reshape(batches, length, channels)
        return projection(result)

    def forward(self, a, b):
        n, _, h, w = a.shape
        if a.shape != b.shape or h % self.window or w % self.window:
            raise ValueError('Cross-modal features must match and be divisible by window size')
        if self.shift:
            a_shift = torch.roll(a, (-self.shift, -self.shift), dims=(-2, -1))
            b_shift = torch.roll(b, (-self.shift, -self.shift), dims=(-2, -1))
        else:
            a_shift, b_shift = a, b
        a_tokens = self.norm_a(self._windows(a_shift))
        b_tokens = self.norm_b(self._windows(b_shift))
        mask = self._mask(h, w, a.device)
        a_delta = self._attend(self.q_a(a_tokens), self.kv_b(b_tokens),
                               self.out_a, mask, n)
        b_delta = self._attend(self.q_b(b_tokens), self.kv_a(a_tokens),
                               self.out_b, mask, n)
        a_delta = self._image(a_delta, n, h, w)
        b_delta = self._image(b_delta, n, h, w)
        if self.shift:
            a_delta = torch.roll(a_delta, (self.shift, self.shift), dims=(-2, -1))
            b_delta = torch.roll(b_delta, (self.shift, self.shift), dims=(-2, -1))
        return a + self.scale_a * a_delta, b + self.scale_b * b_delta


class WMamba(nn.Module):
    VALID_ABLATIONS = {
        'dual_wavelet', 'no_pre_wavelet', 'no_post_wavelet',
        'no_w_mca', 'no_sw_mca', 'no_cross_attention', 'no_wavelets',
        'no_freq_loss',
    }

    def __init__(self, patch_size=16, in_chans=1, embed_dim=192, ablation='dual_wavelet'):
        super().__init__()
        if ablation not in self.VALID_ABLATIONS:
            raise ValueError('Unknown ablation {} in {}'.format(ablation, __file__))
        if embed_dim != 192:
            raise ValueError('dual_wavelet requires embed_dim=192')
        self.ablation = ablation

        self.conv_first1_A = nn.Conv2d(in_chans, 96, 3, 2, 1)
        self.conv_first1_B = nn.Conv2d(in_chans, 96, 3, 2, 1)
        self.conv_first2_A = nn.Conv2d(96, 192, 3, 1, 1)
        self.conv_first2_B = nn.Conv2d(96, 192, 3, 1, 1)
        self.conv_first3_A = nn.Conv2d(192, 192, 3, 1, 1)
        self.conv_first3_B = nn.Conv2d(192, 192, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self.group_norm1 = nn.GroupNorm(32, 192)
        self.group_norm2 = nn.GroupNorm(32, 192)
        self.relu = nn.ReLU()

        self.pre_wavelet_A = WaveletResidual(192)
        self.pre_wavelet_B = WaveletResidual(192)
        self.cross_modal_1 = CrossModalWindowBlock(shift=0)
        self.cross_modal_2 = CrossModalWindowBlock(shift=4)
        self.aux_wavelet = WaveletResidual(384)

        self.upsample = nn.Sequential(nn.Conv2d(384, 1536, 3, 1, 1), nn.PixelShuffle(2))
        self.conv_re_1 = nn.Conv2d(384, 192, 3, 1, 1)
        self.conv_re_2 = nn.Conv2d(192, 64, 3, 1, 1)
        self.conv_re_3 = nn.Conv2d(64, 1, 3, 1, 1)
        self.sigmoid_final = nn.Sigmoid()
        self.glare_head = nn.Sequential(
            nn.Conv2d(64, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1),
        )
        self.object_head = nn.Sequential(
            nn.Conv2d(64, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1),
        )
        nn.init.zeros_(self.glare_head[-1].weight)
        nn.init.constant_(self.glare_head[-1].bias, -4.0)
        nn.init.zeros_(self.object_head[-1].weight)
        nn.init.constant_(self.object_head[-1].bias, -2.0)

    def forward(self, A, B, road_prior, return_aux=False):
        if road_prior.shape != A.shape:
            raise ValueError('road_prior must match the infrared image shape')
        a = self.lrelu(self.conv_first3_A(
            self.lrelu(self.conv_first2_A(self.lrelu(self.conv_first1_A(A))))))
        b = self.lrelu(self.conv_first3_B(
            self.lrelu(self.conv_first2_B(self.lrelu(self.conv_first1_B(B))))))
        a = self.relu(self.group_norm1(2 * a))
        b = self.relu(self.group_norm1(2 * b))
        if self.ablation not in ('no_pre_wavelet', 'no_wavelets'):
            a = self.pre_wavelet_A(a)
            b = self.pre_wavelet_B(b)

        ab, ba = a, b
        if self.ablation not in ('no_w_mca', 'no_cross_attention'):
            ab, ba = self.cross_modal_1(ab, ba)
        if self.ablation not in ('no_sw_mca', 'no_cross_attention'):
            ab, ba = self.cross_modal_2(ab, ba)
        ab = self.relu(self.group_norm2(ab))
        ba = self.relu(self.group_norm2(ba))
        fused = torch.cat((ab, ba), dim=1)
        if self.ablation not in ('no_post_wavelet', 'no_wavelets'):
            fused = self.aux_wavelet(fused)
        fused = self.lrelu(self.conv_re_1(self.upsample(fused)))
        fused = self.lrelu(self.conv_re_2(fused))
        base = self.sigmoid_final(self.conv_re_3(fused))
        visible_low = F.avg_pool2d(B, 17, stride=1, padding=8,
                                   count_include_pad=False)
        infrared_low = F.avg_pool2d(A, 17, stride=1, padding=8,
                                    count_include_pad=False)
        glare = F.avg_pool2d(self.glare_head(fused).sigmoid(), 5,
                             stride=1, padding=2, count_include_pad=False)
        object_map = self.object_head(fused).sigmoid()
        correction = 0.75 * glare * (visible_low - infrared_low).relu()
        correction = (correction * road_prior * (1 - object_map)).clamp(max=0.12)
        output = (base - correction).clamp(0, 1)
        if return_aux:
            return output, {
                'base': base,
                'glare_map': glare,
                'object_map': object_map,
                'correction': correction,
            }
        return output
