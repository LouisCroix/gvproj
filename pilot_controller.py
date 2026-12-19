"""Training-free ablations. The three historical methods keep their original controller."""
import math
from collections import defaultdict

import torch
from torch.nn import functional as F

import adaptive_p2p as ap

BASE = ap.METHODS
MAPPER = ("p2p", "soft_adaptive", "p2p_offset", "adaptive_offset")
REPLAY = ("shuffle", "category_mean", "text_matched", "attention_matched", "reverse_matched")
SPATIAL = ("spatial", "spatial_norm", "global_pull")
LOCAL = ("resolution", "low_only", "high_only", "layer_head")
METHODS = (*BASE, *MAPPER[2:], "constant", "plateau", "text", "attention", "reverse",
           "p2p_norm", "fixed_norm", "adaptive_norm", "keep_edit_mass",
           *SPATIAL, *LOCAL, "inverse75", *REPLAY)


def offset_mapper(case, tokenizer, mapper, src, tgt):
    """Keep the original replacement blocks, shift the suffix including EOS."""
    if not src or max(src) == max(tgt):
        return mapper
    shift = max(tgt) - max(src)
    last = mapper.shape[0] - 1
    eos = len(tokenizer.encode(case.source_prompt)) - 1
    if eos + shift != len(tokenizer.encode(case.target_prompt)) - 1:
        raise ValueError("Token offsets are inconsistent with EOS")
    # When the target is shorter the original trailing diagonal can also
    # overwrite part of the last replacement block. Rebuild all blocks.
    result = torch.zeros_like(mapper)
    aligner = ap.load_aligner()
    i = j = 0
    for pos, (a, b) in enumerate(zip(case.source_prompt.split(), case.target_prompt.split())):
        if a == b:
            continue
        left = aligner.get_word_inds(case.source_prompt, pos, tokenizer).tolist()
        right = aligner.get_word_inds(case.target_prompt, pos, tokenizer).tolist()
        if not left or not right or left[0]-i != right[0]-j:
            raise ValueError("Invalid replacement span")
        for k in range(left[0]-i):
            result[i+k, j+k] = 1
        if len(left) == len(right):
            result[left, right] = 1
        else:
            for col in right:
                result[left, col] = 1 / len(right)
        i, j = left[-1]+1, right[-1]+1
    rows = torch.arange(i, last + 1, device=result.device)
    result[rows, (rows + shift).clamp_max(last)] = 1
    if not torch.allclose(result.sum(-1), torch.ones_like(result[:, 0])):
        raise ValueError("Invalid offset mapping")
    return result


def normalize(mixed, target, indices, keep_mass=False):
    x = mixed.float()
    if keep_mass:
        other = torch.ones(x.shape[-1], dtype=torch.bool, device=x.device)
        other[indices] = False
        mass = x[..., indices].sum(-1, keepdim=True)
        rest = x[..., other].sum(-1, keepdim=True)
        scaled = x.clone()
        scaled[..., other] *= (1 - mass).clamp_min(0) / rest.clamp_min(1e-8)
        return torch.where((mass <= 1) & (rest > 1e-8), scaled,
                           normalize(x, target, indices)).to(target.dtype)
    total = x.sum(-1, keepdim=True)
    return torch.where(total > 1e-8, x / total.clamp_min(1e-8), target.float()).to(target.dtype)


def head_js(a, b):
    a, b = a.clamp_min(1e-8), b.clamp_min(1e-8)
    p, q = a / a.sum(-1, True), b / b.sum(-1, True)
    m = (p + q) / 2
    return ((p * (p / m).log() + q * (q / m).log()).sum(-1) / (2 * math.log(2))).clamp(0, 1)


class PilotController(ap.AttentionController):
    def __init__(self, mapper, indices, cfg, name, semantic, replay=None):
        if name not in METHODS or cfg.steps != 30 or cfg.tau != .4:
            raise ValueError("Pilot requires a registered method, 30 steps and tau=.4")
        base = "p2p" if name.startswith("p2p") else (
            "soft_fixed" if name in ("soft_fixed", "fixed_norm") else "soft_adaptive")
        super().__init__(mapper, indices, cfg, base, semantic)
        self.name, self.replay = name, replay
        self.head_history = {}
        self.mask = None
        self.mask_sum = 0
        self.mask_steps = 0

    def begin_step(self, step):
        super().begin_step(step)
        self.maps, self.rows, self.local_weights = [], defaultdict(list), []
        self.layer = 0
        self.window = ap.cosine_window(step, 30, .4)
        if self.name in REPLAY:
            self.weight = float(self.replay[step])
        elif self.name == "constant":
            self.weight = .75 * sum(ap.cosine_window(i, 30, .4) for i in range(12))/12 if step < 12 else 0.
        elif self.name == "plateau":
            self.weight = (1. if step < 8 else .5*(1+math.cos(math.pi*(step-7)/9)) if step < 16 else 0.)
        elif self.name in ("text", "attention", "reverse"):
            s = 0 if self.name == "attention" else self.semantic
            d = 0 if self.name == "text" else self.previous_ema
            strength = 1 - .5*s + (.5 if self.name == "reverse" else -.5)*d
            self.weight = self.window * min(1., max(.2, strength))
            self.clipped = strength >= 1 or strength <= .2

    def apply(self, probabilities, is_cross):
        if not is_cross:
            return super().apply(probabilities, False)
        src, tgt = probabilities[2], probabilities[3]
        mapped = torch.einsum("hqw,wn->hqn", src, self.mapper.to(src))
        side = math.isqrt(src.shape[1])
        a = mapped[..., self.indices].float().sum(-1)
        b = tgt[..., self.indices].float().sum(-1)
        if side <= 32:
            self._stats.append(ap.normalized_js(a.mean(0), b.mean(0)).detach())
        if self.name in SPATIAL and side in (16, 32):
            heat = torch.stack([a.mean(0), b.mean(0)]).reshape(1, 2, side, side)
            heat = F.interpolate(heat, size=(64, 64), mode="bilinear", align_corners=False)
            p95 = torch.quantile(heat.flatten(2), .95, dim=2)[..., None, None]
            self.maps.append((heat / p95.clamp_min(1e-8)).clamp(0, 1))
        w = self.weight
        if (self.name == "resolution" or (self.name == "low_only" and side <= 16)
                or (self.name == "high_only" and side >= 32)):
            w = {8: self.window, 16: .85*self.window, 64: .5*w}.get(side, w)
        elif self.name == "layer_head":
            current = head_js(a, b)
            prev = self.head_history.get(self.layer, torch.zeros_like(current))
            w = self.window * (1 - .5*self.semantic - .5*prev).clamp(.2, 1)
            self.head_history[self.layer] = .8*prev + .2*current.detach()
            self.layer += 1
        weights = tgt.new_ones((tgt.shape[0], 1, tgt.shape[-1]))
        if torch.is_tensor(w):
            weights[..., self.indices] = w[:, None, None].to(tgt)
        else:
            weights[..., self.indices] = w
        if self.name in LOCAL:
            self.local_weights.append(weights[:, 0, self.indices[0]].float())
        mixed = mapped * weights + tgt * (1 - weights)
        if self.name.endswith("_norm") or self.name == "keep_edit_mass":
            mixed = normalize(mixed, tgt, self.indices, self.name == "keep_edit_mass")
        self.rows[side].append((mixed.float().sum(-1)-1).abs().flatten())
        out = probabilities.clone()
        out[3] = mixed
        return out

    def end_step(self):
        super().end_step()
        log = self.logs[-1]
        if self.local_weights:
            actual = torch.cat(self.local_weights)
            log.update(alpha_edited=actual.mean().item(), alpha_min=actual.min().item(),
                       alpha_max=actual.max().item())
        if hasattr(self, "clipped"):
            log["clipped"] = self.clipped
        for side, rows in self.rows.items():
            x = torch.cat(rows)
            log[f"row_mae_{side}"] = x.mean().item()
            log[f"row_p95_{side}"] = x.kthvalue(math.ceil(.95*x.numel())).values.item()

    def adjust_latents(self, latents):
        if not self.maps or not 6 <= self.step <= 23:
            return
        heat = torch.stack(self.maps).mean(0).amax(1, keepdim=True)
        if heat.std() < .02:
            return
        self.mask = heat if self.mask is None else .8*self.mask + .2*heat
        mask = F.avg_pool2d(F.max_pool2d(self.mask, 3, 1, 1), 3, 1, 1, count_include_pad=False)
        self.mask_sum = self.mask_sum + mask
        self.mask_steps += 1
        bg = 1 - mask
        if self.name == "global_pull":
            bg = bg.mean()
        update = .25*bg*(latents[:1].float()-latents[1:2].float())
        latents[1:2].add_(update.to(latents))
        self.logs[-1].update(mask_mean=mask.mean().item(), update_norm=update.norm().item())

