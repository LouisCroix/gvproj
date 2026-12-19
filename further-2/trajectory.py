"""Shared DDIM inversion and paired reconstruction residuals."""
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

import adaptive_p2p as ap

@torch.inference_mode()
def inversion(editor, case, cfg, sample_id):
    """Cache z_T and the 30 latent destinations in denoising order."""
    folder = Path(cfg.output_dir)/"inversions"/sample_id
    path, info = folder/"trajectory.pt", folder/"info.json"
    if path.exists() and info.exists():
        import json
        meta = json.loads(info.read_text(encoding="utf8"))
        if ap.file_hash(path) == meta["sha256"]:
            return torch.load(path, map_location="cpu", weights_only=True), meta
    start = time.monotonic()
    with Image.open(case.source_image) as image:
        pixels = torch.from_numpy(np.array(image.convert("RGB"))).permute(2,0,1)[None]
    vae = editor.pipe.vae
    x = vae.encode(pixels.to(editor.device, torch.float32)/127.5-1).latent_dist.mean
    z = (x * vae.config.scaling_factor).to(editor.dtype)
    inv = editor.scheduler(cfg, inverse=True)
    if not torch.equal(inv.timesteps.flip(0), editor.scheduler(cfg).timesteps):
        raise RuntimeError("DDIM timesteps are not paired")
    editor.controller = None
    context = editor.embeddings([case.source_prompt])
    states = [z]
    for t in inv.timesteps:
        noise = editor.pipe.unet(inv.scale_model_input(z,t), t, encoder_hidden_states=context).sample
        z = inv.step(noise,t,z).prev_sample
        states.append(z)
    # Index 0 is z_T, index 1 is the destination of step zero, last is VAE z_0.
    states = torch.cat(states[::-1]).cpu()
    if not torch.isfinite(states).all():
        raise FloatingPointError("Non-finite inverse trajectory")
    folder.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    torch.save(states, tmp)
    tmp.replace(path)
    meta = dict(sha256=ap.file_hash(path), seconds=time.monotonic()-start)
    ap.save_json(info, meta)
    return states, meta

# (preserve edit-token mass, maximum residual multiplier, spatial, late)
DESIGN = {
    "p2p":              (False, 0., False, False),
    "soft_adaptive":    (False, 0., False, False),
    "keep_edit_mass":   (True,  0., False, False),
    "corr25":           (False, .25, False, False),
    "corr50":           (False, .50, False, False),
    "corr75":           (False, .75, False, False),
    "corr100":          (False, 1., False, False),
    "spatial":          (False, 1., True, False),
    "late":             (False, 1., False, True),
    "spatial_late":     (False, 1., True, True),
    "keep_corr50":      (True, .50, False, False),
    "keep_spatial_late":(True, 1., True, True),
}
METHODS = tuple(DESIGN)


def conserve(mixed, target, edited, other):
    """Keep edited components unchanged when feasible, rescale remaining mass."""
    x = mixed.float()
    mass = x.index_select(-1, edited).sum(-1, keepdim=True)
    rest = x.index_select(-1, other).sum(-1, keepdim=True)
    scaled = x * ((1-mass).clamp_min(0)/rest.clamp_min(1e-8))
    scaled.index_copy_(-1, edited, x.index_select(-1, edited))
    total = x.sum(-1, keepdim=True)
    fallback = torch.where(total>1e-8, x/total.clamp_min(1e-8), target.float())
    return torch.where((mass<=1)&(rest>1e-8), scaled, fallback).to(target.dtype)


class Controller(ap.AttentionController):
    def __init__(self, mapper, indices, cfg, method, semantic, trajectory=None):
        if cfg.steps!=30 or cfg.tau!=.4 or not indices:
            raise ValueError("Expected a 30-step, tau=.4 replacement case")
        super().__init__(mapper, indices, cfg, "p2p" if method=="p2p" else "soft_adaptive", semantic)
        self.variant = method
        self.keep, self.strength, self.spatial, self.late = DESIGN[method]
        self.edited = torch.tensor(indices,device=mapper.device,dtype=torch.long)
        self.other = torch.tensor([i for i in range(mapper.shape[1]) if i not in indices],
                                  device=mapper.device,dtype=torch.long)
        if self.strength and (trajectory is None or trajectory.shape[:2] != (30,4) or trajectory.ndim!=4):
            raise ValueError("Missing or invalid DDIM trajectory")
        self.trajectory = trajectory
        self.mask, self.mask_sum, self.mask_steps = None, 0, 0
        self.maps = []

    def begin_step(self, step):
        super().begin_step(step)
        self.maps.clear()

    def apply(self, probabilities, is_cross):
        if not is_cross or not (self.keep or self.spatial):
            return super().apply(probabilities, is_cross)
        source, target = probabilities[2], probabilities[3]
        mapped = torch.einsum("hqw,wn->hqn", source, self.mapper.to(source))
        q = source.shape[1]
        if q <= 32**2:
            a = mapped.index_select(-1,self.edited).float().sum(-1).mean(0)
            b = target.index_select(-1,self.edited).float().sum(-1).mean(0)
            self._stats.append(ap.normalized_js(a,b).detach())
            if self.spatial and q in (256,1024):
                side = 16 if q==256 else 32
                self.maps.append(torch.stack((a,b)).view(2,1,side,side))
        weights = target.new_ones(target.shape[-1])
        weights.index_fill_(0, self.edited, self.weight)
        mixed = mapped*weights + target*(1-weights)
        out = probabilities.clone()
        out[3] = conserve(mixed, target, self.edited, self.other) if self.keep else mixed
        return out

    def spatial_mask(self):
        if not self.maps:
            return None
        # Batch percentile calculation across layers to avoid GPU synchronizations.
        maps = torch.cat([F.interpolate(m,(64,64),mode="bilinear",align_corners=False)
                          for m in self.maps],0).view(-1,2,4096)
        scale = torch.quantile(maps,.95,dim=2,keepdim=True).clamp_min(1e-8)
        heat = (maps/scale).clamp(0,1).mean(0).amax(0).view(1,1,64,64)
        if heat.std().item()<.02:
            return None
        self.mask = heat if self.mask is None else .8*self.mask+.2*heat
        return F.avg_pool2d(F.max_pool2d(self.mask,3,1,1),3,1,1,count_include_pad=False)

    def adjust_latents(self, z):
        log = self.logs[-1]
        log.update(gate_mean=0., residual_rms=0., applied_rms=0.)
        if not self.strength:
            return
        mask = self.spatial_mask() if self.spatial else None
        if self.late and self.step<15:
            return
        gate = self.strength
        if self.spatial:
            if mask is None:
                log["mask_skipped"] = True
                return
            self.mask_sum = self.mask_sum + mask
            self.mask_steps += 1
            gate = self.strength*(1-mask[0])
            log["mask_mean"] = mask.mean().item()
        expected = self.trajectory[self.step].to(z)
        error = expected.float() - z[0].float()
        update = error * gate
        # Common correction preserves the instantaneous edit difference.
        z[1].copy_(z[1].float()+update)
        if not self.spatial and self.strength==1.:
            z[0].copy_(expected)
        else:
            z[0].copy_(z[0].float()+update)
        log.update(gate_mean=float(gate.mean().item() if self.spatial else gate),
                   residual_rms=error.square().mean().sqrt().item(),
                   applied_rms=update.square().mean().sqrt().item())
