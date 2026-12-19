"""Ablations on the release of source cross-attention and DDIM trajectory error."""
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import adaptive_p2p as ap
from pilot_controller import PilotController

MAIN = ("p2p", "plateau", "release")
OFFSET = ("plateau_offset", "release_offset")
PROBES = ("gain", "shuffled", "mass12", "plateau_corrected", "release_corrected",
          "soft_adaptive", "keep_edit_mass", "weak_spatial")
METHODS = MAIN + OFFSET + PROBES


def width(semantic):
    # Centered near the previous pilot mean. All choices fixed before scoring.
    return max(4, min(12, round(8 + 20*(.70 - semantic))))


def window(step, length=8, start=8):
    if step < start:
        return 1.
    if step >= start + length:
        return 0.
    return .5*(1 + math.cos(math.pi*(step-start+1)/(length+1)))


class Controller(PilotController):
    def __init__(self, mapper, indices, cfg, method, semantic, replay=None, trajectory=None):
        if method not in METHODS:
            raise ValueError(method)
        parent = {"p2p":"p2p", "weak_spatial":"spatial", "soft_adaptive":"soft_adaptive",
                  "keep_edit_mass":"keep_edit_mass"}.get(method, "plateau")
        super().__init__(mapper, indices, cfg, parent, semantic)
        self.variant = method
        self.length = width(semantic)
        self.start = 8
        if method == "mass12":
            self.length = 2 * round(self.length/2)
            self.start = 12 - self.length//2
        if method == "shuffled":
            if replay is None or len(replay) != cfg.steps:
                raise ValueError("Missing donor curve")
            self.replay = replay
        self.trajectory = trajectory
        if method.endswith("_corrected") and (trajectory is None or len(trajectory) != cfg.steps):
            raise ValueError("Missing inverse trajectory")

    def begin_step(self, step):
        super().begin_step(step)
        if self.variant.startswith("release") or self.variant == "mass12":
            self.weight = window(step, self.length, self.start)
        elif self.variant == "gain" and step >= 8:
            self.weight *= max(.2, min(1., 1-.5*self.semantic-.5*self.previous_ema))
        elif self.variant == "shuffled":
            self.weight = self.replay[step]

    def adjust_latents(self, latents):
        super().adjust_latents(latents)
        if self.variant.endswith("_corrected"):
            # Move the source back onto its inverse DDIM path. Apply the same
            # residual to the target, preserving the predicted edit difference.
            expected = self.trajectory[self.step].to(latents)
            error = expected.float() - latents[0].float()
            latents[1].copy_(latents[1].float()+error)
            latents[0].copy_(expected)
            self.logs[-1]["residual_rms"] = error.square().mean().sqrt().item()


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
