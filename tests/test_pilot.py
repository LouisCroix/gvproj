import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from transformers import CLIPTokenizer

import adaptive_p2p as ap
import pilot_controller as pc
import pilot_study as study


@pytest.mark.parametrize("a,b", [("cat", "motorcycle"), ("cat", "gaint"), ("gaint", "cat"),
                                 ("cat", "dog"), ("icecream", "cake")])
def test_mapper(a,b):
    tok = CLIPTokenizer.from_pretrained(ap.ROOT/"tests/fixtures/tokenizer", local_files_only=True)
    case = ap.prepare_case(f"a {a} near the tree", f"a {b} near the tree")
    mapper, _, src, tgt = ap.alignment(case, tok)
    fixed = pc.offset_mapper(case, tok, mapper, src, tgt)
    torch.testing.assert_close(fixed.sum(1), torch.ones(77))
    assert fixed[max(src)+1,max(tgt)+1] == 1
    assert fixed[len(tok.encode(case.source_prompt))-1,len(tok.encode(case.target_prompt))-1] == 1
    assert torch.allclose(fixed[src][:,tgt].sum(1), torch.ones(len(src)))
    if len(src)==len(tgt):
        assert torch.equal(mapper, fixed)


def test_all_controllers():
    cfg = ap.EditConfig(tau=.4)
    torch.manual_seed(12)
    p = torch.randn(4,2,256,77).softmax(-1)
    for m in pc.METHODS:
        ctrl = pc.PilotController(torch.eye(77), [2,3], cfg, m, .25, [.5]*30)
        if m in ap.METHODS:
            orig = ap.AttentionController(torch.eye(77), [2,3], cfg, m, .25)
        for step in range(30):
            ctrl.begin_step(step)
            q = ctrl.apply(p, True)
            ctrl.end_step()
            assert torch.equal(q[:3],p[:3]) and torch.isfinite(q).all()
            if m in ap.METHODS:
                orig.begin_step(step)
                assert torch.equal(q,orig.apply(p,True))
                orig.end_step()
            if m.endswith("_norm") or m=="keep_edit_mass":
                torch.testing.assert_close(q[3].sum(-1),torch.ones(2,256))
            z = torch.randn(2,4,64,64)
            before = z.clone()
            ctrl.adjust_latents(z)
            assert torch.equal(z[0],before[0])
            assert (not torch.equal(z[1],before[1])) == (m in pc.SPATIAL and 6<=step<=23)
        if m in ("plateau","constant"):
            assert sum(r["alpha_edited"] for r in ctrl.logs) == pytest.approx(
                12 if m=="plateau" else 4.725110252635182)


def test_matching():
    x = study.matched([.99,.01,.1,0],2.2)
    assert sum(x)==pytest.approx(2.2) and x[-1]==0 and max(x)<=1


def test_worker_and_resume(tmp_path, monkeypatch):
    tok = CLIPTokenizer.from_pretrained(ap.ROOT/"tests/fixtures/tokenizer", local_files_only=True)
    source = tmp_path/"original.png"
    Image.new("RGB",(512,512)).save(source)
    samples = [dict(id=str(i), category="1", split="test", mask=[5000,1000],
                    case=dict(source_prompt=f"a {a} near a tree",target_prompt=f"a {b} near a tree",
                              source_image=str(source)))
               for i,(a,b) in enumerate([("cat","gaint"),("gaint","cat"),("cat","dog")])]
    mock = dict(samples=samples, tokenizer=dict(revision="a"*40),annotation_sha256="test")
    monkeypatch.setattr(study.ev,"prepare_dataset",lambda *args:mock)
    hits = []
    class Editor:
        def __init__(self,cfg):
            self.device="cpu"
            self.pipe=type("Pipe",(),dict(tokenizer=tok))
        def semantic_distance(self,*args):
            return .4
        def prepare_initial(self,case,cfg):
            hits.append(cfg.inverse_guidance_scale)
            return None, dict(inversion_seconds=.1,identity={})
        def sample(self,latent,prompts,cfg,ctrl):
            for step in range(30):
                ctrl.begin_step(step)
                ctrl.end_step()
            return [Image.new("RGB",(32,32))]*2
    class Metrics:
        def __init__(self,family,device):
            self.family=family
        def calculate(self,*args):
            return {k:1. for k in {"lpips":["lpips_bg"],"clip":["clip_edit","clip_whole"],
                    "structure":["structure_distance"],"pixels":["mse_bg","psnr_bg","ssim_bg"]}[self.family]}
    monkeypatch.setattr(ap,"Editor",Editor)
    monkeypatch.setattr(study.ev,"OfficialMetricAdapter",Metrics)
    for _ in range(2):
        assert study.run(tmp_path,tmp_path,time.monotonic()+500,False)==0
        assert len(hits)==6
        assert study.ev.read_json(tmp_path/"coverage.json")["scored"]==3*len(pc.METHODS)
        df=pd.read_csv(tmp_path/"paired.csv")
        assert (df[df.method=="norm_interaction"].delta==0).all()
        assert (df[df.method=="p2p_offset"].n==2).all()

