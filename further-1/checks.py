"""Offline numerical, scheduling and resumability checks. Run from further-1."""
import time
from types import SimpleNamespace as NS

import pandas as pd
import pytest
import torch
from PIL import Image
from transformers import CLIPTokenizer

import study
from study import ap, ev
from release import Controller, METHODS, PROBES, MAIN, OFFSET, inversion, width, window
from pilot_controller import PilotController

torch.set_num_threads(1)
cfg = ap.EditConfig(tau=.4, device="cpu", dtype="float32")


@pytest.mark.parametrize("s", [.2,.53,.66,.7,.81,.98])
def test_curves(s):
    assert 4 <= width(s) <= 12
    for name in ("release","mass12","plateau"):
        c = Controller(torch.eye(77),[1],cfg,name,s)
        curve = []
        for k in range(30):
            c.begin_step(k)
            curve.append(c.weight)
            c.end_step()
        assert curve == sorted(curve,reverse=True)
        if name=="release":
            assert sum(curve)==pytest.approx(8+width(s)/2)
        else:
            assert sum(curve)==pytest.approx(12)
    assert width(.5)>width(.9)


def test_control_and_correction():
    x = torch.rand(4,2,256,77).softmax(-1)
    states = torch.randn(30,4,64,64)
    for m in METHODS:
        c = Controller(torch.eye(77),[2],cfg,m,.84,[.3]*30,states)
        if m in MAIN[:2]:
            base = PilotController(torch.eye(77),[2],cfg,m,.84)
        for k in range(30):
            c.begin_step(k)
            y = c.apply(x,True)
            assert torch.equal(y[:3],x[:3])
            if m in MAIN[:2]:
                base.begin_step(k)
                assert torch.equal(y,base.apply(x,True))
                base.end_step()
            c.end_step()
            z = torch.randn(2,4,64,64)
            before = z.clone()
            c.adjust_latents(z)
            if m.endswith("_corrected"):
                torch.testing.assert_close(z[0],states[k])
                torch.testing.assert_close(z[1]-z[0],before[1]-before[0])
            elif m!="weak_spatial":
                assert torch.equal(z,before)
            if m=="shuffled":
                assert c.weight==.3


def test_inversion_cache(tmp_path):
    image = tmp_path/"orig.png"
    Image.new("RGB",(512,512)).save(image)
    case = ap.prepare_case("a cat","a dog",image)
    ed = ap.Editor.__new__(ap.Editor)
    ed.device = torch.device("cpu")
    ed.dtype = torch.float32
    ed.embeddings = lambda prompts: None
    z = torch.randn(1,4,64,64)
    ed.pipe = NS(vae=NS(config=NS(scaling_factor=1.),encode=lambda image:NS(latent_dist=NS(mean=z))),
                 unet=lambda state,t,**kwargs:NS(sample=torch.zeros_like(state)))
    local = ap.EditConfig(output_dir=str(tmp_path),tau=.4,device="cpu",dtype="float32")
    states, meta = inversion(ed,case,local,"one")
    assert states.shape==(31,4,64,64)
    torch.testing.assert_close(states[-1],z[0])
    assert states[0].std()<states[-1].std()
    ed.pipe = None
    cached, meta2 = inversion(ed,case,local,"one")
    assert torch.equal(states,cached) and meta==meta2


def test_full_plan(tmp_path):
    prior = ev.read_json(ap.ROOT/"prior.json")
    tok = CLIPTokenizer.from_pretrained(ap.ROOT/"tests/fixtures/tokenizer",local_files_only=True)
    mock = []
    for cat,n in zip("1567",[78,25,38,6]):
        ids = [i for i in prior["pilot"] if i.startswith(cat)]
        ids.extend([cat+"new"+str(j) for j in range(n-len(ids))])
        for j,i in enumerate(ids):
            prompt = "a gaint" if i in prior["mapper"] else "a dog"
            mock.append(dict(id=i,order=j,category=cat,split="test",case=dict(source_prompt="a cat",target_prompt=prompt)))
    samples = study.select(dict(samples=mock,annotation_sha256=prior["annotation"]),tok)
    jobs = list(study.schedule(samples))
    assert len(jobs)==597
    results = {}
    for s,m in jobs:
        scores = {family:{} for family in study.FAMILIES}
        scores["clip"]={key:1. for key in study.METRICS}
        results[s["id"],m]=dict(logs=[dict(semantic_distance=.7,attention_js=.1,alpha_edited=1.)],
                                scores=scores,seconds=1.,initial=s["id"])
    assert study.report(tmp_path,jobs,results)
    df = pd.read_csv(tmp_path/"paired.csv")
    assert df.groupby("group").n.min().to_dict()==dict(all=147,mapper=14,probe=16,remaining=129)
    assert (df.delta==0).all()


def test_run_resume(tmp_path,monkeypatch):
    src = tmp_path/"src.png"
    Image.new("RGB",(512,512)).save(src)
    samples = [dict(id=str(i),category="1",cohort="remaining",probe=True,unequal=False,donor=str(1-i),
                    mask=[1000,300],case=dict(source_prompt="a cat",target_prompt="a dog",source_image=str(src)))
               for i in range(2)]
    monkeypatch.setattr(study,"select",lambda *a:samples)
    monkeypatch.setattr(ev,"prepare_dataset",lambda *a:dict(annotation_sha256="x",tokenizer=dict(revision="x"*40)))
    monkeypatch.setattr(study,"inversion",lambda *a:(torch.ones(31,4,64,64),dict(seconds=1,sha256="test")))
    calls = []
    class Fake:
        def __init__(self,cfg):
            self.device="cpu"
            self.pipe=NS(tokenizer=CLIPTokenizer.from_pretrained(ap.ROOT/"tests/fixtures/tokenizer",local_files_only=True))
        def semantic_distance(self,*args): return .5
        def sample(self,z,prompts,cfg,c):
            calls.append(c.variant)
            for step in range(30):
                c.begin_step(step)
                c.end_step()
            return [Image.new("RGB",(64,64))]*2
    monkeypatch.setattr(ap,"Editor",Fake)
    monkeypatch.setattr(ev,"OfficialMetricAdapter",lambda family,device: family)
    monkeypatch.setattr(study,"score",lambda *args:{m:1. for m in study.METRICS})
    assert study.run(tmp_path,tmp_path,time.monotonic()+1,False)==124
    for _ in range(2):
        assert study.run(tmp_path,tmp_path,time.monotonic()+600,False)==0
        assert len(calls)==2*(len(MAIN)+len(PROBES))
    assert (tmp_path/"blind_key.csv").exists()


def test_real_ddim_sampling_loop():
    from diffusers import UNet2DConditionModel
    ed = ap.Editor.__new__(ap.Editor)
    ed.device, ed.dtype, ed.controller = torch.device("cpu"), torch.float32, None
    net = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4,
        down_block_types=("CrossAttnDownBlock2D",), up_block_types=("CrossAttnUpBlock2D",),
        block_out_channels=(16,), layers_per_block=1, cross_attention_dim=12,
        attention_head_dim=2, norm_num_groups=4).eval()
    ed.pipe = NS(unet=net)
    net.set_attn_processor({n:ap.ControlledAttentionProcessor(ed) for n in net.attn_processors})
    ed.embeddings = lambda ps: torch.zeros(len(ps),77,12)
    ed.decode = lambda x: x
    path = torch.randn(31,4,8,8)
    ctrl = Controller(torch.eye(77),[3],cfg,"release_corrected",.85,trajectory=path[1:])
    out = ed.sample(path[:1],["cat","dog"],cfg,ctrl)
    assert torch.equal(out[0],path[-1]) and torch.isfinite(out).all()
    assert len(ctrl.logs)==30 and all(log["statistic_layers"]>0 for log in ctrl.logs)
    assert ed.controller is None
