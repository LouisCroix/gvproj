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
from trajectory import Controller, METHODS, DESIGN, inversion, conserve


torch.set_num_threads(1)
cfg = ap.EditConfig(tau=.4, device="cpu", dtype="float32")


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


def test_run_resume(tmp_path,monkeypatch):
    src = tmp_path/"src.png"
    Image.new("RGB",(512,512)).save(src)
    samples = [dict(id=str(i),category="1",prior_probe=False,unequal=False,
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
                c.adjust_latents(torch.zeros(2,4,64,64))
            return [Image.new("RGB",(64,64))]*2
    monkeypatch.setattr(ap,"Editor",Fake)
    monkeypatch.setattr(ev,"OfficialMetricAdapter",lambda family,device: family)
    monkeypatch.setattr(study,"score",lambda *args:{m:1. for m in study.METRICS})
    assert study.run(tmp_path,tmp_path,time.monotonic()+1,False)==124
    for _ in range(2):
        assert study.run(tmp_path,tmp_path,time.monotonic()+600,False)==0
        assert len(calls)==2*len(METHODS)
    assert not (tmp_path/"finalists.json").exists()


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
    ctrl = Controller(torch.eye(77),[3],cfg,"corr25",.85,trajectory=path[1:])
    out = ed.sample(path[:1],["cat","dog"],cfg,ctrl)
    assert out.shape==(2,4,8,8) and torch.isfinite(out).all()
    assert len(ctrl.logs)==30 and all(log["statistic_layers"]>0 for log in ctrl.logs)
    assert ed.controller is None

@pytest.mark.parametrize("method",METHODS)
def test_controller(method):
    keep,strength,spatial,late = DESIGN[method]
    torch.manual_seed(42)
    trajectory = torch.randn(30,4,64,64)
    c = Controller(torch.eye(77),[2,4],cfg,method,.71,trajectory)
    baseline = ap.AttentionController(torch.eye(77),[2,4],cfg,c.method,.71)
    x = torch.randn(4,2,256,77).softmax(-1)
    for k in range(30):
        c.begin_step(k)
        baseline.begin_step(k)
        y,ref = c.apply(x,True),baseline.apply(x,True)
        if not keep:
            torch.testing.assert_close(y,ref)
        else:
            torch.testing.assert_close(y[:3],ref[:3])
            torch.testing.assert_close(y[3].sum(-1),torch.ones(2,256))
            torch.testing.assert_close(y[3,...,[2,4]],ref[3,...,[2,4]])
        c.end_step()
        baseline.end_step()
        z = torch.randn(2,4,64,64)
        before = z.clone()
        c.adjust_latents(z)
        torch.testing.assert_close(z[1]-z[0],before[1]-before[0])
        if not strength or (late and k<15):
            assert torch.equal(z,before)
        elif spatial:
            assert 0<c.logs[-1]["gate_mean"]<1
            assert c.logs[-1]["applied_rms"]<c.logs[-1]["residual_rms"]
        else:
            torch.testing.assert_close(z,before+strength*(trajectory[k]-before[0]))
    assert c.mask_steps==((15 if late else 30) if spatial else 0)


def test_keep_mass_fallback():
    x=torch.tensor([[[1.3,.1,.2],[0.,0.,0.]]])
    target=torch.ones_like(x)/3
    z=conserve(x,target,torch.tensor([0]),torch.tensor([1,2]))
    torch.testing.assert_close(z.sum(-1),torch.ones(1,2))
    torch.testing.assert_close(z[0,1],target[0,1])


def test_full_report(tmp_path):
    prior=ev.read_json(ap.ROOT/"prior.json")
    rows=[dict(id=c+str(i),category=c,split="test",image_sha256=c+str(i))
          for c,n in study.QUOTAS.items() for i in range(n+5)]
    data=dict(annotation_sha256=prior["annotation"],samples=rows)
    samples=study.select(data,None)
    assert samples==study.select(data,None)
    jobs=list(study.schedule(samples))
    assert len(jobs)==832 and len(samples)==64
    results={}
    for s,m in jobs:
        scores={family:{} for family in study.FAMILIES}
        scores["clip"]={key:1. for key in study.METRICS}
        scores["clip"]["clip_edit"]={"keep_corr05":6.,"keep_edit_mass":2.,"corr05":3.,
                                      "keep_corr10":7.,"corr10":5.}.get(m,1.)
        results[s["id"],m]=dict(logs=[dict(semantic_distance=.7,attention_js=.1,alpha_edited=1.,
                                    gate_mean=0.,applied_rms=0.)],scores=scores,seconds=1.,initial=s["id"])
    assert study.report(tmp_path,jobs,results)
    df=pd.read_csv(tmp_path/"paired.csv")
    assert set(df.n)=={64}
    test=df[(df.group=="all")&(df.metric=="clip_edit")].set_index("method").delta
    assert test["corr05_interaction"]==2 and test["corr10_interaction"]==1
    assert (tmp_path/"screen.csv").exists()


def test_shortlist(tmp_path):
    from selection import lock
    rows = [dict(id=str(i),method=m,clip_edit=20.,lpips_bg=.2,prior_probe=i<21)
            for i in range(64) for m in METHODS]
    frame = pd.DataFrame(rows)
    with pytest.raises(ValueError):
        lock(frame.iloc[:-1],tmp_path)
    lock(frame,tmp_path)
    first = ev.read_json(tmp_path/"finalists.json")
    assert len(first["methods"])==2 and all(r["status"]=="exploratory" for r in first["candidates"])
    for j,m in enumerate(METHODS[3:8]):
        frame.loc[frame.method==m,"lpips_bg"]=.12-j*.01
    lock(frame,tmp_path)
    assert ev.read_json(tmp_path/"finalists.json")["methods"]==list(reversed(METHODS[4:8]))
