"""Offline numerical, scheduling and resumability checks. Run from further-5."""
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
    samples = [dict(id=str(i),category="1",screen=False,prior_probe=False,unequal=False,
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
    from review_scores import summarize
    key=pd.read_csv(tmp_path/"blind_key.csv",dtype=str)
    assert len(key)==6
    assert set(zip(key.method,key.reference))==set(study.ADAPTIVE)
    form=tmp_path/"blind"/"scores.csv"
    table=pd.read_csv(form,dtype=str)
    table["semantic"]=table.code.map({r.code:"A" if r.A==r.method else "B" for r in key.itertuples()})
    table.to_csv(form,index=False)
    summarize(tmp_path)
    summary=pd.read_csv(tmp_path/"blind_summary.csv")
    assert summary[summary.group=="all147"].wins.sum()==6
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
    ctrl = Controller(torch.eye(77),[3],cfg,"corr025",.85,trajectory=path[1:])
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
    expected = "p2p" if method.startswith("p2p") else "soft_adaptive"
    assert c.method == expected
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



def test_frozen_report(tmp_path):
    prior=ev.read_json(ap.ROOT/"prior.json")
    rows=[dict(id=i,category=i[0],order=j,split="test",image_sha256=h)
          for j,(i,h) in enumerate(prior["images"].items())]
    rows.append(dict(id="dev",split="dev"))
    samples=study.select(dict(samples=rows,annotation_sha256=prior["annotation"]),None)
    assert METHODS==("p2p","soft_adaptive","p2p_corr025","p2p_corr05","corr025","corr05")
    assert [DESIGN[m][1] for m in METHODS]==[0,0,.025,.05,.025,.05]
    jobs=list(study.schedule(samples))
    assert len(jobs)==882
    results={}
    for s,m in jobs:
        scores={family:{} for family in study.FAMILIES}
        scores["clip"]={key:float(int(s["id"][-1])+1)*(1.1 if m=="corr05" else 1) for key in study.METRICS}
        results[s["id"],m]=dict(logs=[dict(semantic_distance=.7,attention_js=.1,alpha_edited=1.)],
                             scores=scores,seconds=1.,initial=s["id"])
    assert study.report(tmp_path,jobs,results)
    df=pd.read_csv(tmp_path/"paired.csv")
    assert df.groupby("group").n.min().to_dict()==dict(all147=147,screen64=64,validation83=83,sensitivity70=70)
    assert len(df)==440
    r=df[(df.method=="corr05") & (df.metric=="clip_edit")]
    assert (r.pct_low-10).abs().max()<1e-8 and (r.pct_high-10).abs().max()<1e-8
    assert not (tmp_path/"finalists.json").exists()
    effects=pd.read_csv(tmp_path/"adaptive_effects.csv")
    assert len(effects)==60
    subset=effects[(effects.group=="all147") & (effects.metric=="clip_edit")].set_index("method")
    assert subset.loc["corr05","reference"]=="p2p_corr05"
    assert subset.loc["interaction05","delta"]==pytest.approx(subset.loc["corr05","delta"])
    assert pd.isna(subset.loc["interaction05","pct"])
    assert subset.loc["interaction025","delta"]==0


def test_interaction_removes_adaptive_main_effect():
    rows=[dict(category="1",id=str(i),method=m,clip_edit=v,lpips_bg=2.)
          for i in range(4) for m,v in zip(METHODS,[10,12,9,7,11,10])]
    df=study.granular(pd.DataFrame(rows))
    assert (df[df.method=="interaction025"].clip_edit==0).all()
    assert (df[df.method=="interaction05"].clip_edit==1).all()
