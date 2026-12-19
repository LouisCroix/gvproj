"""Frozen screening rules and read-only import from the verified second round."""
import json
import shutil
import numpy as np
import pandas as pd
import adaptive_p2p as ap
from trajectory import DESIGN

OLD_SHA = "7d0440f5396005e6e27f19d4dba0bdc5df4fc1e06501b96d86ac650eaccf4987"


def reuse(out, identity, samples):
    old = out.parent/"p2p_further_2"
    protocol = old/"protocol.json"
    note = out/"reuse.json"
    if note.exists() or (out/"runs").exists():
        return
    count = 0
    if protocol.exists() and ap.file_hash(protocol)==OLD_SHA:
        prev = json.loads(protocol.read_text())
        if (prev["protocol"]==identity["protocol"] and
            prev["plan"]["samples"]==identity["plan"]["samples"] and
            prev["annotation"]==identity["annotation"] and
            prev["plan"]["revision"]==identity["plan"]["revision"]):
            saved = json.loads((old/"selection/manifest.json").read_text())
            hashes = {s["id"]:s["image_sha256"] for s in saved["samples"]}
            for s in samples:
                i = s["id"]
                inv = old/"inversions"/i
                if hashes.get(i)!=s["image_sha256"] or not (inv/"info.json").exists():
                    continue
                sha = json.loads((inv/"info.json").read_text())["sha256"]
                if not (inv/"trajectory.pt").exists() or ap.file_hash(inv/"trajectory.pt")!=sha:
                    continue
                shutil.copytree(inv,out/"inversions"/i,dirs_exist_ok=True)
                for m in ("p2p","soft_adaptive","keep_edit_mass","corr25"):
                    path = old/"runs"/i/m
                    if not (path/"run.json").exists():
                        continue
                    run = json.loads((path/"run.json").read_text())
                    if (run["initial"]==sha and run["method"]==m and len(run["logs"])==30
                        and all((path/k).exists() and ap.file_hash(path/k)==h for k,h in run["checksums"].items())):
                        shutil.copytree(path,out/"runs"/i/m,dirs_exist_ok=True)
                        count += 1
    print("Verified prior results copied:",count)
    ap.save_json(note,dict(imported=count))


def lock(frame,out):
    if len(frame)!=832 or frame.id.nunique()!=64 or set(frame.method)!=set(DESIGN):
        raise ValueError("Incomplete matrix")
    def gains(df):
        a = df.pivot(index="id",columns="method",values="clip_edit")
        b = df.pivot(index="id",columns="method",values="lpips_bg")
        if not np.isfinite(a.values).all() or not np.isfinite(b.values).all():
            raise ValueError("Nonfinite or missing primary scores")
        return 100*(a.mean()/a.p2p.mean()-1),100*(1-b.mean()/b.p2p.mean())
    clip,bg = gains(frame)
    subclip,subbg = gains(frame[~frame.prior_probe])
    rows=[]
    for m,(keep,weight,*_) in DESIGN.items():
        if weight==0:
            continue
        passed = clip[m]>=-1 and bg[m]>=30
        stable = passed and subclip[m]>=-1 and subbg[m]>=30
        # Distance to the two predeclared targets, in units of each tolerance.
        gap = max(0,-1-clip[m])+max(0,30-bg[m])/30
        rows.append(dict(method=m,keep=keep,strength=weight,clip_pct=clip[m],bg_gain_pct=bg[m],
                         outside_clip_pct=subclip[m],outside_bg_gain_pct=subbg[m],
                         status="confirmed_screen" if stable else "all_only" if passed else "exploratory",
                         tier=0 if stable else 1 if passed else 2,gap=gap))
    rank = pd.DataFrame(rows).sort_values(["tier","gap","bg_gain_pct","clip_pct","method"],
                                         ascending=[True,True,False,False,True])
    chosen=list(rank.method[:2])
    for row in rank.iloc[2:].itertuples():
        if len(chosen)==4 or row.tier>0:
            break
        if all(abs(row.bg_gain_pct-bg[m])>=3 or abs(row.clip_pct-clip[m])>=.25 for m in chosen):
            chosen.append(row.method)
    rank["selected"]=rank.method.isin(chosen)
    rank.to_csv(out/"ranking.csv",index=False)
    ap.save_json(out/"finalists.json",dict(methods=chosen,controls=["p2p","soft_adaptive"],
                 screening_ids=sorted(frame.id.unique().tolist()),candidates=json.loads(
                 rank[rank.selected].to_json(orient="records")),settings={m:DESIGN[m] for m in chosen}))
    print(rank.to_string(index=False),flush=True)
    print("Locked candidates:",chosen)
