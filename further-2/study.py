"""Worker for run.py. Generation and scoring are independently resumable."""
import gc
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from transformers import CLIPTokenizer

import adaptive_p2p as ap
import evaluate_adaptive_p2p as ev
from trajectory import Controller, METHODS, DESIGN, inversion

QUOTAS = {"1":24, "5":16, "6":18, "7":6}
SEED = 20261217


def select(manifest, tokenizer):
    prior = ev.read_json(ap.ROOT/"prior.json")
    if manifest["annotation_sha256"] != prior["annotation"]:
        raise ValueError("Use the original PIE-Bench mapping_file.json")
    buckets = defaultdict(list)
    for s in manifest["samples"]:
        if s["split"] == "test":
            buckets[s["category"]].append(s)
    chosen = []
    for cat,n in QUOTAS.items():
        pool = sorted(buckets[cat], key=lambda x:x["id"])
        if len(pool)<n:
            raise ValueError(f"Insufficient test cases in category {cat}")
        random.Random(f"further-2:{SEED}:{cat}").shuffle(pool)
        for j,s in enumerate(pool[:n]):
            seen = s["id"] in prior["probe"] or s["id"] in prior["pilot"]
            chosen.append(dict(s, prior_probe=seen, unequal=s["id"] in prior["mapper"],
                               position=(j+.5)/n))
    if len({s["image_sha256"] for s in chosen})!=sum(QUOTAS.values()):
        raise ValueError("Duplicate source image")
    return sorted(chosen,key=lambda x:(x["position"],x["category"]))


def schedule(samples):
    for s in samples:
        for m in METHODS:
            yield s,m


def valid(path):
    if not (path/"run.json").exists():
        return False
    record = ev.read_json(path/"run.json")
    return all((path/name).is_file() and ap.file_hash(path/name) == sha
               for name, sha in record["checksums"].items())


@torch.inference_mode()
def generate(editor, cfg, s, method, path, initials):
    case = ap.EditCase(**s["case"])
    if s["id"] not in initials:
        initials[s["id"]] = inversion(editor, case, cfg, s["id"])
    states, cached = initials[s["id"]]
    latent = states[:1]
    mapper, changed, _, tgt = ap.alignment(case, editor.pipe.tokenizer)
    sem = editor.semantic_distance(case, changed)
    ctrl = Controller(mapper.to(editor.device), tgt, cfg, method, sem, states[1:].to(editor.device) if DESIGN[method][1] else None)
    ap.sync(editor.device)
    start = time.monotonic()
    images = editor.sample(latent, [case.source_prompt, case.target_prompt], cfg, ctrl)
    ap.sync(editor.device)
    elapsed = time.monotonic() - start
    path.mkdir(parents=True, exist_ok=True)
    images[1].save(path/"edit.png")
    images[0].save(path/"source.png")
    files = ["edit.png", "source.png"]
    if ctrl.mask_steps:
        heat = (ctrl.mask_sum/ctrl.mask_steps).squeeze().cpu().numpy()
        Image.fromarray((heat*255).round().astype("uint8")).save(path/"mask.png")
        files.append("mask.png")
    record = dict(method=method, scores={}, logs=ctrl.logs, seconds=elapsed, inverse_cfg=cfg.inverse_guidance_scale,
                  inversion_seconds=cached["seconds"], initial=cached["sha256"],
                  checksums={f: ap.file_hash(path/f) for f in files})
    ap.save_json(path/"run.json", record)


def rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def score(adapter, s, path, family, cache):
    if cache.get("last_id") != s["id"]:
        cache.update(last_id=s["id"],source=rgb(s["case"]["source_image"]),mask=ev.decode_mask(s["mask"]))
    source = cache["source"]
    edit = rgb(path/"edit.png")
    mask = cache["mask"]
    a, b = s["case"]["source_prompt"], s["case"]["target_prompt"]
    calc = adapter.calculate
    values = calc(source, edit, b, mask)
    if family == "clip":
        if s["id"] not in cache:
            cache[s["id"]] = (calc(source, source, b, mask)["clip_edit"]
                               - calc(source, source, a, mask)["clip_edit"])
        values["clip_direction"] = values["clip_edit"] - calc(source, edit, a, mask)["clip_edit"] - cache[s["id"]]
    if family == "lpips":
        rec = rgb(path/"source.png")
        values["lpips_recon"] = calc(source, rec, b, mask)["lpips_bg"]
        values["lpips_recon_edit"] = calc(rec, edit, b, mask)["lpips_bg"]
    if any(values.get(metric) is None for metric in {
            "clip": ("clip_edit", "clip_whole", "clip_direction"),
            "lpips": ("lpips_bg", "lpips_recon", "lpips_recon_edit"),
            "structure": ("structure_distance",), "pixels": ("mse_bg", "ssim_bg")
    }[family]):
        raise ValueError(f"Missing {family} metric for {path}")
    if family == "pixels" and (path/"mask.png").exists():
        heat = np.array(rgb(path/"mask.png").resize((512, 512)))[:, :, 0]/255
        pred, truth = heat >= .5, ev.decode_mask(s["mask"], boundary=False).astype(bool)
        values["iou"] = (pred & truth).sum() / (pred | truth).sum()
        values["inside_mass"] = heat[truth].sum()/max(heat.sum(), 1e-9)
        values["leakage"] = 1-values["inside_mass"]
    return ev.finite_json(values)


FAMILIES = ("clip", "lpips", "structure", "pixels")


BASE = "soft_adaptive"
PAIRS = {m:BASE for m in METHODS if m!="p2p"}
PAIRS.update(soft_adaptive="p2p", keep_corr50="corr50", keep_spatial_late="spatial_late")
EXTRA = [("keep_corr50","keep_edit_mass"), ("keep_spatial_late","keep_edit_mass"),
         ("spatial","corr100"), ("late","corr100"), ("spatial_late","spatial"),
         ("spatial_late","late"), ("spatial_late","corr100"),
         ("keep_spatial_late","keep_corr50"), ("keep_spatial_late","corr50")]
INTERACTIONS = {
    "partial_interaction": ["keep_corr50","corr50","keep_edit_mass",BASE],
    "spatiotemporal_interaction": ["keep_spatial_late","spatial_late","keep_edit_mass",BASE],
    "gate_interaction": ["spatial_late","late","spatial","corr100"],
}
COMPARISONS = list(dict.fromkeys([*PAIRS.items(), *EXTRA,
                *((m,"p2p") for m in METHODS if m!="p2p"),
                ("keep_corr50", BASE), ("keep_spatial_late", BASE),
                *((m,"difference_of_differences") for m in INTERACTIONS)]))
METRICS = [*ev.METRICS, "clip_direction", "lpips_recon_edit", "lpips_recon"]


def groups(frame):
    yield "all", frame, COMPARISONS
    yield "outside_probes", frame[~frame.prior_probe], COMPARISONS


def granular(frame):
    wide = frame.pivot(index=["category","id"],columns="method",values=["clip_edit","lpips_bg"])
    output = []
    for method,ref in COMPARISONS:
        cols = INTERACTIONS.get(method,[method,ref])
        def diff(metric):
            x = wide[metric].reindex(columns=cols)
            z = x[cols[0]]-x[cols[1]]
            return z if len(cols)==2 else z-x[cols[2]]+x[cols[3]]
        part = pd.DataFrame({"clip_edit":diff("clip_edit"),"lpips_bg":diff("lpips_bg")}).dropna()
        part["both_better"] = (part.clip_edit>0)&(part.lpips_bg<0)
        output.append(part.reset_index().assign(method=method,reference=ref))
    return pd.concat(output,ignore_index=True)


def contrasts(group, subset, pairs):
    if subset.empty:
        return
    for metric in METRICS:
        if not subset[metric].notna().any():
            continue
        wide = subset.pivot(index=["category","id"],columns="method",values=metric)
        for method, ref in pairs:
            cols = INTERACTIONS.get(method,[method,ref])
            x = wide.reindex(columns=cols).dropna()
            if x.empty:
                continue
            d = x.iloc[:,0]-x.iloc[:,1]
            if len(cols)==4:
                d -= x.iloc[:,2]-x.iloc[:,3]
            rng = np.random.default_rng(2026)
            draws = sum(rng.choice(g.values,(2000,len(g))).sum(1)
                        for _,g in d.groupby(level=0))/len(d)
            lo,hi = np.quantile(draws,[.025,.975])
            sign = -1 if metric in ("structure_distance","lpips_bg","mse_bg","lpips_recon","lpips_recon_edit") else 1
            ordered = (d*sign).sort_values(ascending=False)
            yield dict(group=group,method=method,reference=ref,metric=metric,n=len(d),delta=d.mean(),
                       median=d.median(),wins=int((ordered>0).sum()),ties=int((ordered==0).sum()),
                       low=lo,high=hi,category_equal=d.groupby(level=0).mean().mean(),
                       best_id=ordered.index[0][1],worst_id=ordered.index[-1][1],
                       drop_best_two=ordered.iloc[2:].mean()*sign if len(d)>2 else None,
                       relative_bg=d.mean()/x.iloc[:,1].mean() if metric=="lpips_bg"
                       and len(cols)==2 and x.iloc[:,1].mean() else None)


def report(out,jobs,records):
    pending = [[s["id"],m] for s,m in jobs if (s["id"],m) not in records or
               not set(FAMILIES).issubset(records[s["id"],m]["scores"])]
    status = dict(planned=len(jobs),generated=len(records),scored=len(jobs)-len(pending),pending=pending)
    ap.save_json(out/"coverage.json",status)
    print({k:v for k,v in status.items() if k!="pending"},flush=True)
    rows = []
    for s,m in jobs:
        entry = records.get((s["id"],m))
        if not entry:
            continue
        logs = entry["logs"]
        row = dict(id=s["id"],category=s["category"],prior_probe=s["prior_probe"],unequal=s["unequal"],
                   method=m,seconds=entry["seconds"],initial=entry["initial"],semantic=logs[0]["semantic_distance"],
                   js=np.mean([l["attention_js"] for l in logs]),alpha_sum=sum(l["alpha_edited"] for l in logs),
                   active_steps=sum(l["alpha_edited"]>0 for l in logs), gate_mean=np.mean([l["gate_mean"] for l in logs]),
                   applied_rms=np.mean([l["applied_rms"] for l in logs]),
                   mask_skips=sum(l.get("mask_skipped",False) for l in logs))
        row.update(dict.fromkeys(METRICS))
        for values in entry["scores"].values():
            row.update(values)
        rows.append(row)
    if not rows:
        return False
    frame = pd.DataFrame(rows)
    frame[METRICS] = frame[METRICS].apply(pd.to_numeric)
    if frame.groupby("id").initial.nunique().max()>1:
        raise ValueError("Inconsistent initial latents")
    frame.to_csv(out/"raw_metrics.csv",index=False)
    summaries, categories, paired = [],[],[]
    for group,subset,pairs in groups(frame):
        if subset.empty:
            continue
        for keys,dest in [(["method"],summaries),(["category","method"],categories)]:
            g = subset.groupby(keys)
            table = g[METRICS+["seconds","alpha_sum"]].mean()
            table["n"] = g.size()
            dest.append(table.reset_index().assign(group=group))
        paired.extend(contrasts(group,subset,pairs))
    pd.concat(summaries).to_csv(out/"summary.csv",index=False)
    pd.concat(categories).to_csv(out/"categories.csv",index=False)
    if paired:
        pairs = pd.DataFrame(paired)
        pairs.to_csv(out/"paired.csv",index=False)
        if not pending:
            index = ["group","method","reference"]
            bg = pairs[pairs.metric=="lpips_bg"].set_index(index)
            screen = pairs.pivot(index=index,columns="metric",values="delta").join(bg[["relative_bg","n"]])
            screen = screen.dropna(subset=["relative_bg","clip_edit"])
            screen["passes_screen"] = (screen.clip_edit>0) & (screen.relative_bg<=.05)
            screen.to_csv(out/"screen.csv")
            individual = granular(frame)
            individual.to_csv(out/"case_deltas.csv", index=False)
            individual.groupby(["category","method","reference"]).agg(
                n=("id","size"),clip_edit=("clip_edit","mean"),lpips_bg=("lpips_bg","mean"),
                both_better=("both_better","sum")).to_csv(out/"category_deltas.csv")
    return not pending



def blind(out, samples, records, deadline):
    keys, forms = [], []
    folder = out/"blind"
    folder.mkdir(exist_ok=True)
    for s in samples:
        if time.monotonic()+25>=deadline:
            break
        for m in ("corr50","spatial_late","keep_edit_mass","keep_corr50","keep_spatial_late"):
            pair = [m, PAIRS[m]]
            if any((s["id"], name) not in records for name in pair):
                continue
            code = ap.digest([s["id"], m])[:12]
            random.Random(code).shuffle(pair)
            keys.append(dict(code=code, A=pair[0], B=pair[1]))
            forms.append(dict(code=code, target=s["case"]["target_prompt"], semantic="", background="", artifacts=""))
            if not (folder/f"{code}.jpg").exists():
                canvas = Image.new("RGB", (1536,512))
                canvas.paste(rgb(s["case"]["source_image"]))
                for i, name in enumerate(pair, 1):
                    canvas.paste(rgb(out/"runs"/s["id"]/name/"edit.png"), (i*512, 0))
                canvas.save(folder/f"{code}.jpg", quality=95)
    if keys:
        pd.DataFrame(keys).to_csv(out/"blind_key.csv", index=False)
        form = folder/"scores.csv"
        table = pd.DataFrame(forms).sort_values("code")
        if form.exists():
            old = pd.read_csv(form, dtype=str, keep_default_na=False)
            table = pd.concat([old, table]).drop_duplicates("code")
        table.to_csv(form, index=False)


def run(data, out, deadline, prepare_only):
    tokenizer = CLIPTokenizer.from_pretrained(ap.ROOT/"tests/fixtures/tokenizer", local_files_only=True)
    manifest = ev.prepare_dataset(data, out/"selection", ev.DatasetConfig(sampling="all", test_per_category=None), tokenizer)
    samples = select(manifest, tokenizer)
    jobs = list(schedule(samples))
    plan = dict(samples=[{k:s[k] for k in ("id","category","prior_probe","unequal")} for s in samples],
                methods=list(METHODS), design=DESIGN, seed=SEED, quotas=QUOTAS, edits=len(jobs), tau=.4, steps=30, revision=manifest["tokenizer"]["revision"])
    print("Further-2:", len(samples), "images,", len(METHODS), "methods,", len(jobs), "edits")
    if prepare_only:
        if (out/"protocol.json").exists():
            raise ValueError("Use a separate directory for preflight")
        ap.save_json(out/"plan.json", plan)
        return 0
    cfg = ap.EditConfig(output_dir=str(out), tau=.4, model_revision=plan["revision"])
    files = ("adaptive_p2p.py","study.py","trajectory.py",
             "aligner/seq_aligner.py","prior.json")
    identity = {"further-2":1, "plan":plan, "protocol":ev.metric_protocol(),
                "annotation":manifest["annotation_sha256"], "files":{f:ap.file_hash(ap.ROOT/f) for f in files}}
    frozen = out/"protocol.json"
    if frozen.exists() and ap.digest(ev.read_json(frozen)) != ap.digest(identity):
        raise ValueError("Code, dataset or runtime changed. Choose another output directory.")
    ap.save_json(frozen, identity)
    ap.save_json(out/"plan.json", plan)
    runs = out/"runs"
    records, initials = {}, {}
    missing = []
    for s, m in jobs:
        path = runs/s["id"]/m
        if valid(path):
            records[s["id"],m] = ev.read_json(path/"run.json")
        else:
            missing.append((s,m))
    reserve = min(2100, max(0,deadline-time.monotonic())*.28)
    editor = None
    for i,(s,m) in enumerate(missing):
        if deadline-time.monotonic() < reserve+60:
            break
        if editor is None:
            editor = ap.Editor(cfg)
        if i%10 == 0:
            print(f"Edit {i+1}/{len(missing)}", s["id"], m, "minutes left", round((deadline-time.monotonic())/60,1))
        path = runs/s["id"]/m
        generate(editor, cfg, s, m, path, initials)
        records[s["id"],m] = ev.read_json(path/"run.json")
        if (i+1)%12 == 0:
            ap.save_json(out/"progress.json",dict(generated=len(records),planned=len(jobs),last=s["id"]))
    del editor
    gc.collect()
    torch.cuda.empty_cache()
    report(out, jobs, records)
    for family in FAMILIES:
        pending = [k for k,v in records.items() if family not in v["scores"]]
        if not pending or deadline-time.monotonic() < 45:
            continue
        print(f"Scoring {family}: {len(pending)}")
        adapter, cache = ev.OfficialMetricAdapter(family, cfg.device), {}
        lookup = {s["id"]:s for s in samples}
        for k in pending:
            if deadline-time.monotonic() < 30:
                break
            path = runs/k[0]/k[1]
            records[k]["scores"][family] = score(adapter, lookup[k[0]], path, family, cache)
            ap.save_json(path/"run.json", records[k])
        del adapter
        gc.collect()
        torch.cuda.empty_cache()
        report(out, jobs, records)
    complete = all(set(FAMILIES).issubset(v["scores"]) for v in records.values()) and len(records)==len(jobs)
    if complete and deadline-time.monotonic() > 60:
        blind(out, samples, records, deadline)
    return 0 if complete else 124


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), bool(int(sys.argv[4]))))

