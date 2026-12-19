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
from pilot_controller import offset_mapper
from release import Controller, MAIN, OFFSET, PROBES, METHODS, inversion

def select(manifest, tokenizer):
    prior = ev.read_json(ap.ROOT/"prior.json")
    if manifest["annotation_sha256"] != prior["annotation"]:
        raise ValueError("Expected the same PIE-Bench annotation file as in the first pilot")
    bycat = defaultdict(list)
    for s in manifest["samples"]:
        if s["split"] != "test":
            continue
        case = ap.EditCase(**s["case"])
        mapper, _, src, tgt = ap.alignment(case, tokenizer)
        fixed = offset_mapper(case, tokenizer, mapper, src, tgt)
        changed = not torch.equal(fixed, mapper)
        if changed != (s["id"] in prior["mapper"]):
            raise ValueError("Tokenization changed for " + s["id"])
        bycat[s["category"]].append(dict(s, unequal=changed, probe=False, donor=None,
                                        cohort="pilot" if s["id"] in prior["pilot"] else "remaining"))
    for cat, n in {"1":5,"5":4,"6":4,"7":3}.items():
        group = [s for s in bycat[cat] if s["cohort"]=="remaining"][:n]
        if len(group) != n:
            raise ValueError("Insufficient probe samples")
        for i, s in enumerate(group):
            s.update(probe=True, donor=group[(i+1)%len(group)]["id"])
    ordered = sorted((s for g in bycat.values() for s in g), key=lambda s:(s["order"],s["category"]))
    if len(ordered)!=147 or sum(s["cohort"]=="remaining" for s in ordered)!=129:
        raise ValueError("Unexpected test split")
    return ordered


def schedule(samples):
    for s in samples:
        for m in MAIN:
            yield s,m
    for s in samples:
        if s["unequal"]:
            for m in OFFSET:
                yield s,m
    for m in PROBES:
        for s in samples:
            if s["probe"]:
                yield s,m


def replay_curve(s, method, samples, runs):
    if method != "shuffled":
        return None
    donor = ev.read_json(runs/s["donor"]/"release"/"run.json")
    return [log["alpha_edited"] for log in donor["logs"]]

def valid(path):
    if not (path/"run.json").exists():
        return False
    record = ev.read_json(path/"run.json")
    return all((path/name).is_file() and ap.file_hash(path/name) == sha
               for name, sha in record["checksums"].items())


@torch.inference_mode()
def generate(editor, cfg, s, method, path, replay, initials):
    case = ap.EditCase(**s["case"])
    if s["id"] not in initials:
        initials[s["id"]] = inversion(editor, case, cfg, s["id"])
    states, cached = initials[s["id"]]
    latent = states[:1]
    mapper, changed, src, tgt = ap.alignment(case, editor.pipe.tokenizer)
    if method.endswith("_offset"):
        mapper = offset_mapper(case, editor.pipe.tokenizer, mapper, src, tgt)
    sem = editor.semantic_distance(case, changed)
    ctrl = Controller(mapper.to(editor.device), tgt, cfg, method, sem, replay, states[1:])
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
    source = rgb(s["case"]["source_image"])
    edit = rgb(path/"edit.png")
    mask = ev.decode_mask(s["mask"])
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

PAIRS = {"plateau":"p2p", "release":"plateau", "release_offset":"release",
         "plateau_offset":"plateau", "gain":"plateau", "mass12":"plateau",
         "shuffled":"release", "release_corrected":"release", "plateau_corrected":"plateau",
         "soft_adaptive":"p2p", "keep_edit_mass":"soft_adaptive","weak_spatial":"soft_adaptive"}
MAIN_PAIRS = [("plateau","p2p"),("release","plateau"),("release","p2p")]
METRICS = [*ev.METRICS, "clip_direction", "lpips_recon_edit", "lpips_recon"]


def groups(frame):
    yield "remaining", frame[(frame.cohort=="remaining") & frame.method.isin(MAIN)], MAIN_PAIRS
    yield "all", frame[frame.method.isin(MAIN)], MAIN_PAIRS
    yield "mapper", frame[frame.unequal & frame.method.isin((*MAIN,*OFFSET))], [
        ("plateau_offset","plateau"),("release_offset","release"),("release_offset","plateau_offset"),
        ("mapper_interaction","difference_of_differences")]
    yield "probe", frame[frame.probe], [(m, PAIRS[m]) for m in PROBES] + [
        ("release","shuffled"),("release","gain"),("release","soft_adaptive"),("release","mass12"),
        ("release_corrected","plateau_corrected"),("correction_interaction","difference_of_differences")]


def contrasts(group, subset, pairs):
    if subset.empty:
        return
    for metric in METRICS:
        if not subset[metric].notna().any():
            continue
        wide = subset.pivot(index=["category","id"],columns="method",values=metric)
        for method, ref in pairs:
            if method.endswith("_interaction"):
                suffix = "_offset" if group=="mapper" else "_corrected"
                cols = ["release"+suffix, "release", "plateau"+suffix, "plateau"]
            else:
                cols = [method,ref]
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
        row = dict(id=s["id"],category=s["category"],cohort=s["cohort"],probe=s["probe"],unequal=s["unequal"],
                   method=m,seconds=entry["seconds"],initial=entry["initial"],semantic=logs[0]["semantic_distance"],
                   js=np.mean([l["attention_js"] for l in logs]),alpha_sum=sum(l["alpha_edited"] for l in logs),
                   active_steps=sum(l["alpha_edited"]>0 for l in logs), donor=s["donor"] if m=="shuffled" else None)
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
    return not pending



def blind(out, samples, records):
    keys, forms = [], []
    folder = out/"blind"
    folder.mkdir(exist_ok=True)
    for s in samples:
        for m in METHODS:
            if m == "p2p":
                continue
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
    plan = dict(samples=[{k:s[k] for k in ("id","category","cohort","unequal","probe","donor")} for s in samples],
                methods=list(METHODS), edits=len(jobs), tau=.4, steps=30, revision=manifest["tokenizer"]["revision"])
    print("Further-1:", len(samples), "images,", len(METHODS), "methods,", len(jobs), "edits")
    if prepare_only:
        if (out/"protocol.json").exists():
            raise ValueError("Use a separate directory for preflight")
        ap.save_json(out/"plan.json", plan)
        return 0
    cfg = ap.EditConfig(output_dir=str(out), tau=.4, model_revision=plan["revision"])
    files = ("adaptive_p2p.py","pilot_controller.py","study.py","release.py",
             "aligner/seq_aligner.py","prior.json")
    identity = {"further-1":1, "plan":plan, "protocol":ev.metric_protocol(),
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
    reserve = min(1950, max(0, deadline-time.monotonic())*.32)
    editor = None
    for i,(s,m) in enumerate(missing):
        if deadline-time.monotonic() < reserve+60:
            break
        if editor is None:
            editor = ap.Editor(cfg)
        if i%10 == 0:
            print(f"Edit {i+1}/{len(missing)}", s["id"], m, "minutes left", round((deadline-time.monotonic())/60,1))
        path = runs/s["id"]/m
        replay = replay_curve(s, m, samples, runs)
        generate(editor, cfg, s, m, path, replay, initials)
        records[s["id"],m] = ev.read_json(path/"run.json")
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
    complete = report(out, jobs, records)
    if complete and deadline-time.monotonic() > 60:
        blind(out, [s for s in samples if s["probe"] or s["unequal"]], records)
    return 0 if complete else 124


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), bool(int(sys.argv[4]))))

