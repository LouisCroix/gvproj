"""Worker for run_pilot.py. Generation and scoring are independently resumable."""
import gc
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from transformers import CLIPTokenizer

import adaptive_p2p as ap
import evaluate_adaptive_p2p as ev
from pilot_controller import MAPPER, METHODS, REPLAY, PilotController, offset_mapper


def select(samples, tokenizer):
    groups = {}
    for s in samples:
        if s["split"] != "test":
            continue
        case = ap.EditCase(**s["case"])
        mapper, _, src, tgt = ap.alignment(case, tokenizer)
        fixed = offset_mapper(case, tokenizer, mapper, src, tgt)
        eos_a = len(tokenizer.encode(case.source_prompt))-1
        eos_b = len(tokenizer.encode(case.target_prompt))-1
        if not torch.allclose(fixed.sum(1), torch.ones_like(fixed[:, 0])) or fixed[eos_a, eos_b] != 1:
            raise ValueError(f"Mapper invariant failed on {s['id']}")
        changed = not torch.equal(fixed, mapper)
        groups.setdefault(s["category"], {True: [], False: []})[changed].append(
            dict(s, unequal=changed))
    core, extra = [], []
    for cat, buckets in groups.items():
        if len(buckets[True]) < 2 or not buckets[False]:
            raise ValueError(f"Expected two unequal and one equal mapping in category {cat}")
        core.extend(buckets[True][:2] + buckets[False][:1])
        extra.extend(buckets[True][2:])
    return [dict(s, cohort="core") for s in core] + [dict(s, cohort="extra") for s in extra]


def schedule(samples):
    core = [s for s in samples if s["cohort"] == "core"]
    # Complete mapper pairs first, then finish each ablation across all categories.
    for method in MAPPER:
        for s in samples:
            yield s, method
    for method in METHODS:
        if method not in MAPPER:
            for s in core:
                yield s, method


def matched(curve, total):
    """Scale a recorded trajectory to the adaptive sum, saturating at one."""
    x = np.array(curve, dtype=float)
    if not 0 <= total <= np.count_nonzero(x):
        raise ValueError("Infeasible replay mass")
    lo, hi = 0., 1.
    while np.minimum(x*hi, 1).sum() < total:
        hi *= 2
    for _ in range(48):
        mid = (lo + hi)/2
        if np.minimum(x*mid, 1).sum() < total:
            lo = mid
        else:
            hi = mid
    return np.minimum(x*hi, 1).tolist()


def replay_curve(sample, method, samples, folder):
    def curve(s, m="soft_adaptive"):
        return [r["alpha_edited"] for r in ev.read_json(folder/s["id"]/m/"run.json")["logs"]]
    if method not in REPLAY:
        return None
    group = [s for s in samples if s["cohort"] == "core" and s["category"] == sample["category"]]
    if method == "shuffle":
        return curve(group[(group.index(sample)+1) % len(group)])
    if method == "category_mean":
        return np.mean([curve(s) for s in group], axis=0).tolist()
    return matched(curve(sample, method.removesuffix("_matched")), sum(curve(sample)))


def valid(path):
    if not (path/"run.json").exists():
        return False
    record = ev.read_json(path/"run.json")
    return all((path/name).is_file() and ap.file_hash(path/name) == sha
               for name, sha in record["checksums"].items())


@torch.inference_mode()
def generate(editor, cfg, s, method, path, replay, initials):
    case = ap.EditCase(**s["case"])
    if method == "inverse75":
        cfg = replace(cfg, inverse_guidance_scale=7.5)
    key = (s["id"], cfg.inverse_guidance_scale)
    if key not in initials:
        initials[key] = editor.prepare_initial(case, cfg)
    latent, cached = initials[key]
    mapper, changed, src, tgt = ap.alignment(case, editor.pipe.tokenizer)
    if method.endswith("_offset"):
        mapper = offset_mapper(case, editor.pipe.tokenizer, mapper, src, tgt)
    sem = editor.semantic_distance(case, changed)
    ctrl = PilotController(mapper.to(editor.device), tgt, cfg, method, sem, replay)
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
                  inversion_seconds=cached["inversion_seconds"], initial=ap.digest(cached["identity"]),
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
PAIRS = {
    "soft_fixed": "p2p", "soft_adaptive": "soft_fixed", "constant": "p2p",
    "plateau": "p2p", "fixed_norm": "soft_fixed", "p2p_norm": "p2p",
    "p2p_offset": "p2p", "adaptive_offset": "soft_adaptive", "spatial_norm": "adaptive_norm",
    "keep_edit_mass": "adaptive_norm",
}
EXTRA = [("soft_fixed", "constant"), ("soft_adaptive", "p2p"), ("adaptive_norm", "fixed_norm"),
         ("spatial", "global_pull"), ("spatial_norm", "spatial"), ("reverse", "text")]


def contrasts(frame):
    metrics = [*ev.METRICS, "clip_direction", "lpips_recon_edit", "lpips_recon"]
    comparisons = [(m, PAIRS.get(m, "soft_adaptive")) for m in METHODS if m != "p2p"] + EXTRA
    for method, ref in comparisons + [("norm_interaction", "difference_of_differences")]:
        subset = frame[frame.unequal] if method.endswith("_offset") else frame[frame.cohort == "core"]
        cols = ["adaptive_norm", "soft_adaptive", "fixed_norm", "soft_fixed"] if method == "norm_interaction" else [method, ref]
        for metric in metrics:
            if not subset[metric].notna().any():
                continue
            wide = subset.pivot(index=["category", "id"], columns="method", values=metric)
            x = wide.reindex(columns=cols).dropna()
            if x.empty:
                continue
            d = x.iloc[:, 0]-x.iloc[:, 1]
            if len(cols) == 4:
                d -= x.iloc[:, 2]-x.iloc[:, 3]
            rng = np.random.default_rng(2026)
            draws = sum(rng.choice(g.values, (2000, len(g))).sum(1)
                        for _, g in d.groupby(level=0))/len(d)
            lo, hi = np.quantile(draws, [.025, .975])
            yield dict(method=method, reference=ref, metric=metric, n=len(d), delta=d.mean(),
                       category_equal=d.groupby(level=0).mean().mean(), low=lo, high=hi,
                       relative_bg=d.mean()/x.iloc[:, 1].mean() if metric == "lpips_bg"
                       and len(cols)==2 and x.iloc[:, 1].mean() else None)


def report(out, jobs, records):
    rows = []
    pending = []
    for s, m in jobs:
        key = (s["id"], m)
        entry = records.get(key)
        if not entry or len(entry["scores"]) < len(FAMILIES):
            pending.append(list(key))
        if not entry:
            continue
        logs = entry["logs"]
        row = dict(id=s["id"], category=s["category"], cohort=s["cohort"], unequal=s["unequal"],
                   method=m, seconds=entry["seconds"], semantic=logs[0]["semantic_distance"],
                   js=np.mean([r["attention_js"] for r in logs]),
                   alpha_sum=sum(r["alpha_edited"] for r in logs),
                   clipped=sum(r.get("clipped", False) for r in logs[:12])/12 if "clipped" in logs[0] else None)
        for metric in (*ev.METRICS, "clip_direction", "lpips_recon_edit", "lpips_recon"):
            row[metric] = None
        for values in entry["scores"].values():
            row.update(values)
        rows.append(row)
    status = dict(planned=len(jobs), generated=len(rows), scored=len(jobs)-len(pending), pending=pending)
    ap.save_json(out/"coverage.json", status)
    print({k:v for k,v in status.items() if k != "pending"}, flush=True)
    if rows:
        frame = pd.DataFrame(rows)
        frame.to_csv(out/"raw_metrics.csv", index=False)
        core = frame[frame.cohort=="core"]
        if len(core):
            core.groupby("method").mean(numeric_only=True).to_csv(out/"summary.csv")
            core.groupby(["category","method"]).mean(numeric_only=True).to_csv(out/"categories.csv")
        if any(v["scores"] for v in records.values()):
            paired = pd.DataFrame(contrasts(frame))
            if not paired.empty:
                paired.to_csv(out/"paired.csv", index=False)
                wide = paired.pivot(index=["method","reference"], columns="metric", values="delta")
                if not pending and {"clip_edit","lpips_bg"} <= set(wide.columns):
                    bg = paired[paired.metric=="lpips_bg"].set_index(["method","reference"])
                    wide = wide.join(bg[["relative_bg","n"]]).dropna(subset=["relative_bg","clip_edit"])
                    wide["passes_screen"] = (wide.clip_edit > 0) & (wide.relative_bg <= .05)
                    wide.to_csv(out/"screen.csv")
    return not pending


def blind(out, samples, records):
    keys, forms = [], []
    folder = out/"blind"
    folder.mkdir(exist_ok=True)
    for s in samples:
        for m in METHODS:
            if m == "p2p":
                continue
            pair = [m, PAIRS.get(m, "soft_adaptive")]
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
    samples = select(manifest["samples"], tokenizer)
    jobs = list(schedule(samples))
    plan = dict(samples=[{k:s[k] for k in ("id","category","cohort","unequal")} for s in samples],
                methods=list(METHODS), edits=len(jobs), tau=.4, steps=30, revision=manifest["tokenizer"]["revision"])
    print("Pilot:", len(samples), "images,", len(METHODS), "methods,", len(jobs), "edits")
    if prepare_only:
        ap.save_json(out/"plan.json", plan)
        return 0
    cfg = ap.EditConfig(output_dir=str(out), tau=.4, model_revision=plan["revision"])
    identity = dict(plan=plan, protocol=ev.metric_protocol(), annotation=manifest["annotation_sha256"],
                    files={f:ap.file_hash(ap.ROOT/f) for f in ("adaptive_p2p.py","pilot_controller.py",
                           "pilot_study.py","prompt-to-prompt/seq_aligner.py")})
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
    reserve = min(1500, max(0, deadline-time.monotonic())*.28)
    editor = None
    for i,(s,m) in enumerate(missing):
        if deadline-time.monotonic() < reserve+60:
            break
        if editor is None:
            editor = ap.Editor(cfg)
        print(f"Edit {i+1}/{len(missing)}", s["id"], m)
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
    if deadline-time.monotonic() > 25:
        blind(out, samples, records)
    return 0 if report(out, jobs, records) else 124


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), bool(int(sys.argv[4]))))

