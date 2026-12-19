"""Read only exact records from frozen earlier experiments."""
import json
import shutil
import adaptive_p2p as ap


def reuse(out, identity, samples, roots=None):
    prior=json.loads((ap.ROOT/"prior.json").read_text())
    note=out/"reuse.json"
    if note.exists():
        return
    counts={}
    for n in ("4",):
        key="p2p_further_"+n
        src=roots[n] if roots else out.parent/key
        if (src/key/"protocol.json").exists():
            src=src/key
        protocol=src/"protocol.json"
        counts[key]=0
        if not protocol.exists() or ap.file_hash(protocol)!=prior["protocols"][n]:
            print("No matching protocol:",src)
            continue
        prev=json.loads(protocol.read_text())
        if (any(prev["files"][f]!=identity["files"][f] for f in ("adaptive_p2p.py","aligner/seq_aligner.py"))
            or prev["protocol"]!=identity["protocol"] or prev["annotation"]!=identity["annotation"]
            or any(prev["plan"][k]!=identity["plan"][k] for k in ("revision","tau","steps"))):
            print("Environment or configuration changed:",src)
            continue
        print("Importing Further-4 results from",src,flush=True)
        for idx,sample in enumerate(samples):
            i=sample["id"]
            if idx%10==0:
                print("Checking cached image",idx+1,"of",len(samples),flush=True)
            inv=src/"inversions"/i
            try:
                meta=json.loads((inv/"info.json").read_text())
                sha=ap.file_hash(inv/"trajectory.pt")
                if sha!=meta["sha256"]:
                    continue
                copied=False
                for m in identity["plan"]["methods"]:
                    tag=i+"/"+m
                    if tag not in prior["records"]:
                        continue
                    path=src/"runs"/tag
                    if ap.file_hash(path/"run.json")!=prior["records"][tag]:
                        continue
                    record=json.loads((path/"run.json").read_text())
                    if set(record["checksums"])!={"source.png","edit.png"} or record["initial"]!=sha or record["method"]!=m:
                        continue
                    if not all(ap.file_hash(path/f)==h for f,h in record["checksums"].items()):
                        continue
                    if not copied:
                        dst=out/"inversions"/i
                        dst.mkdir(parents=True,exist_ok=True)
                        shutil.copyfile(inv/"trajectory.pt",dst/"trajectory.pt")
                        ap.save_json(dst/"info.json",meta)
                        copied=True
                    target=out/"runs"/tag
                    target.mkdir(parents=True,exist_ok=True)
                    for name in record["checksums"]:
                        shutil.copyfile(path/name,target/name)
                    ap.save_json(target/"run.json",dict(record,origin=key))
                    counts[key]+=1
            except (OSError, ValueError, KeyError) as err:
                print("Will regenerate missing records:",i,err)
    print("Reused",counts)
    ap.save_json(note,dict(imported=sum(counts.values()),sources=counts))
