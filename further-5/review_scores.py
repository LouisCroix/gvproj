"""Summarize manually filled blind/scores.csv without changing the form."""
import csv
from pathlib import Path
from collections import Counter,defaultdict


def summarize(out):
    def read(path):
        with path.open(encoding="utf-8-sig",newline="") as f:
            return list(csv.DictReader(f))
    plan = {s["id"]:s for s in __import__("json").loads((out/"plan.json").read_text())["samples"]}
    keys = {r["code"]:r for r in read(out/"blind_key.csv")}
    counts=defaultdict(Counter)
    seen=set()
    for r in read(out/"blind"/"scores.csv"):
        code=r["code"]
        if code in seen or code not in keys:
            raise ValueError(f"Unknown or duplicate code {code}")
        seen.add(code)
        key=keys[code]
        method=key["method"]
        s=plan[key["sample_id"]]
        groups=["all147","screen64" if s["screen"] else "validation83"]
        if not s["screen"] and not s["prior_probe"]:
            groups.append("sensitivity70")
        for metric in ("semantic","background","artifacts"):
            value=r[metric].strip().upper()
            if not value:
                continue
            if value not in ("A","B","TIE"):
                raise ValueError(f"{code}, {metric}: use A, B or tie")
            outcome="ties" if value=="TIE" else "wins" if key[value]==method else "losses"
            for group in groups:
                counts[group,method,key["reference"],metric][outcome]+=1
    with (out/"blind_summary.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["group","method","reference","metric","rated","wins","ties","losses"])
        for k,c in sorted(counts.items()):
            writer.writerow([*k,sum(c.values()),c["wins"],c["ties"],c["losses"]])
    print(len(seen),"forms,",sum(sum(c.values()) for k,c in counts.items() if k[0]=="all147"),"ratings")


if __name__=="__main__":
    import sys
    summarize(Path(sys.argv[1]))
