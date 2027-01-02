"""E19 paired ratios and joint criteria, preserving all initializations."""
from common import np, read, write
from rotation import jobs, where, DIRECTORY
from aggregate import combine, SCHEMAS, h13

COMPARE = (("R90","R45"),("R0","R90"),("U0","R90"),("U0","R0"))


def table(phase):
    models = []
    for j in sorted(jobs()):
        rows = read(where(j)/(phase+".csv"))
        assert len(rows)==(8 if phase=="E13" else 30)
        assert all((int(r["split"]),int(r["seed"]),r["head"])==j for r in rows)
        models.extend(rows)
    out = DIRECTORY/phase
    write(out/"models.csv",models)
    merged = {name:[] for name in ("heads","pairs","splits","effects")}
    for ref in ("R90","R45","R0"):
        results=combine(models,SCHEMAS[phase],12,2,reference=ref)
        for k,rs in results.items():
            for r in rs:
                if r.get("comparison")=="heads":
                    if (r["head"],ref) in COMPARE:
                        merged[k].append(r)
                elif ref=="R90":
                    merged[k].append(r)
    for k,rs in merged.items():
        write(out/(k+".csv"),rs)
    return models,merged["splits"]


def main():
    data,direct=table("E13")
    _,inverse=table("E14")
    rows=[]
    for i in range(1901,1913):
        max_mae=max(float(r["mae"]) for r in data if int(r["split"])==i)
        for ab,rl in (("abs2","absolute"),("rel05","relative")):
            flags=[]
            for h,ref in COMPARE:
                def keep(r):
                    return r["comparison"]=="heads" and r["head"]==h and r["reference"]==ref and r["split"]==i
                d,=[r for r in direct if keep(r) and r["direction"]=="AB" and r["budget"]==ab]
                s,=[r for r in inverse if keep(r) and r["method"]=="search" and
                    r["target"]=="tenth" and r["budget"]==rl]
                flags.append(int(h13(d) and s["goal"]>=1.1))
                rows.append(dict(split=i,budget=ab,head=h,reference=ref,max_mae=max_mae,
                                 pred=d["pred"],rmse=d["rmse"],goal=d["goal"],mae=d["mae"],
                                 rms=d["rms"],after_search=s["goal"],h13=h13(d),joint=flags[-1]))
            for r in rows[-4:]:
                r.update(theory=flags[0],training=int(flags[1] and flags[2]))
    write(DIRECTORY/"gates.csv",rows)
    for h,ref in COMPARE:
        for budget in ("abs2","rel05"):
            bs=[r for r in rows if r["head"]==h and r["reference"]==ref and r["budget"]==budget]
            print(h,ref,budget,*(round(float(np.median([r[k] for r in bs])),4)
                  for k in ("pred","rmse","goal","after_search","rms","mae")),
                  *(int(sum(r[k] for r in bs)) for k in ("h13","joint","theory","training")))
    print("maximum MAE",max(r["max_mae"] for r in rows))


if __name__=="__main__":
    main()
