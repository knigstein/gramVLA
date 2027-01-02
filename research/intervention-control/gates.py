"""Planned joint criteria across interventions, quality and budgets."""
from common import HERE, read, write, np
from aggregate import h13

def verify_gates(sub, start, repeats):
    path=HERE/"results"/sub
    one=read(path/"E13/splits.csv")
    inverse=read(path/"E14/splits.csv")
    models=read(path/"E13/models.csv")
    h14=read(path/"E14/joint.csv")
    rows=[]
    for split in map(str,range(start,start+12)):
        direct,=[r for r in one if r["split"]==split and r["direction"]=="AB" and
                 r["budget"]=="abs2" and r["head"]=="Q0.25"]
        values={k:float(direct[k]) for k in ("pred","rmse","goal")}
        mae=[float(r["mae"]) for r in models if r["split"]==split and r["direction"]=="AB" and
             r["budget"]=="abs2" and r["head"] in ("C2","Q0.25")]
        assert len(mae)==2*repeats
        search={r["budget"]:float(r["goal"]) for r in inverse if
                r["head"]=="Q0.25" and r["comparison"]=="heads" and r["target"]=="tenth" and
                r["method"]=="search" and r["split"]==split}
        gain,=[int(r["joint"]) for r in h14 if r["split"]==split and
               r["target"]=="tenth" and r["budget"]=="absolute"]
        rows.append(dict(split=split,**values,max_mae=max(mae),threshold=h13(values),
                         with_quality=int(h13(values) and max(mae)<=.03),
                         search_abs=search["absolute"],search_rel=search["relative"],
                         sign_change=int(search["absolute"]>1>search["relative"]),h14=gain))
    write(path/"gates.csv",rows)
    print(start,{k:sum(r[k] for r in rows) for k in ("threshold","with_quality","sign_change","h14")})


def tails(sub):
    path=HERE/"results"/sub
    rows=read(path/"E15/models.csv")
    out=[]
    for key in sorted({(r["head"],r["metric"],int(r["pct"])) for r in rows}):
        batch=[r for r in rows if (r["head"],r["metric"],int(r["pct"]))==key and r["method"]=="search"]
        err=np.array([float(r["goal"]) for r in batch])
        ss=np.array([float(r["success"]) for r in batch])
        out.append(dict(head=key[0],metric=key[1],pct=key[2],models=len(batch),
                        below_1e_minus5=int((err<1e-5).sum()),median_model_gap=np.median(err),
                        p90_model_gap=np.quantile(err,.9),max_model_gap=err.max(),
                        successes=round(64*ss.sum()),observations=64*len(batch)))
    write(path/"E15/tails.csv",out)


if __name__=="__main__":
    for suite,start,n in (("",1301,3),("E16",1601,2)):
        verify_gates(suite,start,n)
        tails(suite)
