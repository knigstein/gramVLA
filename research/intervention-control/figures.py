"""Generate the report figures using only small published tables."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"figures"
OUT.mkdir(exist_ok=True)
INK="#142B42"
BLUE="#1464A5"
ORANGE="#BC491D"
TEAL="#008473"
GRAY="#697585"
TASKS=(("point","Coordinates",BLUE,"o"),("rgb","RGB + velocity",ORANGE,"^"))
plt.rcParams.update({"font.size":10,"text.color":INK,"axes.labelcolor":INK,
                     "axes.edgecolor":"#b8c4d0","axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","axes.titlesize":12,"axes.titlepad":12,
                     "xtick.color":INK,"ytick.color":INK,"axes.axisbelow":True,
                     "legend.frameon":False,"legend.fontsize":9,"pdf.fonttype":42})


def rows(p,**cond):
    with (ROOT/p).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k]==v for k,v in cond.items())]


def col(rs,k):
    return np.array([float(r[k]) for r in rs])


def layout(n=3):
    fig,ax=plt.subplots(1,n,figsize=(4.25*n,4.35))
    fig.subplots_adjust(left=.072 if n==3 else .089,right=.98,top=.79,bottom=.18,wspace=.35)
    for a in ax:
        a.grid(axis="y",color="#dfe6ed",lw=.7)
        a.tick_params(length=3)
    return fig,ax


def save(fig,name):
    fig.savefig(OUT/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None},bbox_inches="tight",pad_inches=.14)
    fig.savefig(OUT/(name+".png"),dpi=165,bbox_inches="tight",pad_inches=.14)
    plt.close(fig)


def legend(fig,items):
    fig.legend([Line2D([],[],marker=mk,ls=ls,color=c,lw=2,ms=6) for _,c,mk,ls in items],
               [n for n,*_ in items],loc="upper center",bbox_to_anchor=(.51,.985),
               ncol=len(items),columnspacing=2)


def budgets():
    fig,(a,b,c)=layout()
    a.set_title("A   Fixed direction",loc="left")
    a.set(xlim=(.42,1.045),ylim=(.68,1.92),xlabel="Prediction error ratio",ylabel="Target error ratio")
    a.set_xticks([.5,.6,.7,.8,.9,1.])
    a.axvline(1,color=GRAY,ls="--",lw=.95)
    a.axhline(1,color=GRAY,ls="--",lw=.95)
    a.text(.695,1.724,"Better prediction\nlarger target error",color=GRAY,fontsize=9)
    a.text(.98,1.09,"Solid: 2 units",color=GRAY,ha="right",fontsize=8.5)
    a.text(.98,.716,"Open: 5% of token norm",color=GRAY,ha="right",fontsize=8.5)
    b.set_title("B   After nonlinear search",loc="left")
    b.set(ylim=(.65,2.49),xlim=(-.23,1.23),ylabel="Target error ratio",xlabel="Intervention budget")
    b.set_xticks([0,1],["2 units","5% of token norm"])
    b.axhline(1,color=GRAY,ls="--",lw=.95)
    c.set_title("C   Finite bounds at radius 0.01",loc="left")
    c.set(xlabel="Data split within task",ylabel="Normalized target error",ylim=(-.025,1.0))
    c.set_xticks([1,3,6,9,12])
    c.text(6.4,.924,"Solid: lower bound for Q0.25",color=GRAY,ha="center",fontsize=8.8)
    c.text(6.4,.862,"Open: upper bound for C2",color=GRAY,ha="center",fontsize=8.8)
    for idx,(suite,label,color,mark) in enumerate(TASKS):
        root="results/"+("E16/" if idx else "")
        for mode,fill in (("abs2",color),("rel05","white")):
            rs=rows(root+"E13/splits.csv",direction="AB",head="Q0.25",budget=mode)
            assert len(rs)==12
            a.scatter(col(rs,"pred"),col(rs,"goal"),color=fill,marker=mark,edgecolor=color,
                      alpha=.9,lw=1.2,s=37,zorder=3)
        rs=rows(root+"gates.csv")
        x=np.array([0,1])+(.046 if idx else -.046)
        vals=np.array([col(rs,"search_abs"),col(rs,"search_rel")])
        b.plot(x,vals,color=color,alpha=.26,lw=1.1)
        b.plot(x,np.median(vals,axis=1),c=color,marker=mark,lw=2.6,ms=7,zorder=4)
        rs=rows("results/E20/splits.csv",suite=suite,b="0.01",scale="0.01")
        x=np.arange(1,13)+(.14 if idx else -.14)
        lo,hi=col(rs,"upper_rms"),col(rs,"lower_rms")
        c.vlines(x,lo,hi,color=color,lw=1.2,alpha=.45)
        for y,fill in ((lo,"white"),(hi,color)):
            c.scatter(x,y,marker=mark,edgecolors=color,facecolors=fill,s=24,zorder=4)
    legend(fig,[(label,colr,mk,"-") for _,label,colr,mk in TASKS])
    save(fig,"budgets")


def mechanism():
    fig,(a,b,c)=layout()
    a.set_title("A   Residual branch contributions",loc="left")
    a.set(ylabel="Change in log radius",ylim=(-1.22,.18))
    a.set_xticks(range(4),["Attn 3","MLP 3","Attn 4","MLP 4"])
    a.axhline(0,color=GRAY,lw=.9)
    b.set_title("B   Prediction",loc="left")
    c.set_title("C   Goal tracking",loc="left")
    for axis,yl,lim in [(b,"Relative prediction error",(.12,.46)),(c,"Relative target error",(.61,.96))]:
        axis.set(xlabel="Fraction of MLP 4 response",ylabel=yl,ylim=lim)
        axis.set_xticks([0,.25,.5,.75,1],["0","0.25","0.5","0.75","1"])
    for i,(suite,label,color,mark) in enumerate(TASKS):
        rs=rows("results/E22/summary.csv",suite=suite)
        terms={r["term"]:float(r["log_radius"]) for r in rs}
        ys=[terms[k] for k in ("attn3","mlp3","attn4","mlp4")]
        a.bar(np.arange(4)+(i-.5)*.38,ys,.35,color=color)
        rs=rows("results/E22/dose_summary.csv",suite=suite)
        for h,style in (("C","-"),("Q","--")):
            for axis,k in [(b,"pred"),(c,"goal")]:
                axis.plot(col(rs,"dose"),col(rs,h+"_"+k),color=color,lw=2,
                          marker=mark,ms=6,ls=style,mfc="white" if h=="Q" else color)
    legend(fig,[(label,colr,mk,"-") for _,label,colr,mk in TASKS]+[("C2",INK,"","-"),("Q0.25",INK,"","--")])
    save(fig,"branches")


def choice():
    fig,(a,b,c)=layout()
    rs=rows("menu_check/replication_example.csv")
    g=np.array([[float(r["G"+k]) for k in "xy"] for r in rs])
    curves={k:np.array([[float(r[k+j]) for j in "xy"] for r in rs]) for k in "LSD"}
    scale=np.linalg.norm(g[0])
    cost={k:np.linalg.norm(m-g,axis=1)/scale for k,m in curves.items()}
    best={k:z.argmin() for k,z in cost.items()}
    assert [best[k] for k in "DLS"]==[12,14,16]
    a.set_title("A   Vector forecast error",loc="left")
    b.set_title("B   Distance to target",loc="left")
    c.set_title("C   Realized error after selection",loc="left")
    for axis in (a,b):
        axis.set(xlabel="Dose index  k  (out of 16)",ylabel="Fraction of target length")
    a.set_xticks([0,4,8,12,16])
    b.set_xticks([9,10,11,12,13,14,15,16])
    b.set(ylim=(.2,.76),xlim=(8.75,16.25))
    items=[("Linear (L)",ORANGE,"o","-"),("Softmax (S)",TEAL,"^","-"),("Measured",INK,"s","-")]
    for k,(_,color,mark,_) in zip("LSD",items):
        if k!="D":
            a.plot(range(17),np.linalg.norm(curves[k]-curves["D"],axis=1)/scale,
                   color=color,marker=mark,ms=4,lw=1.8)
        b.plot(range(9,17),cost[k][9:],color=color,lw=1.8,marker=mark,ms=4)
        b.scatter([best[k]],[cost[k][best[k]]],s=135,facecolors="none",edgecolors=color,lw=1.5,zorder=5)
    order="DLS"
    vals=[cost["D"][best[k]] for k in order]
    c.bar(np.arange(3),vals,width=.62,color=[INK,ORANGE,TEAL])
    for j,v in enumerate(vals):
        c.text(j,v+.012,f"{v:.3f}",ha="center",weight="bold")
    c.set_xticks(range(3),[f"{name}\n{best[k]}/16" for name,k in zip(("Oracle","Linear","Softmax"),order)])
    c.set(ylim=(0,.59),ylabel="Fraction of target length")
    legend(fig,items)
    save(fig,"decision")


if __name__=="__main__":
    budgets()
    mechanism()
    choice()
