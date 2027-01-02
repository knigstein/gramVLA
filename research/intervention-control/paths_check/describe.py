import csv
import numpy as np
from compare import HERE, FIELDS, BRANCHES


def write(name, rows):
    with (HERE/(name+".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def report(audit,games):
    write("agreement",audit)
    rows,context = [],[]
    for suite in ("point","rgb"):
        cluster = [values for (s,d),values in games.items() if s==suite]
        assert len(cluster)==12
        raw,phi,w = [np.stack([np.mean([x[i] for x in group],axis=0) for group in cluster])
                     for i in range(3)]
        for i,b in enumerate(BRANCHES):
            bit=1<<i
            masks=[j for j in range(16) if not j&bit]
            conditional = raw[:,np.array(masks)+bit]-raw[:,masks]
            for k,key in enumerate(FIELDS):
                effects = conditional[:,:,k]
                vals = phi[:,i,k]
                rows.append(dict(suite=suite,branch=b,metric=key,single=w[:,bit,k].mean(),
                                 interactions=(vals-w[:,bit,k]).mean(),phi=vals.mean(),
                                 last=effects[:,-1].mean(),negative=int((effects<0).sum()),
                                 positive=int((effects>0).sum()),contexts=effects.size,
                                 splits_smallest=int((phi[:,:,k].argmin(1)==i).sum())))
                for j,m in enumerate(masks):
                    context.append(dict(suite=suite,branch=b,metric=key,others=m,
                                        mean=effects[:,j].mean(),negative=int((effects[:,j]<0).sum())))
    write("branches",rows)
    write("contexts",context)
