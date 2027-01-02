"""Validate the original E22 tables and isolate single-branch versus interaction terms."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
FIELDS = ("log_radius","pred","goal","rms","rmse")
BRANCHES = ("attn3","mlp3","attn4","mlp4")


def load(name, fields):
    with (HERE.parent/"results/E22"/(name+".csv")).open(newline="") as f:
        rows = list(csv.DictReader(f))
    table = {tuple(str(row[k]) for k in fields):row for row in rows}
    assert len(rows)==len(table)
    return table


def check(table, key, values, batch=None):
    expected = table[tuple(map(str,key))]
    reference = np.array([float(expected[k]) for k in FIELDS])
    gap = np.max(np.abs(values-reference))
    assert gap < 1e-8, (key,gap)
    if batch is not None:
        assert len(batch)==int(expected["n"])
        counts = (np.array(batch)<0).sum(0)
        assert all(int(expected[k+"_negative"])==n for k,n in zip(FIELDS,counts))
    return gap


def validate(records, quick):
    models = load("models",("suite","split","seed","head","mask"))
    pairs = load("pairs",("suite","split","seed","term"))
    splits = load("splits",("suite","split","term"))
    summary = load("summary",("suite","term"))
    assert (len(models),len(pairs),len(splits),len(summary)) == (1920,600,240,20)
    bypair = defaultdict(dict)
    audit = []
    for key, (raw,phi,w,zero,fd) in records:
        error = max(check(models,(*key,i),row) for i,row in enumerate(raw))
        bypair[key[:-1]][key[-1]] = (raw,phi,w)
        audit.append(dict(suite=key[0],split=key[1],seed=key[2],head=key[3],
                          forward_zero=zero,relative_fd=fd,mask_error=error))
    bysplit, across = defaultdict(list),defaultdict(list)
    games = defaultdict(list)
    largest = 0.
    for key, heads in bypair.items():
        raw,phi,w = [q-c for c,q in zip(heads["C2"],heads["Q0.25"])]
        terms = dict(base=raw[0],full=raw[15])
        for i,b in enumerate(BRANCHES):
            terms[b] = phi[i]
            terms["remove_"+b] = raw[15]-raw[15^(1<<i)]
        for term,m in terms.items():
            largest = max(largest,check(pairs,(*key,term),m))
            bysplit[key[0],key[1],term].append(m)
        games[key[0],key[1]].append((raw,phi,w))
    print("Max pair discrepancy",largest)
    if quick:
        return
    for key,items in bysplit.items():
        values = np.mean(items,axis=0)
        largest = max(largest,check(splits,key,values,items))
        across[key[0],key[2]].append(values)
    for key,items in across.items():
        largest = max(largest,check(summary,key,np.mean(items,axis=0),items))
    print("Max paired/aggregated discrepancy",largest)
    import describe
    describe.report(audit,games)
