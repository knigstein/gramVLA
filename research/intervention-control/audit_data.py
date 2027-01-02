"""Test split integrity by actual sampled coordinates, not local row numbers."""
from common import data, jobs, HERE, torch, np, write, digest, TOY
from vision import visual_jobs, scene
import hashlib

def fingerprints():
    points = set()
    rows = []
    def check(source,split,kind,positions):
        x=positions.contiguous().float().numpy()
        assert x.shape[1:] == (3,2) and np.isfinite(x).all()
        block = {r.tobytes() for r in x}
        assert len(block)==len(x) and not block.intersection(points)
        points.update(block)
        rows.append(dict(suite=source,split=split,subset=kind,n=len(block),
                         sha256=hashlib.sha256(x.tobytes()).hexdigest()))
    # Base training, validation, calibration and test scenes in earlier geometry runs.
    for split in [0,101]+[100*phase+k for phase in (2,3,4,5,6,7,8,9,10,11)
                         for k in range(1,9 if phase==8 else 6)]:
        # E9 used 801..808. E8 used 701..705.
        for name,b in data(split).items():
            check("prior",split,name,b.xy[::2,:3])
    for offset,start,count in ((10000,701,5),(20000,801,8),(30000,801,8),(20000,1101,5)):
        for split in range(start,start+count):
            check("prior",split+offset,"test",data(split+offset)["test"].xy[::2,:3])
    for split in sorted({j[0] for j in jobs()}):
        for name,b in data(split).items():
            assert torch.equal(b.xy[::2],b.xy[1::2])
            check("E13",split,name,b.xy[::2,:3])
    for split in sorted({j[0] for j in visual_jobs()}):
        p=scene(split,5248)[0]
        for name,a,b in (("train",0,4096),("val",4096,4608),("calibration",4608,4736),("test",4736,5248)):
            check("E16",split,name,p[a:b])
        check("E16",split+20000,"feedback",scene(split+20000,128)[0])
    for split in range(1901,1913):
        for name,b in data(split).items():
            check("E19",split,name,b.xy[::2,:3])
    for start in (1301,1601):
        for d in range(start,start+12):
            for offset,n in ((40000,128),(70000,512)):
                k=d+offset
                u=(scene(k,5248)[0][-512:] if start==1601 else data(k)["test"].xy[::2,:3])
                check("E18" if n==128 else "E18_repeat",k,"test",u[:n])
    write(HERE/"results/scenes.csv",rows)
    print(len(points),"unique FP32 position triples in enumerated splits")

if __name__=="__main__":
    fingerprints()
