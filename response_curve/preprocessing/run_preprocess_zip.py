"""Extract the per-participant CSV files from the raw zip one at a time into a temporary folder, process each with
preprocess_multibin.process and delete it right away. Results are collected as pickles (OUT/pkl/NNN.pkl).
Usage: python run_preprocess_zip.py <preprocessing code dir> <raw zip> <OUT> [csv names ...]   (NP = number of worker processes, default 3)"""
import sys, zipfile, tempfile, os, pickle, traceback
from pathlib import Path
from multiprocessing import Pool
CODE, ZIP, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]); ONLY = sys.argv[4:] 
sys.path.insert(0, CODE)
import preprocess_multibin as pm

def work(arg):
    k, name = arg
    assert "/" not in name and "\\" not in name and name.endswith(".csv")
    tmp = Path(tempfile.mkdtemp(prefix="pp_"))
    try:
        with zipfile.ZipFile(ZIP) as z:
            z.extract(name, tmp)
        out, qc, steps, target, person, next7 = pm.process(tmp / name, OUT / "per_person", None, 14, 0, 7, 13, num_id=k)
        res = dict(k=k, name=name, qc=qc, steps=steps, target=target, person=person, next7=next7)
        pickle.dump(res, open(OUT / "pkl" / f"{k:03d}.pkl", "wb"))
        return k, name, qc["phase_source"], qc["intervention_start"], None
    except Exception:
        return k, name, None, None, traceback.format_exc()[-800:]
    finally:
        for f in tmp.iterdir(): f.unlink()
        tmp.rmdir()

if __name__ == "__main__":
    (OUT / "pkl").mkdir(parents=True, exist_ok=True)
    names = sorted(zipfile.ZipFile(ZIP).namelist())
    jobs = [(k, n) for k, n in enumerate(names, 1) if not ONLY or n in ONLY]
    with Pool(int(os.environ.get("NP", 3))) as p:
        for r in p.imap_unordered(work, jobs):
            print(*r[:4], ("ERR " + r[4]) if r[4] else "", flush=True)
