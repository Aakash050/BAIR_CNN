"""One BAIR training + validation-evaluation job, built from notebooks 02 and 03 unchanged
except for: the seed, the run path handed to 03, an in-memory clip cache (same values,
faster loading), and, for condition "noaction", standardized-zero commands in training,
checkpoint selection and evaluation (Experiment 3).

Usage: python run_job.py <seed> <aligned|noaction>
"""
import json, os, sys, time, traceback
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
REPO = Path("/content/BAIR_CNN")
seed, cond = int(sys.argv[1]), sys.argv[2]
SMOKE = len(sys.argv) > 3 and sys.argv[3] == "smoke"
assert cond in {"aligned", "noaction"}
NO_ACTION = cond == "noaction"
STATUS = Path(f"/content/{'smoke' if SMOKE else 'status'}_{seed}_{cond}.json")

GETITEM_PATCH = '''
_CLIP_CACHE = {}
def _cached_getitem(self, index):
    path, start, clip_id = self.items[index]
    if path not in _CLIP_CACHE:
        with np.load(DATA / path, allow_pickle=False) as clip:
            _CLIP_CACHE[path] = (clip["frames"].copy(), clip["actions"].copy())
    all_frames, all_actions = _CLIP_CACHE[path]
    frames = all_frames[start:start + CONTEXT + self.horizon].copy()
    a0 = start + CONTEXT - 1
    actions = all_actions[a0:a0 + self.horizon].copy()
    frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    actions = torch.from_numpy((actions - ACTION_MEAN) / ACTION_STD)
    if NO_ACTION:
        actions = torch.zeros_like(actions)
    assert len(actions) == self.horizon
    return {"context": frames[:CONTEXT], "actions": actions,
            "target": frames[CONTEXT:], "clip_id": clip_id}
BAIRWindows.__getitem__ = _cached_getitem
'''


def save(st):
    STATUS.write_text(json.dumps(st, indent=2))


def code_cells(nb):
    d = json.loads((REPO / "notebooks" / nb).read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in d["cells"] if c["cell_type"] == "code"]


def run_cells(cells, label, after_run_created=None):
    ns = {"__name__": "__main__", "NO_ACTION": NO_ACTION,
          "display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x)}
    for i, src in enumerate(cells):
        print(f"\n===== {label} cell {i} =====", flush=True)
        exec(compile(src, f"<{label} cell {i}>", "exec"), ns)
        if "class BAIRWindows" in src:
            exec(GETITEM_PATCH, ns)
        if after_run_created and "RUN.mkdir" in src:
            after_run_created(ns)
    return ns


def mark_run(ns):
    ns["CONFIG"]["action_condition"] = cond
    (ns["RUN"] / "config.json").write_text(json.dumps(ns["CONFIG"], indent=2))
    (ns["RUN"] / "action_condition.json").write_text(json.dumps(
        dict(condition=cond, seed=seed, smoke_test=SMOKE, note="noaction = standardized-zero commands in training, selection and evaluation")))


if __name__ == "__main__":
    import torch
    os.chdir(REPO)
    st = dict(seed=seed, condition=cond, state="running", started=time.strftime("%Y-%m-%d %H:%M:%S"),
              torch=torch.__version__, cuda=torch.cuda.is_available(),
              gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    save(st)
    t0 = time.time()
    try:
        c02 = code_cells("02_bair_model_training.ipynb")
        assert "SEED = 4620" in c02[0]
        c02[0] = c02[0].replace("SEED = 4620", f"SEED = {seed}")
        if SMOKE:
            c02 = [c.replace("epochs=10", "epochs=1").replace("max_batches_per_epoch=None", "max_batches_per_epoch=3") for c in c02]
        ns = run_cells(c02, f"02 seed {seed} {cond}", after_run_created=mark_run)
        run = ns["RUN"]
        st.update(run_dir=str(run.relative_to(REPO)), train_minutes=round((time.time() - t0) / 60, 1))
        save(st)
        c03 = code_cells("03_bair_evaluation_and_report.ipynb")
        old = 'RUN = ARTIFACTS / "run_20261117T163624_197610Z"'
        assert old in "".join(c03) and any('SPLIT = "val"' in c for c in c03)
        c03 = [c.replace(old, f'RUN = ARTIFACTS / "{run.name}"') for c in c03]
        run_cells(c03, f"03 seed {seed} {cond}")
        st.update(state="done")
    except Exception:
        st.update(state="failed", error=traceback.format_exc()[-3000:])
        print(traceback.format_exc(), flush=True)
    st.update(minutes=round((time.time() - t0) / 60, 1), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    save(st)
