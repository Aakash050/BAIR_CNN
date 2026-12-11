"""Run BAIR training and evaluation through notebooks 02 and 03.

The runner sets the seed and paths and caches decoded clips. The noaction condition
uses standardized-zero commands. The ssim condition adds a loss term to Model B.
The scaled condition uses an expanded training manifest with fixed holdouts.

Usage: python run_job.py <seed> <aligned|noaction|ssim|scaled> [smoke]
"""
import argparse
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
RUNNER = Path(__file__).resolve()
# The original Colab notebook also supports uploading this file to /content.
REPO = Path("/content/BAIR_CNN") if RUNNER.parent == Path("/content") else RUNNER.parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("seed", type=int)
parser.add_argument("condition", choices=["aligned", "noaction", "ssim", "scaled"])
parser.add_argument("mode", nargs="?", choices=["smoke"])
parser.add_argument("--data", type=Path)
parser.add_argument("--reuse-model-a", type=Path)
parser.add_argument("--frozen-test", type=Path, help="Evaluate the run recorded in a validation-only freeze file.")
args = parser.parse_args()
seed, cond = args.seed, args.condition
SMOKE = args.mode == "smoke"
NO_ACTION = cond == "noaction"
STATUS_DIR = Path(os.environ.get("BAIR_STATUS_DIR", "/content"))
status_prefix = "test" if args.frozen_test else "smoke" if SMOKE else "status"
STATUS = STATUS_DIR / f"{status_prefix}_{seed}_{cond}.json"
if cond == "scaled" and args.data is None:
    parser.error("scaled requires --data")
if args.reuse_model_a and cond != "ssim":
    parser.error("--reuse-model-a requires the ssim condition")

SSIM_LOSS = """
from torch.nn.functional import avg_pool2d

def ssim_loss(pred, target):
    x, y = pred.flatten(0, 1), target.flatten(0, 1)

    def local_mean(value):
        return avg_pool2d(value, kernel_size=7, stride=1)

    mx, my = local_mean(x), local_mean(y)
    vx = (local_mean(x.square()) - mx.square()).clamp_min(0)
    vy = (local_mean(y.square()) - my.square()).clamp_min(0)
    cov = local_mean(x * y) - mx * my
    similarity = ((2 * mx * my + 0.01**2) * (2 * cov + 0.03**2)) / (
        (mx.square() + my.square() + 0.01**2) * (vx + vy + 0.03**2)
    )
    return 1 - similarity.mean()
"""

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
    temporary = STATUS.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(st, indent=2) + "\n")
    temporary.replace(STATUS)


def code_cells(nb):
    d = json.loads((REPO / "notebooks" / nb).read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in d["cells"] if c["cell_type"] == "code"]
    if args.data:
        cells[0] = cells[0].replace('DATA = ROOT / "data" / "processed" / "bair_hf_aux1_v1"',
                                    f"DATA = Path({str(args.data.resolve())!r})")
    return cells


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
        dict(condition=cond, seed=seed, smoke_test=SMOKE, ssim_weight=0.1 if cond == "ssim" else 0.0,
             data=str(ns["DATA"]), reuse_model_a=str(args.reuse_model_a) if args.reuse_model_a else None)))


if __name__ == "__main__":
    import torch
    os.chdir(REPO)
    STATUS_DIR.mkdir(parents=True, exist_ok=True)
    st = dict(seed=seed, condition=cond, state="running", started=time.strftime("%Y-%m-%d %H:%M:%S"),
              torch=torch.__version__, cuda=torch.cuda.is_available(),
              gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else
              "Apple MPS" if torch.backends.mps.is_available() else None)
    save(st)
    t0 = time.time()
    try:
        if args.frozen_test:
            freeze = json.loads(args.frozen_test.read_text())
            run = REPO / freeze["run_dir"]
            if (freeze["condition"], freeze["seed"]) != (cond, seed):
                raise ValueError("Requested run does not match the frozen choice")
            dataset = args.data or REPO / "data/processed/bair_hf_aux1_v1"
            if dataset.resolve() != Path(freeze["data"]).resolve():
                raise ValueError("Requested dataset does not match the frozen choice")
            for name, expected in freeze["checkpoint_sha256"].items():
                actual = hashlib.sha256((run / f"{name}_best.pt").read_bytes()).hexdigest()
                if actual != expected:
                    raise ValueError(f"Frozen checkpoint changed: {name}")
            if (run / "evaluation_test").exists():
                raise FileExistsError(f"Test evaluation already created for {run}")
        else:
            c02 = code_cells("02_bair_model_training.ipynb")
            assert "SEED = 4620" in c02[0]
            c02[0] = c02[0].replace("SEED = 4620", f"SEED = {seed}")
            if SMOKE:
                c02 = [c.replace("epochs=10", "epochs=1").replace("max_batches_per_epoch=None", "max_batches_per_epoch=3") for c in c02]
            if cond == "ssim":
                original_loss = "loss = (pred - target).square().mean()"
                assert c02[5].count(original_loss) == 1
                c02[5] = SSIM_LOSS + c02[5].replace(
                    original_loss,
                    "mse = (pred - target).square().mean()\n"
                    "            loss = mse + 0.1 * ssim_loss(pred, target) if loss_horizon > 1 else mse",
                ).replace("loss_sum += loss.item()", "loss_sum += mse.item()")
            if args.reuse_model_a:
                original_a = 'history_a = train_model("model_a_single_step", loss_horizon=1)'
                assert c02[6].count(original_a) == 1
                c02[6] = c02[6].replace(original_a, f"""
source_run = Path({str(args.reuse_model_a.resolve())!r})
source_config = json.loads((source_run / "config.json").read_text())
assert all(source_config.get(key) == CONFIG[key]
           for key in ("manifest_sha256", "seed", "torch_version", "device", "epochs"))
assert source_config["action_condition"] == "aligned"
from shutil import copy2
for filename in ("model_a_single_step_best.pt", "model_a_single_step_history.csv"):
    copy2(source_run / filename, RUN / filename)
history_a = pd.read_csv(RUN / "model_a_single_step_history.csv")
""")
            ns = run_cells(c02, f"02 seed {seed} {cond}", after_run_created=mark_run)
            run = ns["RUN"]
        st.update(run_dir=str(run.relative_to(REPO)), train_minutes=round((time.time() - t0) / 60, 1))
        save(st)
        c03 = code_cells("03_bair_evaluation_and_report.ipynb")
        old = 'RUN = ARTIFACTS / "run_20261117T163624_197610Z"'
        assert old in "".join(c03) and any('SPLIT = "val"' in c for c in c03)
        c03 = [c.replace(old, f'RUN = ARTIFACTS / "{run.name}"') for c in c03]
        if args.frozen_test:
            c03 = [c.replace('SPLIT = "val"', 'SPLIT = "test"')
                   .replace('EVAL_DIR = RUN / f"evaluation_{SPLIT}"',
                            'EVAL_DIR = RUN / ".evaluation_test_in_progress"')
                   .replace("EVAL_DIR.mkdir(exist_ok=True)", "EVAL_DIR.mkdir(exist_ok=False)")
                   for c in c03]
        run_cells(c03, f"03 seed {seed} {cond}")
        if args.frozen_test:
            (run / ".evaluation_test_in_progress").rename(run / "evaluation_test")
        st.update(state="done")
    except Exception:
        st.update(state="failed", error=traceback.format_exc()[-3000:])
        print(traceback.format_exc(), flush=True)
    st.update(minutes=round((time.time() - t0) / 60, 1), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    save(st)

    if st["state"] != "done":
        raise SystemExit(1)
