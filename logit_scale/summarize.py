"""Average the runs of each experiment over seeds. Reads results/res_*.json, writes results/summary.json."""
import json
import statistics as st

from common import RESULTS


def load(name):
    try:
        return json.load(open(RESULTS / f"res_{name}.json"))
    except FileNotFoundError:
        return []


def aggregate(runs):
    by = {}
    for r in runs:
        by.setdefault(r["name"], []).append(r)
    out = {}
    for name, rs in by.items():
        epochs = min(len(r["val_acc"]) for r in rs)
        mean = lambda key: [round(st.mean(r[key][i] for r in rs), 4) for i in range(epochs)]
        steps = next((r["step_scale"] for r in rs if r["step_scale"]), [])
        out[name] = dict(
            val=mean("val_acc"), loss=mean("train_loss"), scale=mean("scale"),
            dead=mean("dead_rows"), top5=mean("top5_share"),
            test=round(st.mean(r["test_acc"] for r in rs), 4),
            test_sd=round(st.pstdev([r["test_acc"] for r in rs]), 4),
            val_end=round(st.mean(r["val_acc"][-1] for r in rs), 4), n=len(rs),
            step_scale=[round(x, 3) for x in steps][::10])
    return out


if __name__ == "__main__":
    summary = {e: aggregate(load(e)) for e in ["sweep", "learn", "clamp", "small", "ceiling"]}
    json.dump(summary, open(RESULTS / "summary.json", "w"))
    for exp, runs in summary.items():
        if not runs:
            continue
        print("==", exp)
        for name, r in runs.items():
            print(f"  {name:34s} n={r['n']} test={r['test']:.4f}±{r['test_sd']:.4f} val_end={r['val_end']:.4f} "
                  f"s_end={r['scale'][-1]:.2f} loss_end={r['loss'][-1]:.4f} dead_end={r['dead'][-1]:.3f}")
