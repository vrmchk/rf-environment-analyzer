"""Experiment 05: decision accumulation vs simpler aggregation at equal coverage.

Question: does the thesis method (sum of calibrated log-probabilities with the posterior
q_K and the stopping rule, rfea_core.accumulation) answer more accurately than majority
voting or averaging probabilities when every rule may reject and all of them answer for
the same share of records (coverage)?

Data: the system model of experiment 04 (exp04_uniform_p20, data set torchsig_uniform,
T* from its classifier.json), no retraining. Sequences are the first K_MAX consecutive
frames of one record, as the correlated variant of experiment 04:
  - test: test_seq_logits saved by experiment 04;
  - validation: the same frames of the validation records, computed here with the saved
    model (inference only); used only to tune the rejection thresholds.

Rules (calibrated per-frame probabilities p_k = softmax(z_k / T*)); after k frames each
gives a candidate class and a confidence score s_k:
  vote: class with most argmax votes; s_k = (votes of the leader - votes of the runner-up)
        + EPS * mean probability of the leader (the small term only breaks ties, so that a
        threshold can reach any coverage);
  mean: class = argmax of the mean probability vector; s_k = its maximum;
  logsum: class = argmax Lambda_k; s_k = max q_k (formulas (3.23)-(3.24) of the thesis).
Modes:
  fixed K: answer if s_K >= t, else reject (cost K frames);
  adaptive: stop at the first k <= K_MAX with s_k >= t, else reject at K_MAX
            (for logsum this is the stopping rule of the system, t = tau).

Thresholds: for each rule and mode, t is the (1 - c) quantile of the score on validation
(fixed: s_K; adaptive: max_k s_k), so that the validation coverage equals the target c
(all SNR together: the system does not know the SNR). The same t is applied to test.

Outputs in <output_dir>/exp05/: val_seq_logits.npz, metrics.json, summary.md,
coverage_accuracy.png.

Usage: uv run python -m rfea_ml.exp05_aggregation [--analyze-only]
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from rfea_core import SpectrogramCNN, StftConfig, log_spectrogram
from rfea_ml import torchsig_data as tsd
from rfea_ml.exp03_accumulation import K_MAX, SNR_GROUPS
from rfea_ml.exp04_torchsig import N_FFT, RUN, all_frames_logits
from rfea_ml.paths import git_commit, output_dir
from rfea_ml.plots import INK, style_axes

DATASET = "torchsig_uniform"
SOURCE = "exp04_uniform_p20"
RULES = ("vote", "mean", "logsum")
FIXED_K = (1, 4, 8, 16)
COVERAGES = (0.5, 0.6, 0.7, 0.8)
REFERENCE_TAU = 0.95  # coverage of the system's rule at its default threshold
CURVE_COVERAGES = tuple(np.round(np.arange(0.30, 0.96, 0.05), 2))
EPS = 1e-3
N_BOOT = 1000
SEED = 0
GROUPS = {**SNR_GROUPS, "SNR >= 0": (0, 18), "all": (-20, 18)}


# ---------------------------------------------------------------- aggregation
def calibrated_probs(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = logits.astype(np.float64) / temperature
    z -= z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def scores(probs: np.ndarray, rule: str) -> tuple[np.ndarray, np.ndarray]:
    """(S, K, M) calibrated probabilities -> candidate class and score after each frame,
    both (S, K)."""
    k = np.arange(1, probs.shape[1] + 1)[None, :, None]
    mean = probs.cumsum(axis=1) / k
    if rule == "mean":
        return mean.argmax(-1), mean.max(-1)
    if rule == "logsum":
        lam = np.log(probs).cumsum(axis=1)
        lam -= lam.max(axis=-1, keepdims=True)
        q = np.exp(lam)
        q /= q.sum(axis=-1, keepdims=True)
        return q.argmax(-1), q.max(-1)
    if rule == "vote":
        n_classes = probs.shape[-1]
        votes = np.eye(n_classes)[probs.argmax(-1)].cumsum(axis=1)  # (S, K, M)
        key = votes + EPS * mean  # leader by votes, ties by mean probability
        leader = key.argmax(-1)
        top2 = np.sort(votes, axis=-1)[..., -2:]
        margin = top2[..., 1] - top2[..., 0]
        lead_mean = np.take_along_axis(mean, leader[..., None], -1)[..., 0]
        return leader, margin + EPS * lead_mean
    raise ValueError(f"unknown rule {rule!r}")


def threshold_for_coverage(score: np.ndarray, coverage: float) -> float:
    """t such that the share of score >= t equals the coverage (as close as ties allow)."""
    return float(np.quantile(score, 1.0 - coverage, method="higher"))


def decide_fixed(cls: np.ndarray, sc: np.ndarray, t: float, k: int):
    """Fixed K: (predicted class, answered mask, frames used) per sequence."""
    answered = sc[:, k - 1] >= t
    return cls[:, k - 1], answered, np.full(len(cls), k)


def decide_adaptive(cls: np.ndarray, sc: np.ndarray, t: float, k_max: int = K_MAX):
    """Adaptive stopping: stop at the first frame with score >= t; reject at k_max."""
    reached = sc[:, :k_max] >= t
    answered = reached.any(axis=1)
    first = np.where(answered, reached.argmax(axis=1), k_max - 1)
    rows = np.arange(len(cls))
    return cls[rows, first], answered, first + 1


# ---------------------------------------------------------------- metrics
def outcome(pred, answered, frames, y, mask) -> dict:
    n = int(mask.sum())
    a = answered & mask
    correct = a & (pred == y)
    return {
        "n": n,
        "coverage": float(a.sum() / n),
        "accuracy_answered": float(correct.sum() / a.sum()) if a.any() else None,
        "error_share": float((a & (pred != y)).sum() / n),
        "correct_share": float(correct.sum() / n),
        "mean_frames": float(frames[mask].mean()),
        "p95_frames": float(np.percentile(frames[mask], 95)),
    }


def bootstrap_diff(d_a, d_b, y, mask, rng) -> dict:
    """95 % bootstrap CI of accuracy-among-answers(a) - (b), resampling records."""
    idx = np.flatnonzero(mask)
    (pa, aa), (pb, ab) = d_a, d_b
    ca, cb = (aa & (pa == y)), (ab & (pb == y))
    diffs = []
    for _ in range(N_BOOT):
        s = rng.choice(idx, len(idx), replace=True)
        if aa[s].any() and ab[s].any():
            diffs.append(ca[s].sum() / aa[s].sum() - cb[s].sum() / ab[s].sum())
    if not (aa[idx].any() and ab[idx].any()) or len(diffs) < N_BOOT // 2:
        return {"diff": None, "ci95": None}  # too few answers in this group
    point = ca[idx].sum() / aa[idx].sum() - cb[idx].sum() / ab[idx].sum()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "ci95": [float(lo), float(hi)]}


def group_masks(snr: np.ndarray) -> dict[str, np.ndarray]:
    return {g: (snr >= lo) & (snr <= hi) for g, (lo, hi) in GROUPS.items()}


def evaluate_setting(val, test, y, snr, decide, val_score_of, targets, rng) -> dict:
    """One mode: thresholds per rule and target coverage, test outcomes and CIs."""
    masks = group_masks(snr)
    out = {}
    for name, c in targets.items():
        dec, thr = {}, {}
        for rule in RULES:
            thr[rule] = threshold_for_coverage(val_score_of(*val[rule]), c)
            dec[rule] = decide(*test[rule], thr[rule])
        res = {
            "target_coverage": c,
            "thresholds": thr,
            "by_rule": {
                rule: {g: outcome(*dec[rule], y, m) for g, m in masks.items()} for rule in RULES
            },
            "logsum_minus": {
                other: {
                    g: bootstrap_diff(dec["logsum"][:2], dec[other][:2], y, m, rng)
                    for g, m in masks.items()
                }
                for other in ("vote", "mean")
            },
        }
        out[name] = res
    return out


# ---------------------------------------------------------------- data
def source_dir() -> Path:
    return output_dir() / SOURCE / RUN


def val_sequences(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Logits of the first K_MAX frames of every validation record (cached)."""
    if not path.exists():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = SpectrogramCNN(len(tsd.CLASSES)).to(device)
        model.load_state_dict(torch.load(source_dir() / "model.pt", map_location=device))
        model.eval()
        rec = tsd.load("val", DATASET)
        transform = partial(log_spectrogram, cfg=StftConfig(n_fft=N_FFT))
        with torch.no_grad():
            z = all_frames_logits(model, rec, K_MAX, transform, device)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, val_seq_logits=z, val_y=rec.y, val_snr=rec.snr)
    with np.load(path) as d:
        return d["val_seq_logits"], d["val_y"], d["val_snr"]


def run() -> dict:
    out = output_dir() / "exp05"
    clf = json.loads((source_dir() / "classifier.json").read_text())
    t_star = float(clf["temperature"])
    val_z, val_y, val_snr = val_sequences(out / "val_seq_logits.npz")
    with np.load(source_dir() / "logits.npz") as d:
        test_z = d["test_seq_logits"][:, :K_MAX]
    rec = tsd.load("test", DATASET)
    y, snr = rec.y, rec.snr
    assert len(test_z) == len(y)

    val = {r: scores(calibrated_probs(val_z, t_star), r) for r in RULES}
    test = {r: scores(calibrated_probs(test_z, t_star), r) for r in RULES}
    val_acc = {r: float((val[r][0][:, -1] == val_y).mean()) for r in RULES}

    ref_cov = float((val["logsum"][1].max(axis=1) >= REFERENCE_TAU).mean())
    targets = {f"{c:.2f}": c for c in COVERAGES} | {f"tau{REFERENCE_TAU}": ref_cov}
    rng = np.random.default_rng(SEED)

    adaptive = evaluate_setting(
        val, test, y, snr, decide_adaptive, lambda c, s: s[:, :K_MAX].max(axis=1), targets, rng
    )
    fixed = {}
    for k in FIXED_K:
        fixed[str(k)] = evaluate_setting(
            val, test, y, snr, partial(decide_fixed, k=k),
            lambda c, s, k=k: s[:, k - 1], targets, rng,
        )  # fmt: skip

    # Forced choice (no rejection): accuracy of each rule's class after K frames.
    masks = group_masks(snr)
    forced = {
        str(k): {
            r: {g: float((test[r][0][m, k - 1] == y[m]).mean()) for g, m in masks.items()}
            for r in RULES
        }
        for k in FIXED_K
    }

    curves = {}
    for r in RULES:
        pts = []
        for c in CURVE_COVERAGES:
            t = threshold_for_coverage(val[r][1][:, :K_MAX].max(axis=1), float(c))
            pred, ans, fr = decide_adaptive(*test[r], t)
            pts.append(
                {"target": float(c)}
                | {g: outcome(pred, ans, fr, y, masks[g]) for g in ("SNR >= 0", "-10..-2", "all")}
            )
        curves[r] = pts

    return {
        "source": SOURCE,
        "temperature": t_star,
        "k_max": K_MAX,
        "reference": {"tau": REFERENCE_TAU, "val_coverage": ref_cov},
        "val_forced_accuracy_at_k_max": val_acc,
        "adaptive": adaptive,
        "fixed": fixed,
        "forced": forced,
        "curves": curves,
        "settings": {
            "dataset": DATASET,
            "rules": RULES,
            "fixed_k": FIXED_K,
            "coverages": COVERAGES,
            "eps": EPS,
            "bootstrap": N_BOOT,
            "seed": SEED,
            "groups": GROUPS,
            "val_sequences": int(len(val_y)),
            "test_sequences": int(len(y)),
        },  # fmt: skip
        "commit": git_commit(),
    }


# ---------------------------------------------------------------- report
def _pct(v) -> str:
    return "—" if v is None else f"{100 * v:.1f}"


def _cell(o: dict) -> str:
    return (
        f"{_pct(o['accuracy_answered'])} / {_pct(o['coverage'])} / {_pct(o['error_share'])} / "
        f"{o['mean_frames']:.1f} / {o['p95_frames']:.0f}"
    )


def summary(m: dict) -> str:
    groups = ["SNR >= 10", "0..8", "-10..-2", "<= -12", "all"]
    lines = [
        "# Experiment 05: accumulation vs simpler aggregation at equal coverage",
        "",
        f"Model {m['source']} (T* = {m['temperature']:.3f}), consecutive frames of one record, "
        f"K_max = {m['k_max']}; thresholds tuned on {m['settings']['val_sequences']} validation "
        f"sequences, results on {m['settings']['test_sequences']} test sequences.",
        f"Reference coverage: logsum at tau = {m['reference']['tau']} answers "
        f"{_pct(m['reference']['val_coverage'])} % of validation sequences.",
        "",
        "Cells: accuracy among answers, % / coverage, % / errors among all, % / "
        "mean frames incl. rejections / 95th percentile of frames.",
    ]

    def block(title: str, setting: dict) -> None:
        lines.extend(["", f"## {title}", ""])
        lines.append("| Coverage target | Rule | " + " | ".join(groups) + " |")
        lines.append("|---|---|" + "---|" * len(groups))
        for name, res in setting.items():
            for r in RULES:
                o = res["by_rule"][r]
                lines.append(f"| {name} | {r} | " + " | ".join(_cell(o[g]) for g in groups) + " |")

    block("Adaptive stopping", m["adaptive"])
    for k, setting in m["fixed"].items():
        block(f"Fixed K = {k}", setting)

    lines += ["", "## Bootstrap: accuracy among answers, logsum minus other rule, p.p. "
              "(95 % CI), adaptive stopping", "",
              "| Coverage target | vs | " + " | ".join(groups) + " |",
              "|---|---|" + "---|" * len(groups)]  # fmt: skip
    for name, res in m["adaptive"].items():
        for other, per in res["logsum_minus"].items():
            cells = [
                "—"
                if per[g]["diff"] is None
                else f"{100 * per[g]['diff']:+.1f} ({100 * per[g]['ci95'][0]:+.1f}…"
                f"{100 * per[g]['ci95'][1]:+.1f})"
                for g in groups
            ]
            lines.append(f"| {name} | {other} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Forced choice (no rejection): accuracy after K frames, %",
        "",
        "| K | Rule | " + " | ".join(groups) + " |",
        "|---|---|" + "---|" * len(groups),
    ]
    for k, per in m["forced"].items():
        for r in RULES:
            lines.append(f"| {k} | {r} | " + " | ".join(_pct(per[r][g]) for g in groups) + " |")
    return "\n".join(lines) + "\n"


COLORS = {"vote": "#52514e", "mean": "#2a78d6", "logsum": "#eb6834"}


def plot_curves(m: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=150, sharey=False)
    for ax, g in zip(axes, ("SNR >= 0", "-10..-2"), strict=True):
        for r in RULES:
            pts = m["curves"][r]
            ax.plot(
                [100 * p[g]["coverage"] for p in pts],
                [100 * p[g]["accuracy_answered"] for p in pts],
                color=COLORS[r], marker="o", markersize=3, linewidth=2, label=r,
            )  # fmt: skip
        ax.set_xlabel("Coverage (answered records), %", color=INK)
        ax.set_ylabel("Accuracy among answers, %", color=INK)
        ax.set_title(f"Adaptive stopping, {g} dB", color=INK, loc="left")
        style_axes(ax)
        ax.legend(frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyze-only", action="store_true", help="reuse saved metrics.json")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    out = output_dir() / "exp05"
    out.mkdir(parents=True, exist_ok=True)
    if not args.analyze_only:
        (out / "metrics.json").write_text(json.dumps(run(), indent=1))
    m = json.loads((out / "metrics.json").read_text())
    plot_curves(m, out / "coverage_accuracy.png")
    text = summary(m)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
