#!/usr/bin/env python3
"""Figures for the manuscript and supplement (PNG at 300 dpi + PDF).

Reads results/{cv_predictions.npz, benchmark_summary.json, diagnostics.json,
noise_stress.json}; writes results/figures/*.
"""
from __future__ import annotations
import json, pathlib, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specroomsim import photometry as ph, render as RN, validation as V  # noqa: E402
from specroomsim.photometry import SpectralGrid  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "results" / "figures"
FIG.mkdir(exist_ok=True, parents=True)
SENS = ("srgb", "broad", "rgb_plus")
LAB = {"srgb": "sRGB", "broad": "Broadband", "rgb_plus": "sRGB + 480 nm"}
COL = {"srgb": "#4C72B0", "broad": "#DD8452", "rgb_plus": "#55A868"}
EST = ("Linear-global", "Poly-global", "Ridge-regional", "MLP-global", "MLP-regional")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_concept():
    """Conceptual overview: benchmark pipeline (A) and nested scene-grouped validation (B)."""
    from matplotlib.patches import FancyBboxPatch, Rectangle
    fig = plt.figure(figsize=(7.4, 6.1))
    axA = fig.add_axes([0.0, 0.40, 1.0, 0.60]); axA.axis("off"); axA.set_xlim(0, 100); axA.set_ylim(0, 50)
    axB = fig.add_axes([0.0, 0.0, 1.0, 0.36]); axB.axis("off"); axB.set_xlim(0, 100); axB.set_ylim(0, 30)

    def box(ax, x, y, w, h, text, fc="#F2F2F2", ec="#555555", fs=7, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.15)

    def arrow(ax, x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#444444"))

    def flip(ax, x, y, text):
        ax.text(x, y, text, ha="center", va="center", fontsize=6.2, color="#8B0000", style="italic",
                bbox=dict(boxstyle="round,pad=0.25", fc="#FDECEC", ec="#C44E52", lw=0.7))

    axA.text(0, 49, "A  Benchmark pipeline", fontsize=9, fontweight="bold", va="top")
    box(axA, 1, 33, 17, 9, "Parametric rooms\n160 scenes x 10 views\n(sky, shading, controls,\neye pose per view)")
    box(axA, 24, 33, 16, 9, "SpecRoomSim\nspectral irradiance\nat the eye (10 nm)")
    box(axA, 46, 38, 17, 6, "Reference mEDI\n(CIE S 026)", fc="#E4F1E4")
    box(axA, 46, 28, 17, 8, "Sensor responses\nsRGB | broadband |\nsRGB + 480 nm", fc="#E4ECF7")
    box(axA, 69, 28, 14, 8, "Features\nglobal (3-4)\nregional (42-56)", fc="#E4ECF7")
    box(axA, 1, 12, 27, 11, "Estimators\nLinear-global | Poly-global |\nRidge-regional | MLP-global |\nMLP-regional", fc="#FFF3D6")
    box(axA, 34, 12, 27, 11, "Validation protocol\nnested scene-grouped CV (primary)\nvs stopping, tuning and split\nshortcuts (ablations)", fc="#FFF3D6")
    box(axA, 67, 12, 17, 11, "Metrics vs reference\nmedian, tail, RMSE,\n250 lx agreement,\nscene-level inference", fc="#FFF3D6")
    box(axA, 87, 12, 12, 11, "Sensor\nranking", fc="#E8DDF2", bold=True)
    arrow(axA, 18.5, 37.5, 23.5, 37.5); arrow(axA, 40.5, 38.5, 45.5, 40.5); arrow(axA, 40.5, 35.5, 45.5, 32.5)
    arrow(axA, 63.5, 32, 68.5, 32)
    axA.plot([76, 76, 14.5], [27.5, 25.4, 25.4], color="#444444", lw=0.9)          # features -> estimators (elbow)
    arrow(axA, 14.5, 25.4, 14.5, 23.5)
    arrow(axA, 28.5, 17.5, 33.5, 17.5); arrow(axA, 61.5, 17.5, 66.5, 17.5); arrow(axA, 84.5, 17.5, 86.5, 17.5)
    flip(axA, 14.5, 7.0, "estimator: sRGB vs broadband\norder changes")
    flip(axA, 47.5, 7.0, "protocol: unstable estimators\nchange sign; one split can mislead")
    flip(axA, 76.0, 7.0, "metric: median vs RMSE\ncan reorder sensors")
    flip(axA, 54.5, 46.5, "noise: narrow-channel benefit depends on photon budget")
    axA.text(99, 1.5, "red tags: where a ranking can flip", ha="right", fontsize=6.2, color="#8B0000", style="italic")

    axB.text(0, 29.5, "B  Nested scene-grouped validation (one outer fold shown; views of a scene always stay together)", fontsize=9, fontweight="bold", va="top")
    # 160 scenes drawn as 40 blocks of 4 scenes
    n = 40; w = 98 / n
    colours = {"test": "#C44E52", "val": "#E6A23C", "fit": "#4C72B0"}
    kinds = ["fit"] * 9 + ["test"] * 8 + ["fit"] * 11 + ["val"] * 6 + ["fit"] * 6
    for i, kd in enumerate(kinds):
        axB.add_patch(Rectangle((1 + i * w, 17), w * 0.88, 5, fc=colours[kd], ec="white", lw=0.4))
    axB.text(1, 24.3, "160 scenes (each block = 4 scenes), split into 5 outer folds of 32 scenes; repeated 3 times with new assignments", fontsize=7, va="bottom")
    for kd, x, txt in (("fit", 7, "Inner fit (102 scenes)\nfits the model"),
                       ("test", 30, "Outer test scenes (32)\nnever used for fitting,\nstopping or tuning"),
                       ("val", 75, "Inner validation (26 scenes)\nearly stopping and\nregularisation choice")):
        axB.add_patch(Rectangle((x - 3.3, 12.2), 2.2, 2.2, fc=colours[kd], ec="none"))
        axB.text(x - 0.4, 13.3, txt, fontsize=6.6, va="top", linespacing=1.15)
    axB.text(1, 3.2, "Outer training set = the other 128 scenes (inner fit + inner validation). The same folds are used for every sensor and estimator, so comparisons are paired; "
                    "inference is over the 160 scenes.", fontsize=6.6, va="center", wrap=True)
    save(fig, "fig0_concept")


def fig_sensitivities():
    g = SpectralGrid(5.0)
    wl = np.arange(380, 781, 2.0)
    smel = np.interp(wl, ph.WAVELENGTHS, ph.S_MEL)
    chan_col = {0: "#C44E52", 1: "#55A868", 2: "#4C72B0", 3: "#8172B2"}
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5), sharey=True)
    for ax, kind in zip(axs, SENS):
        S = RN.camera_sensitivities(SpectralGrid(1.0), kind)
        w1 = SpectralGrid(1.0).wl
        thr = np.trapezoid(S, w1, axis=1) if hasattr(np, "trapezoid") else np.trapz(S, w1, axis=1)
        names = ["R", "G", "B", "480"] if kind == "rgb_plus" else (["R", "G", "B"] if kind == "srgb" else ["R", "G", "B"])
        for i in range(S.shape[0]):
            ax.plot(w1, S[i], color=chan_col[i], lw=1.4, label=f"{names[i]} ({thr[i] / thr.max():.2f})")
        ax.plot(wl, smel * S.max(), color="k", ls="--", lw=1.0, label="s$_{mel}$ (scaled)")
        ax.set_title(LAB[kind], fontsize=9)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylim(0, 4.0)
        ax.legend(fontsize=6.5, frameon=False, loc="upper right", title="channel (rel. integral)", title_fontsize=6.5)
    axs[0].set_ylabel("Relative sensitivity")
    fig.tight_layout()
    save(fig, "fig1_sensitivities")


def scene_means(z, proto, sensor, est, R):
    y, sid = z["y"].astype(float), z["scene_id"]
    P = z[f"{proto}__{sensor}__{est}"][:R].astype(float)
    a = V.are(y[None, :], P)
    scenes = np.unique(sid)
    return np.array([[np.median(a[r][sid == s]) for s in scenes] for r in range(R)]).mean(0)


def fig_accuracy():
    z = np.load(RES / "cv_predictions.npz")
    R = int(z["repeats_done"])
    summ = json.load(open(RES / "benchmark_summary.json"))
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    pos, ticks, labels = 0.0, [], []
    for est in EST:
        for j, s in enumerate(SENS):
            v = scene_means(z, "clean", s, est, R)
            bp = ax.boxplot(v, positions=[pos + j * 0.8], widths=0.62, patch_artist=True, showfliers=False,
                            medianprops={"color": "k", "lw": 1.2}, whiskerprops={"lw": 0.8}, capprops={"lw": 0.8})
            bp["boxes"][0].set(facecolor=COL[s], alpha=0.85, lw=0.8)
            ax.scatter(pos + j * 0.8, np.percentile(v, 95), s=0)  # keep axis range stable
        ticks.append(pos + 0.8)
        labels.append(est)
        pos += 3.6
    base = [r for r in summ["tables"]["accuracy_clean"] if r["estimator"] == "Constant-DER"][0]["scene_median_of_medians"]
    ax.axhline(base, color="grey", ls=":", lw=1.0)
    ax.text(pos - 3.0, base * 1.08, "constant-DER baseline (median)", fontsize=7, color="grey", ha="right")
    ax.set_yscale("log")
    ax.set_xticks(ticks); ax.set_xticklabels(labels)
    ax.set_ylabel("Scene median absolute\nrelative error (160 scenes)")
    for s in SENS:
        ax.bar(0, 0, color=COL[s], label=LAB[s])
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    save(fig, "fig2_accuracy")


def fig_protocols():
    tab = json.load(open(RES / "benchmark_summary.json"))["tables"]["protocol_ablation"]
    protos = ["clean", "grouped-default", "view-matched", "view-stop", "view-all"]
    plab = {"clean": "Clean", "grouped-default": "Grouped\ndefault", "view-matched": "View\nmatched", "view-stop": "sklearn\nstop", "view-all": "sklearn\n+ split"}
    ests = ["Linear-global", "MLP-global", "MLP-regional"]
    fig, axs = plt.subplots(1, 3, figsize=(7.8, 3.0), sharey=False)
    for ax, est in zip(axs, ests):
        rows = {r["protocol"]: r for r in tab if r["estimator"] == est}
        xs = [i for i, p in enumerate(protos) if p in rows]
        for off, (pair, c, lab) in zip((-0.12, 0.12), ((("srgb-rgb_plus"), COL["rgb_plus"], "sRGB vs sRGB + 480 nm"),
                                                         (("srgb-broad"), COL["broad"], "sRGB vs broadband"))):
            m = [rows[protos[i]][f"{pair}_mean"] for i in xs]
            lo = [rows[protos[i]][f"{pair}_lo"] for i in xs]
            hi = [rows[protos[i]][f"{pair}_hi"] for i in xs]
            ax.errorbar(np.array(xs) + off, m, yerr=[np.array(m) - lo, np.array(hi) - m], fmt="o", color=c, ms=4,
                        capsize=2, lw=1.1, label=lab)
        ax.axhline(0, color="k", lw=0.7)
        # label only the protocols that exist for this estimator (Linear-global has no stopping rule)
        ax.set_xticks(xs); ax.set_xticklabels([plab[protos[i]] for i in xs], fontsize=6.0)
        ax.set_xlim(-0.5, len(protos) - 0.5)
        ax.set_title(est, fontsize=9)
    axs[0].set_ylabel("Paired scene difference in median ARE\n(positive: second sensor better)")
    axs[0].legend(frameon=False, fontsize=6.5, loc="best")
    fig.tight_layout()
    save(fig, "fig3_protocols")


def fig_learning_and_novelty():
    dg = json.load(open(RES / "diagnostics.json"))
    lc = dg["C_learning_curve"]
    sizes = lc["n_train_scenes"]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5), sharey=True)
    sty = {"MLP-global": ("#55A868", "-", "o"), "MLP-regional": ("#C44E52", "-", "s"),
           "MLP-regional (L2 alpha=3)": ("#C44E52", "--", "^")}
    for ax, s in zip(axs, SENS):
        for arm, (c, ls, mk) in sty.items():
            vals = [lc["results"][s][arm][str(n)]["scene_median_of_medians"] for n in sizes]
            ax.plot(sizes, vals, color=c, ls=ls, marker=mk, ms=4, lw=1.2, label=arm.replace("alpha=3", "$\\alpha$=3"))
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xticks(sizes); ax.set_xticklabels([str(n) for n in sizes])
        ax.set_title(LAB[s], fontsize=9); ax.set_xlabel("Training scenes")
    axs[0].set_ylabel("Scene median ARE")
    axs[0].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig4_learning_curve")


def fig_noise():
    nz = json.load(open(RES / "noise_stress.json"))
    conds = nz["conditions"]
    fig, axs = plt.subplots(2, 5, figsize=(7.6, 4.1), sharex=True)
    xl = ["free", "100", "25"]
    for ri, pol in enumerate(("shared", "equalised")):
        for ci, est in enumerate(EST):
            ax = axs[ri, ci]
            for s in SENS:
                ys, es = [], []
                free = [c for c in conds if c["sensor"] == s and c["policy"] == "none"][0]["metrics"][est]["scene_median_of_medians"]
                ys.append(free); es.append(0)
                for snr in ("100", "25"):
                    v = [c["metrics"][est]["scene_median_of_medians"] for c in conds
                         if c["sensor"] == s and c["policy"] == pol and c["snr"] == snr]
                    ys.append(np.mean(v)); es.append(np.std(v, ddof=1) if len(v) > 1 else 0)
                ax.errorbar(range(3), ys, yerr=es, color=COL[s], marker="o", ms=3.5, lw=1.1, capsize=2, label=LAB[s])
            ax.set_xticks(range(3)); ax.set_xticklabels(xl, fontsize=7)
            ax.set_xlim(-0.3, 2.3)
            ax.set_ylim(0, None)
            ax.tick_params(axis="y", labelsize=7)
            if ri == 0:
                ax.set_title(est, fontsize=8.5)
            if ri == 1:
                ax.set_xlabel("Peak SNR", fontsize=7)
            if ci == 0:
                ax.set_ylabel(f"{'Shared exposure' if pol == 'shared' else 'Throughput-equalised'}\nscene median ARE", fontsize=7.5)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig5_noise")


def fig_supp_scatter():
    z = np.load(RES / "cv_predictions.npz")
    R = int(z["repeats_done"])
    y = z["y"].astype(float)
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6), sharex=True, sharey=True)
    for ax, est in zip(axs, ("Linear-global", "MLP-global", "MLP-regional")):
        p = z[f"clean__rgb_plus__{est}"][0].astype(float)
        ax.scatter(y, np.maximum(p, 1), s=3, alpha=0.4, color=COL["rgb_plus"], lw=0)
        ax.plot([5, 3e4], [5, 3e4], "k--", lw=0.7)
        ax.axvline(250, color="grey", ls=":", lw=0.8); ax.axhline(250, color="grey", ls=":", lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(est + " (sRGB + 480 nm)", fontsize=8)
        ax.set_xlabel("Reference mEDI (lx)")
    axs[0].set_ylabel("Out-of-fold prediction (lx)")
    fig.tight_layout()
    save(fig, "figS_scatter")


if __name__ == "__main__":
    fig_concept()
    fig_sensitivities()
    for f in (fig_accuracy, fig_protocols, fig_learning_and_novelty, fig_noise, fig_supp_scatter):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:  # missing inputs are reported, not fatal
            print("skipped", f.__name__, "-", repr(e))
