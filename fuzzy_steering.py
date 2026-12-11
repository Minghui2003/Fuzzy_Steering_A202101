"""Mamdani fuzzy steering controller - KKMM4843 Fuzzy Model Assignment (Set #1).

Ming Hui, A202101
Inputs: distance to obstacle (0-50 m), vehicle speed (0-120 km/h)
Output: steering angle (0-40 deg), 0 = straight, + = right, - = left
AND = min, implication = min, aggregation = max, centroid defuzzification.

    python fuzzy_steering.py                            # worked example, 18 m / 66 km/h
    python fuzzy_steering.py --distance 10 --speed 40
    python fuzzy_steering.py --batch
"""
import argparse
import csv
import json
import os
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  needed for 3d projection on older matplotlib

AVOID_SIDE = 1  # +1 steer right, -1 steer left
GRID_STEP = 0.01
DISCRETE_STEP = 5  # sample step for the hand-calculation table
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figures")
LOG_DIR = os.path.join(BASE_DIR, "results")
COLORS = ["#E58FA6", "#8FB98B", "#8FA8D8", "#C9A0DC", "#E8B36B"]
INK = "#3A3A40"
RED = "#E3001B"  # highlight colour for inputs/output of the current run
STAR = "#FFD400"  # yellow star, stands out on the RdPu colour maps
LABEL_BOX = dict(boxstyle="round,pad=0.35", fc="white", ec=RED, lw=1.2)

DISTANCE = {"name": "Distance to obstacle", "unit": "m", "range": (0, 50), "terms": {
    "Very Near": ("trap", (0, 0, 5, 15)),
    "Near":      ("tri",  (5, 15, 25)),
    "Medium":    ("tri",  (15, 25, 35)),
    "Far":       ("trap", (25, 35, 50, 50)),
}}
SPEED = {"name": "Vehicle speed", "unit": "km/h", "range": (0, 120), "terms": {
    "Slow":     ("trap", (0, 0, 30, 60)),
    "Moderate": ("tri",  (30, 60, 90)),
    "Fast":     ("trap", (60, 90, 120, 120)),
}}
STEERING = {"name": "Steering angle", "unit": "deg", "range": (0, 40), "terms": {
    "Straight": ("trap", (0, 0, 2, 8)),
    "Slight":   ("tri",  (2, 10, 18)),
    "Moderate": ("tri",  (12, 20, 28)),
    "Sharp":    ("trap", (22, 30, 40, 40)),
}}

# Fast is capped at Moderate - a sharp turn at high speed risks skidding/rollover
RULES = [
    ("Very Near", "Slow", "Sharp"),
    ("Very Near", "Moderate", "Sharp"),
    ("Very Near", "Fast", "Moderate"),
    ("Near", "Slow", "Moderate"),
    ("Near", "Moderate", "Sharp"),
    ("Near", "Fast", "Moderate"),
    ("Medium", "Slow", "Slight"),
    ("Medium", "Moderate", "Moderate"),
    ("Medium", "Fast", "Moderate"),
    ("Far", "Slow", "Straight"),
    ("Far", "Moderate", "Straight"),
    ("Far", "Fast", "Slight"),
]


def trimf(x, p):
    a, b, c = p
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    if b > a:
        m = (x > a) & (x < b)
        y[m] = (x[m] - a) / (b - a)
    if c > b:
        m = (x >= b) & (x < c)
        y[m] = (c - x[m]) / (c - b)
    y[x == b] = 1.0
    return y


def trapmf(x, p):
    a, b, c, d = p
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    if b > a:
        m = (x > a) & (x < b)
        y[m] = (x[m] - a) / (b - a)
    y[(x >= b) & (x <= c)] = 1.0
    if d > c:
        m = (x > c) & (x < d)
        y[m] = (d - x[m]) / (d - c)
    return y


def mf(x, term):
    kind, params = term
    return trimf(x, params) if kind == "tri" else trapmf(x, params)


def mu_at(x, term):
    return float(mf(np.array([x]), term)[0])


def fuzzify(value, var):
    value = float(np.clip(value, *var["range"]))
    return {name: mu_at(value, term) for name, term in var["terms"].items()}


def clip_and_aggregate(per_term, y):
    clipped = {t: np.minimum(w, mf(y, STEERING["terms"][t])) for t, w in per_term.items()}
    agg = np.zeros_like(y)
    for c in clipped.values():
        agg = np.maximum(agg, c)
    return clipped, agg


def centroid(y, mu):
    total = mu.sum()
    return float((y * mu).sum() / total) if total > 0 else 0.0


def evaluate(distance, speed):
    mu_d = fuzzify(distance, DISTANCE)
    mu_v = fuzzify(speed, SPEED)

    rules = []
    per_term = {t: 0.0 for t in STEERING["terms"]}
    for i, (dt, st, ot) in enumerate(RULES, start=1):
        w = min(mu_d[dt], mu_v[st])
        rules.append({"rule": i, "distance": dt, "speed": st, "steer": ot,
                      "mu_d": mu_d[dt], "mu_v": mu_v[st], "strength": w})
        per_term[ot] = max(per_term[ot], w)

    lo, hi = STEERING["range"]
    y = np.arange(lo, hi + GRID_STEP, GRID_STEP)
    clipped, agg = clip_and_aggregate(per_term, y)
    y_disc = np.arange(lo, hi + 1e-9, DISCRETE_STEP)
    _, agg_disc = clip_and_aggregate(per_term, y_disc)

    return {"distance": distance, "speed": speed, "mu_d": mu_d, "mu_v": mu_v,
            "rules": rules, "per_term": per_term, "y": y, "clipped": clipped, "agg": agg,
            "angle": AVOID_SIDE * centroid(y, agg),
            "y_disc": y_disc, "agg_disc": agg_disc,
            "angle_disc": AVOID_SIDE * centroid(y_disc, agg_disc)}


def describe_mf(x, name, term):
    kind, p = term
    mu = mu_at(x, term)
    a, b = p[0], p[1]
    if a < x < b:
        return f"mu_{name}({x:g}) = ({x:g} - {a})/({b} - {a}) = {mu:.3f}"
    if kind == "tri":
        c = p[2]
        if b <= x < c:
            return f"mu_{name}({x:g}) = ({c} - {x:g})/({c} - {b}) = {mu:.3f}"
    else:
        c, d = p[2], p[3]
        if b <= x <= c:
            return f"mu_{name}({x:g}) = 1 (flat top {b}..{c})"
        if c < x < d:
            return f"mu_{name}({x:g}) = ({d} - {x:g})/({d} - {c}) = {mu:.3f}"
    return f"mu_{name}({x:g}) = 0"


def print_report(r):
    line = "=" * 70
    print(line)
    print(f" FIS STEERING  |  distance = {r['distance']} m   speed = {r['speed']} km/h")
    print(line)

    print("\n[1] FUZZIFICATION")
    for var, x in ((DISTANCE, r["distance"]), (SPEED, r["speed"])):
        print(f"  {var['name']} = {x} {var['unit']}")
        for t, d in var["terms"].items():
            print(f"     {t:<10} {d[0]}{d[1]!s:<22} {describe_mf(x, t.replace(' ', ''), d)}")

    print("\n[2] INFERENCE  (AND = min, implication = min / clip, aggregation = max)")
    print(f"  {'Rule':<5}{'IF distance':<13}{'AND speed':<12}{'THEN steer':<12}{'strength'}")
    for f in r["rules"]:
        tag = "  <-- fires" if f["strength"] > 0 else ""
        print(f"  R{f['rule']:<4}{f['distance']:<13}{f['speed']:<12}{f['steer']:<12}"
              f"min({f['mu_d']:.2f}, {f['mu_v']:.2f}) = {f['strength']:.3f}{tag}")
    print("\n  Clip level of each output set (max over rules with the same consequent):")
    for t, w in r["per_term"].items():
        print(f"     {t:<10} {w:.3f}")

    print("\n[3] DEFUZZIFICATION  (centroid: y* = sum(y*mu) / sum(mu))")
    yd, ad = r["y_disc"], r["agg_disc"]
    print(f"  Hand-calculation table, sampled every {DISCRETE_STEP} deg:")
    print("     y   : " + " ".join(f"{v:6.0f}" for v in yd))
    print("   mu(y) : " + " ".join(f"{v:6.3f}" for v in ad))
    num = " + ".join(f"{v:g}({m:.3f})" for v, m in zip(yd, ad) if m > 0)
    print(f"  y* = [{num}]")
    print(f"     / {ad.sum():.3f} = {(yd * ad).sum():.3f} / {ad.sum():.3f} "
          f"= {abs(r['angle_disc']):.2f} deg")
    print(f"\n  Continuous centroid (step {GRID_STEP} deg): {r['angle']:+.2f} deg")
    if r["angle"] > 0.5:
        side = "RIGHT"
    elif r["angle"] < -0.5:
        side = "LEFT"
    else:
        side = "STRAIGHT"
    print(f"\n  >>> STEERING COMMAND: {r['angle']:+.2f} deg  ({side})")
    print(line)


def style_axes(ax, title, xlabel):
    ax.set_title(title, fontsize=11, color=INK, pad=8)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel("Membership degree  μ", color=INK)
    ax.set_ylim(-0.02, 1.1)
    ax.grid(alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save(fig, filename):
    path = os.path.join(FIG_DIR, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_membership(r):
    fig, axes = plt.subplots(3, 1, figsize=(8, 9))
    out = abs(r["angle"])
    marks = ((r["distance"], "d"), (r["speed"], "v"), (out, "output"))
    for ax, var, (xm, tag) in zip(axes, (DISTANCE, SPEED, STEERING), marks):
        x = np.linspace(*var["range"], 1000)
        for (t, d), col in zip(var["terms"].items(), COLORS):
            yv = mf(x, d)
            ax.plot(x, yv, color=col, lw=2.2, label=f"{t} {d[1]}")
            ax.fill_between(x, yv, color=col, alpha=0.12)
            m = mu_at(xm, d)
            if var is not STEERING and m > 0:
                ax.plot([xm], [m], "o", color=col, ms=9, mec=INK, mew=1.2, zorder=6)
                ax.annotate(f"μ = {m:.2f}", (xm, m), textcoords="offset points", xytext=(8, 4),
                            fontsize=8.5, weight="bold", color=INK,
                            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=1.2))
        ax.axvline(xm, color=RED, lw=1.8, ls="--", zorder=5)
        value = f"{xm:.2f}" if var is STEERING else f"{xm:g}"
        ax.annotate(f"{tag} = {value} {var['unit']}", (xm, 1.05), ha="center", va="center",
                    fontsize=9, weight="bold", color=RED, bbox=LABEL_BOX, zorder=7)
        style_axes(ax, var["name"], f"{var['name']} ({var['unit']})")
        ax.set_ylim(-0.02, 1.15)
        ax.legend(fontsize=7.5, loc="center right", frameon=False)
    return save(fig, "fig1_membership_functions.png")


def plot_aggregation(r):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = r["y"]
    for (t, d), col in zip(STEERING["terms"].items(), COLORS):
        ax.plot(y, mf(y, d), color=col, lw=1.2, ls="--", alpha=0.7)
        if r["per_term"][t] > 0:
            ax.plot(y, r["clipped"][t], color=col, lw=1.6,
                    label=f"{t} clipped at {r['per_term'][t]:.2f}")
    ax.fill_between(y, r["agg"], color="#E58FA6", alpha=0.35, label="Aggregated output")
    ax.plot(y, r["agg"], color=INK, lw=1.4)
    c = abs(r["angle"])
    ax.axvline(c, color=RED, lw=2.5, zorder=5, label=f"Centroid y* = {c:.2f}°")
    ax.plot([c], [0], "^", color=RED, ms=12, mec=INK, clip_on=False, zorder=6)
    # keep the label inside the plot when the centroid is near either end
    right = c > 30
    ax.annotate(f"OUTPUT\ncentroid = {c:.2f}°", (c, 0.85), xytext=(-12 if right else 12, 0),
                textcoords="offset points", ha="right" if right else "left", va="center",
                color=RED, fontsize=10, weight="bold", bbox=LABEL_BOX, zorder=7,
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.5))
    style_axes(ax, f"Implication + aggregation (d = {r['distance']} m, v = {r['speed']} km/h)",
               "Steering angle (deg, magnitude)")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    return save(fig, "fig2_aggregation_centroid.png")


def compute_surface(nd=51, nv=49):
    d = np.linspace(*DISTANCE["range"], nd)
    v = np.linspace(*SPEED["range"], nv)
    Z = np.zeros((nv, nd))
    for i, vi in enumerate(v):
        for j, dj in enumerate(d):
            Z[i, j] = evaluate(dj, vi)["angle"]
    return d, v, Z


def run_label(r):
    return f"d = {r['distance']:g} m, v = {r['speed']:g} km/h\nsteering = {r['angle']:+.2f}°"


def plot_surface(d, v, Z, r):
    D, V = np.meshgrid(d, v)
    fig = plt.figure(figsize=(8, 6))
    # computed_zorder=False so the marker is drawn on top instead of hidden by the surface
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    surf = ax.plot_surface(D, V, Z, cmap="RdPu", edgecolor="none", alpha=0.85, zorder=1)
    fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1, label="Steering (deg)")
    x0, y0, z0 = r["distance"], r["speed"], r["angle"]
    zmin = Z.min()
    ax.plot([x0, x0], [y0, y0], [zmin, z0], color=RED, lw=2, ls="--", zorder=10)
    ax.plot([x0], [y0], [zmin], "o", color=RED, ms=5, zorder=10)
    ax.scatter([x0], [y0], [z0], marker="*", s=420, color=STAR, edgecolors=INK,
               linewidths=1.2, depthshade=False, zorder=11)
    ax.text(x0, y0, z0 + 9, run_label(r), color=RED, fontsize=9, weight="bold",
            ha="center", bbox=LABEL_BOX, zorder=12)
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Speed (km/h)")
    ax.set_zlabel("Steering (deg)")
    ax.set_title("Control surface: steering = f(distance, speed)", color=INK)
    ax.view_init(elev=28, azim=-130)
    return save(fig, "fig3_control_surface_3d.png")


def plot_heatmap_and_curves(d, v, Z, r):
    x0, y0, z0 = r["distance"], r["speed"], r["angle"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    im = a1.contourf(d, v, Z, levels=20, cmap="RdPu")
    a1.contour(d, v, Z, levels=8, colors="white", linewidths=0.5)
    fig.colorbar(im, ax=a1, label="Steering (deg)")
    a1.axvline(x0, color=RED, lw=1, ls="--")
    a1.axhline(y0, color=RED, lw=1, ls="--")
    a1.plot([x0], [y0], "*", color=STAR, ms=20, mec=INK, mew=1.2, zorder=5)
    # place labels towards the middle of the plot so they never fall off the edge
    left = x0 > 25
    a1.annotate(run_label(r), (x0, y0), xytext=(x0 - 8 if left else x0 + 8, y0 - 35 if y0 > 60 else y0 + 30),
                ha="right" if left else "left", color=RED, fontsize=8.5, weight="bold", bbox=LABEL_BOX,
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.5))
    a1.set_xlabel("Distance (m)")
    a1.set_ylabel("Speed (km/h)")
    a1.set_title("Control surface (top view)", color=INK)

    for vs, col in zip((20, 50, 75, 100), COLORS):
        a2.plot(d, [evaluate(x, vs)["angle"] for x in d], color=col, lw=2, label=f"v = {vs} km/h")
    a2.plot(d, [evaluate(x, y0)["angle"] for x in d], color=RED, lw=2.4, ls="--",
            label=f"v = {y0:g} km/h (this run)")
    a2.plot([x0], [z0], "*", color=STAR, ms=18, mec=INK, mew=1.2, zorder=5)
    a2.annotate(f"{z0:+.2f}° at {x0:g} m", (x0, z0), xytext=(-14 if left else 14, 14),
                textcoords="offset points", ha="right" if left else "left", color=RED, fontsize=9, weight="bold", bbox=LABEL_BOX,
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.5))
    a2.set_xlabel("Distance to obstacle (m)")
    a2.set_ylabel("Steering angle (deg)")
    a2.set_title("Response curves at fixed speed", color=INK)
    a2.grid(alpha=0.3, ls="--")
    a2.legend(frameon=False, fontsize=8)
    a2.spines["top"].set_visible(False)
    a2.spines["right"].set_visible(False)
    return save(fig, "fig4_heatmap_response_curves.png")


def log_run(r, note=""):
    os.makedirs(LOG_DIR, exist_ok=True)
    active = [f"R{f['rule']}({f['strength']:.2f})" for f in r["rules"] if f["strength"] > 0]
    entry = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "distance": r["distance"], "speed": r["speed"],
        "mu_distance": {k: round(x, 4) for k, x in r["mu_d"].items()},
        "mu_speed": {k: round(x, 4) for k, x in r["mu_v"].items()},
        "active_rules": active,
        "angle": round(r["angle"], 3), "angle_discrete": round(r["angle_disc"], 3),
        "note": note,
    }

    json_path = os.path.join(LOG_DIR, "run_log.json")
    data = []
    if os.path.exists(json_path):
        try:
            with open(json_path) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            pass
    data.append(entry)
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)

    csv_path = os.path.join(LOG_DIR, "run_log.csv")
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["time", "distance_m", "speed_kmh",
                        *[f"mu_d_{k}" for k in DISTANCE["terms"]],
                        *[f"mu_v_{k}" for k in SPEED["terms"]],
                        "active_rules", "steering_deg", "note"])
        w.writerow([entry["time"], r["distance"], r["speed"],
                    *[f"{x:.3f}" for x in r["mu_d"].values()],
                    *[f"{x:.3f}" for x in r["mu_v"].values()],
                    " ".join(active), f"{r['angle']:.2f}", note])


TEST_CASES = [
    (18, 66, "Worked example"),
    (3, 20, "Obstacle very close, slow"),
    (8, 100, "Very close at high speed (stability cap)"),
    (20, 50, "Mid distance, moderate speed"),
    (30, 20, "Medium-far, slow"),
    (45, 110, "Far, fast"),
    (48, 30, "Far, slow (keep straight)"),
]


def main():
    ap = argparse.ArgumentParser(description="Fuzzy steering FIS (Set #1, A202101)")
    ap.add_argument("--distance", type=float, default=18.0, help="distance to obstacle in m (0-50)")
    ap.add_argument("--speed", type=float, default=66.0, help="vehicle speed in km/h (0-120)")
    ap.add_argument("--batch", action="store_true", help="run the standard test-case table")
    ap.add_argument("--note", default="", help="note to store in the run log")
    ap.add_argument("--no-plots", action="store_true", help="skip figure generation")
    args = ap.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)

    if args.batch:
        print(f"{'distance':>9} {'speed':>7} {'steering':>9}  active rules")
        for d, v, note in TEST_CASES:
            r = evaluate(d, v)
            log_run(r, note)
            act = ", ".join(f"R{f['rule']}" for f in r["rules"] if f["strength"] > 0)
            print(f"{d:>7} m {v:>4} km/h {r['angle']:>+7.2f}°  {act}   ({note})")
        print(f"\nLogged to {LOG_DIR}")
        return

    r = evaluate(args.distance, args.speed)
    print_report(r)
    log_run(r, args.note)
    if not args.no_plots:
        print("\nGenerating figures (the control surface takes a few seconds)...")
        paths = [plot_membership(r), plot_aggregation(r)]
        d, v, Z = compute_surface()
        paths += [plot_surface(d, v, Z, r), plot_heatmap_and_curves(d, v, Z, r)]
        for p in paths:
            print("  saved", p)
    print(f"Run log: {os.path.join(LOG_DIR, 'run_log.csv')}")


if __name__ == "__main__":
    main()
