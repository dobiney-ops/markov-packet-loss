"""
Bursty Packet Loss Between Moving Robots: A Markov Chain Model Built from Data

Course       : Stochastic Process and Application (2026-2027-1), UESTC
Submitted by : Daniel Owusu Biney

What it does
  1. Simulates a wireless link between two robots: one packet every 10 ms, and a packet is
     lost when the signal-to-noise ratio (SNR) at that moment is below a threshold.
  2. Splits the 200,000 packets in half: the first half trains the models, the second tests them.
  3. Fits three models by counting transitions:
        M0  independent losses                       1 parameter  (p)
        M1  two-state Markov chain                   2 parameters (a, b)
        M2  second-order chain (state augmentation)  4 parameters
  4. Compares the models with the BIC (training half) and on the unseen test half.
  5. Repeats everything for 100 new random traces at each of five robot speeds.

Needs Python 3 with numpy, scipy and matplotlib (pip install numpy scipy matplotlib).
Run this file with Python. It takes well under a minute, prints every number used in the
report and saves Figures 1 to 4 as PNG files in the current folder.
In a sequence, 1 means the packet was lost (L) and 0 means it was received (R).
"""
import numpy as np
from scipy.special import j0
from scipy.stats import ncx2

LIGHT = 3e8            # speed of light, m/s
CARRIER = 2.4e9        # carrier frequency, Hz (Wi-Fi)
STEP = 0.010           # time between packets, s
MEAN_SNR = 15.0        # average SNR, dB
THRESHOLD = 5.2        # a packet is lost when the SNR is below this value, dB
WAVES = 64             # number of waves added together in Clarke's model
N = 200_000            # packets in one trace (about 33 minutes)
HALF = N // 2
PER_HOUR = 3600 / STEP
SPEEDS = [0.5, 1.0, 1.5, 3.0, 5.0]    # robot speeds, m/s
REPEATS = 100


# ---------------------------------------------------------------- 1. simulated link
def make_trace(speed, seed, n=N, block=2000):
    """SNR in dB and the 0/1 loss sequence for one random trace.

    Clarke's model: many waves reach the moving receiver from random directions. Each one is
    shifted in frequency by the movement, and the sum fades in and out (Rayleigh fading)."""
    rng = np.random.default_rng(seed)
    doppler = speed * CARRIER / LIGHT
    direction = rng.uniform(0, 2 * np.pi, WAVES)
    phase_1 = rng.uniform(0, 2 * np.pi, WAVES)
    phase_2 = rng.uniform(0, 2 * np.pi, WAVES)
    w = 2 * np.pi * doppler * np.cos(direction)

    # sum of cos(w t + phase) for every packet time t, worked out block by block for speed
    t_in = np.arange(block) * STEP
    t_start = np.arange(0, n, block) * STEP
    inside = np.exp(1j * np.outer(t_in, w))
    part_1 = inside @ np.exp(1j * (np.outer(w, t_start) + phase_1[:, None]))
    part_2 = inside @ np.exp(1j * (np.outer(w, t_start) + phase_2[:, None]))
    power = (part_1.real.T.ravel() ** 2 + part_2.real.T.ravel() ** 2) / WAVES   # average 1

    snr = MEAN_SNR + 10 * np.log10(power)
    return snr, (snr < THRESHOLD).astype(int)


# ---------------------------------------------------------------- 2. counting and fitting
def count(x):
    """Rows: state (previous, current) = RR, RL, LR, LL. Columns: next packet received, lost."""
    state = 2 * x[:-2] + x[1:-1]
    return np.bincount(2 * state + x[2:], minlength=8).reshape(4, 2).astype(float)


def fit(x):
    """Maximum-likelihood estimates: each probability is a ratio of two counts."""
    c2 = count(x)
    c1 = np.array([c2[0] + c2[2], c2[1] + c2[3]])      # current packet R, current packet L
    c0 = c1.sum(axis=0)
    p = c0[1] / c0.sum()                               # M0: P(lost)
    a = c1[0, 1] / c1[0].sum()                         # M1: P(next lost | current received)
    b = c1[1, 0] / c1[1].sum()                         # M1: P(next received | current lost)
    q = c2[:, 1] / c2.sum(axis=1)                      # M2: P(next lost | RR, RL, LR, LL)
    return p, a, b, q


def log_likelihoods(x, model):
    """Log-likelihood of sequence x under M0, M1 and M2 (the same packets for all three)."""
    p, a, b, q = model
    c = count(x)
    out = []
    for lost in ([p, p, p, p], [a, 1 - b, a, 1 - b], q):
        lost = np.array(lost)
        with np.errstate(divide="ignore", invalid="ignore"):
            out.append(np.nansum(c[:, 1] * np.log(lost) + c[:, 0] * np.log(1 - lost)))
    return np.array(out)


def bic(x, model):
    """-2 log-likelihood + (number of parameters) ln(n), on the data used for fitting."""
    n = len(x) - 2
    return -2 * log_likelihoods(x, model) + np.array([1, 2, 4]) * np.log(n)


# ---------------------------------------------------------------- 3. bursts in the data
def runs(x, value):
    """Lengths of all runs of `value` in x (value 1: bursts of losses, 0: gaps between them)."""
    edge = np.diff(np.concatenate(([0], (x == value).astype(int), [0])))
    return np.where(edge == -1)[0] - np.where(edge == 1)[0]


def prob_k_losses(x, k):
    """Share of positions where k packets in a row are all lost."""
    return np.clip(runs(x, 1) - k + 1, 0, None).sum() / (len(x) - k + 1)


def loss_after(x, n):
    """Loss rate of the packets sent n steps after a lost packet."""
    return x[n:][x[:-n] == 1].mean()


# ---------------------------------------------------------------- 4. what the models predict
def stationary_m2(q):
    """Long-run probabilities of RR, RL, LR, LL in the second-order chain."""
    P = np.zeros((4, 4))
    for s in range(4):
        P[s, 2 * (s % 2) + 1] = q[s]                   # (previous, current) -> (current, lost)
        P[s, 2 * (s % 2)] = 1 - q[s]                   # (previous, current) -> (current, received)
    A = np.vstack([P.T - np.eye(4), np.ones(4)])
    return np.linalg.lstsq(A, np.array([0, 0, 0, 0, 1.0]), rcond=None)[0]


def predictions(model):
    """Loss rate, mean burst, mean gap, P(k losses in a row) and outages per hour (>= 5 losses)."""
    p, a, b, q = model
    pi = a / (a + b)
    s = stationary_m2(q)
    m0 = dict(loss=p, burst=1 / (1 - p), gap=1 / p, run=lambda k: p ** k,
              outages=(1 - p) * p ** 5 * PER_HOUR)
    m1 = dict(loss=pi, burst=1 / b, gap=1 / a, run=lambda k: pi * (1 - b) ** (k - 1),
              outages=(1 - pi) * a * (1 - b) ** 4 * PER_HOUR)
    m2 = dict(loss=s[1] + s[3], burst=(s[1] + s[3]) / s[1], gap=(s[0] + s[2]) / s[2],
              run=lambda k: s[1] + s[3] if k == 1 else s[3] * q[3] ** (k - 2),
              outages=s[1] * q[1] * q[3] ** 3 * PER_HOUR)
    return m0, m1, m2


def exact_chain(speed):
    """Exact a and b for Rayleigh fading with a loss threshold (Zorzi and Rao, 2001, Sec. 3.1)."""
    F = 10 ** ((MEAN_SNR - THRESHOLD) / 10)            # fading margin
    rho = abs(j0(2 * np.pi * speed * CARRIER / LIGHT * STEP))
    theta = np.sqrt(2 / F / (1 - rho ** 2))
    Q = lambda u, v: ncx2.sf(v ** 2, 2, u ** 2)        # Marcum Q function
    loss = 1 - np.exp(-1 / F)
    b = (Q(theta, rho * theta) - Q(rho * theta, theta)) / (np.exp(1 / F) - 1)
    return loss * b / (1 - loss), b


# ---------------------------------------------------------------- 5. the results in the report
def analyse(speed, seed):
    """Fit on the first half of a trace, measure on the second half."""
    snr, x = make_trace(speed, seed)
    train, test = x[:HALF], x[HALF:]
    model = fit(train)
    p, a, b, q = model
    burst, gap = runs(test, 1), runs(test, 0)
    return dict(snr=snr[HALF:], test=test, model=model, a=a, b=b, lam=1 - a - b, one_over_b=1 / b,
                bic=bic(train, model), loglik=log_likelihoods(test, model) / (HALF - 2),
                loss=test.mean(), burst=burst.mean(), gap=gap.mean(),
                outages=(burst >= 5).sum() * PER_HOUR / HALF,
                run=np.array([prob_k_losses(test, k) for k in range(1, 11)]))


def middle95(values):
    return np.percentile(values, [2.5, 97.5])


def main():
    print("ONE TRACE AT 1.5 m/s (Sections 4.1 and 4.2, Table 1)")
    r = analyse(1.5, seed=2026)
    p, a, b, q = r["model"]
    print(f"  P = [[{1-a:.4f}, {a:.4f}], [{b:.4f}, {1-b:.4f}]]")
    print("  second-order chain, P(next lost | RR, RL, LR, LL) =", np.round(q, 4))
    m = predictions(r["model"])
    print(f"  {'':32s}{'data':>11s}{'M0':>11s}{'M1':>11s}{'M2':>11s}")
    for name, key, form in [("loss rate", "loss", ".4f"), ("mean burst length (packets)", "burst", ".3f"),
                            ("mean gap (packets)", "gap", ".2f"), ("outages of 50 ms or more / hour", "outages", ".1f")]:
        print(f"  {name:32s}{r[key]:11{form}}" + "".join(f"{i[key]:11{form}}" for i in m))
    for k in (5, 10):
        print(f"  {f'P({k} losses in a row)':32s}{r['run'][k-1]:11.2e}" + "".join(f"{i['run'](k):11.2e}" for i in m))
    print(f"  {'log-likelihood per test packet':32s}{'':11s}" + "".join(f"{v:11.4f}" for v in r["loglik"]))
    print(f"  {'BIC on the training half':32s}{'':11s}" + "".join(f"{v:11.0f}" for v in r["bic"]))
    test_bursts = runs(r["test"], 1)
    print(f"  bursts in the test half: {len(test_bursts)}, of which {(test_bursts >= 5).sum()} have 5 or more losses"
          f" and {(test_bursts >= 10).sum()} have 10 or more")

    P = np.array([[1 - a, a], [b, 1 - b]])
    print(f"  lambda = {1-a-b:.4f}, lambda^3 = {(1-a-b)**3:.4f}")
    print("  P^3 =", np.round(np.linalg.matrix_power(P, 3), 4).tolist())
    P5 = np.linalg.matrix_power(P, 5)
    print(f"  rows of P^5 differ by {abs(P5[0, 1] - P5[1, 1]):.5f}")
    t = r["test"]
    print("  data: loss rate 1, 2, 3 packets after a loss = "
          + ", ".join(f"{loss_after(t, n):.4f}" for n in (1, 2, 3)) + f"; overall {t.mean():.4f}")

    print("  time without news that is exceeded less than 0.1% of the time (Section 5):")
    for name, f in [("data", lambda k: prob_k_losses(t, k)), ("M0", m[0]["run"]), ("M1", m[1]["run"]), ("M2", m[2]["run"])]:
        k = next(k for k in range(1, 100) if f(k) < 0.001)
        print(f"    {name:5s}{k} losses in a row, {10 * k} ms")

    print(f"\n{REPEATS} NEW TRACES AT EACH SPEED (Section 4.3, Table 2)")
    sweep = {}
    for v in SPEEDS:
        rows = [analyse(v, seed=s) for s in range(1, REPEATS + 1)]
        g = {key: np.array([i[key] for i in rows]) for key in ("a", "b", "lam", "one_over_b", "loss", "burst", "outages", "run")}
        best = np.bincount([i["bic"].argmin() for i in rows], minlength=3)
        ea, eb = exact_chain(v)
        sweep[v] = g
        print(f"  {v} m/s, Doppler {v*CARRIER/LIGHT:.0f} Hz: loss {g['loss'].mean():.4f}, a {g['a'].mean():.4f}, b {g['b'].mean():.4f}, "
              f"burst data {g['burst'].mean():.3f}, 1/b {g['one_over_b'].mean():.3f}, lambda {g['lam'].mean():.4f}, "
              f"lowest BIC M0/M1/M2 {best.tolist()}")
        print(f"         exact formula: a {ea:.4f}, b {eb:.4f}, 1/b {1/eb:.3f}, lambda {1-ea-eb:.4f}")
        n = max(1, round(0.048 / (v * STEP)))          # about 5 cm of movement
        print(f"         loss rate {n * 10} ms after a loss ({100*v*STEP*n:.1f} cm of movement): "
              f"{np.mean([loss_after(i['test'], n) for i in rows]):.4f}")
    g = sweep[1.5]
    print(f"  at 1.5 m/s: outages per hour {g['outages'].mean():.0f} on average, and between 350 and 600 in "
          f"{((g['outages'] > 350) & (g['outages'] < 600)).sum()} of the {REPEATS} traces")
    print("  at 1.5 m/s: average P(k losses in a row), k = 1..10:", " ".join(f"{v:.2e}" for v in g["run"].mean(axis=0)))
    tests = [make_trace(1.5, s)[1][HALF:] for s in range(1, REPEATS + 1)]
    print("  at 1.5 m/s: average loss rate against the distance moved since a loss:",
          ", ".join(f"{1.5 * n:.1f} cm {np.mean([loss_after(x, n) for x in tests]):.3f}" for n in range(1, 9)))
    return r, m, sweep


# ---------------------------------------------------------------- 6. figures
def figures(r, m, sweep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch
    from matplotlib.path import Path
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9,
                         "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300})
    blue, red, grey = "#1F4E9E", "#B3261E", "#6B6B6B"
    figs = {}

    # Figure 1: the two-state chain
    fig, ax = plt.subplots(figsize=(4.6, 1.75))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 4.6), ylim=(0, 1.75), aspect="equal")
    ax.axis("off")
    y, rad, xr, xl = 0.88, 0.36, 1.45, 3.15
    for x0, face, text in ((xr, "#DCE8F7", "R\nreceived"), (xl, "#F8DEDC", "L\nlost")):
        ax.add_patch(Circle((x0, y), rad, fc=face, ec="black", lw=1.1))
        ax.text(x0, y, text, ha="center", va="center", linespacing=1.1)
    style = dict(arrowstyle="-|>", mutation_scale=11, lw=1.1, color="black", shrinkA=0, shrinkB=0)
    dx, dy = rad * np.cos(np.radians(38)), rad * np.sin(np.radians(38))
    ax.add_patch(FancyArrowPatch((xr + dx, y + dy), (xl - dx, y + dy), connectionstyle="arc3,rad=-0.28", **style))
    ax.add_patch(FancyArrowPatch((xl - dx, y - dy), (xr + dx, y - dy), connectionstyle="arc3,rad=-0.28", **style))
    ax.text((xr + xl) / 2, 1.49, r"$a$ = P(next lost | current received)", ha="center", va="center")
    ax.text((xr + xl) / 2, 0.27, r"$b$ = P(next received | current lost)", ha="center", va="center")
    for x0, side, text in ((xr, -1, r"$1-a$"), (xl, 1, r"$1-b$")):
        start = (x0 + side * rad * np.cos(np.radians(28)), y + rad * np.sin(np.radians(28)))
        end = (x0 + side * rad * np.cos(np.radians(28)), y - rad * np.sin(np.radians(28)))
        loop = Path([start, (x0 + side * 0.86, y + 0.42), (x0 + side * 0.86, y - 0.42), end],
                    [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
        ax.add_patch(FancyArrowPatch(path=loop, arrowstyle="-|>", mutation_scale=11, lw=1.1, color="black"))
        ax.text(x0 + side * 0.98, y, text, ha="center", va="center")
    figs["fig1_chain.png"] = fig

    # Figure 2: three seconds of the test half
    n = 300
    time, snr, lost = np.arange(n) * STEP, r["snr"][:n], r["test"][:n] == 1
    fig, ax = plt.subplots(figsize=(6.0, 2.05))
    ax.plot(time, snr, color=blue, lw=1.0, label="signal-to-noise ratio (SNR)")
    ax.axhline(THRESHOLD, color="black", lw=1.0, ls="--", label=f"loss threshold ({THRESHOLD} dB)")
    ax.plot(time[lost], snr[lost], "o", color=red, ms=4, label="lost packet")
    ax.set(xlabel="time (s)", ylabel="SNR (dB)", xlim=(-0.03, 3.03))
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 0.98), ncol=3)
    figs["fig2_trace.png"] = fig

    # Figure 3: probability of k losses in a row
    k = np.arange(1, 11)
    fig, ax = plt.subplots(figsize=(6.0, 2.45))
    ax.plot(k, [m[0]["run"](i) for i in k], "s--", color=grey, ms=4, lw=1.2)
    ax.plot(k, [m[1]["run"](i) for i in k], "^-", color=blue, ms=5, lw=1.2)
    ax.plot(k, [m[2]["run"](i) for i in k], "D-", color=red, ms=4, lw=1.2)
    ax.plot(k, sweep[1.5]["run"].mean(axis=0), "-", color="black", lw=1.2)
    ax.plot(k, r["run"], "o", color="black", ms=5)
    ax.set_yscale("log")
    ax.set(xlabel=r"number of losses in a row, $k$", ylabel=r"P($k$ losses in a row)", xticks=k, xlim=(0.7, 13.2), ylim=(1e-11, 1))
    ax.spines["bottom"].set_bounds(0.7, 10.3)
    ax.set_yticks([10.0 ** -i for i in range(0, 12, 2)])
    ax.minorticks_off()
    for value, up, text, color in ((r["run"][9], 4, "data", "black"), (m[2]["run"](10), 0, "M2 second-order", red),
                                   (m[1]["run"](10), -1, "M1 two-state", blue), (m[0]["run"](10), 0, "M0 independent", grey)):
        ax.annotate(text, (10, value), xytext=(8, up), textcoords="offset points", va="center", color=color)
    figs["fig3_runs.png"] = fig

    # Figure 4: effect of speed
    v_line = np.linspace(0.4, 5.2, 200)
    exact = np.array([exact_chain(v) for v in v_line])
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.15))
    for ax, key, line, label in ((axes[0], "burst", 1 / exact[:, 1], "mean burst length (packets)"),
                                 (axes[1], "lam", 1 - exact.sum(axis=1), r"memory, $\lambda = 1 - a - b$")):
        mean = np.array([sweep[v][key].mean() for v in SPEEDS])
        lo, hi = np.array([middle95(sweep[v][key]) for v in SPEEDS]).T
        ax.plot(v_line, line, "-", color=blue, lw=1.3, label="exact formula")
        ax.errorbar(SPEEDS, mean, yerr=[mean - lo, hi - mean], fmt="o", color="black", ms=4.5, lw=1.0, capsize=2.5,
                    label="simulated traces")
        ax.set(xlabel="robot speed (m/s)", ylabel=label, xlim=(0, 5.4), xticks=range(6))
    axes[0].axhline(1 / np.exp(-10 ** (-(MEAN_SNR - THRESHOLD) / 10)), color=grey, lw=1.2, ls="--", label="independent losses")
    axes[0].set_ylim(0.8, 4.4)
    axes[1].axhline(0, color=grey, lw=1.2, ls="--")
    axes[1].set_ylim(-0.08, 0.85)
    axes[0].legend(loc="upper right")
    figs["fig4_speed.png"] = fig

    for name, fig in figs.items():
        if name != "fig1_chain.png":
            fig.tight_layout(pad=0.3, w_pad=1.5)
        fig.savefig(name)
    return figs


if __name__ == "__main__":
    figures(*main())
