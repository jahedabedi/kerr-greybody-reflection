"""Letter Fig. 1 (v12): why the far-tail scale T_inf is set by the branch points r = +-ia.  Combines the former Letter
Fig. 1 (letter_fig_branchpoint.py, panels d, e) with the explanatory figure (fig_intuition_branchpoint.py, panels a-c, f).

Top row, the idea.
(a) Two Poschl-Teller barriers V0 sech^2(x/w) and their nearest singularities in the complex x plane, depth d = pi w/2.
(b) Their exact reflectivity: 1 - Gamma -> const x exp(-4 omega d).
(c) Black holes: Im r_* of a point is a sum of angles, Im ln(r - r_+-).  Schwarzschild: r = 0 seen from r_+ under pi,
    depth 2 pi M = 1/(4 T_H).  Kerr (j = 0.9, to scale): r = -ia, depth a + A theta_+ - B theta_- = M D(j).
Bottom row, the Kerr mechanism (j = 0.9, M = 1).
(d) Lower complex r plane: curves Im r_* = -h; r = -ia is a saddle of Im r_* (dr_*/dr = 0).
(e) Complex r_* plane: the scattering contour can be lowered only down to the image of r = -ia, depth M D(j); the
    thermal depth 1/(4 T_H) is the image of the horizon interior and carries no singularity.
(f) Depth against spin: M D(j) (circles: far-tail slopes measured at 2M omega = 700-1000) and 1/(4 T_H) = pi A.
Input: calculations/data/kerr_far_tail_window.csv. Output: fig1.pdf
Usage: python calculations/letter_fig_mechanism.py   (~5 s)
"""
import csv
import sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Arc
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE))
from figstyle import apply_figure_style, panel_letter
C_BP, C_TH, C_G1, C_G2, C_SUP = "#08306b", "#b35806", "0.15", "0.55", "0.6"
BLUES = ["#9ecae1", "#6baed6", "#3182bd", "#08519c"]
FS = 6.2                                                     # annotation font size

def kerr(j):                                                 # M = 1
    a = j; b = np.sqrt(1-j*j); rp, rm = 1+b, 1-b; A = (rp**2+a**2)/(rp-rm); B = (rm**2+a**2)/(rp-rm)
    thp = np.pi-np.arctan2(a, rp); thm = np.pi-np.arctan2(a, rm)
    return dict(a=a, b=b, rp=rp, rm=rm, A=A, B=B, thp=thp, thm=thm, depth=a+A*thp-B*thm, thermal=np.pi*A)

def pt_reflectivity(om, V0, w):                              # exact; psi'' + (om^2 - V0 sech^2(x/w)) psi = 0, 4 V0 w^2 > 1
    q = 0.5*np.pi*np.sqrt(4*V0*w*w-1)
    return np.cosh(q)**2/(np.sinh(np.pi*om*w)**2+np.cosh(q)**2)

J = 0.9; K = kerr(J)
X = lambda r: r+K["A"]*np.log(r-K["rp"])-K["B"]*np.log(r-K["rm"])      # exterior continuation, Im r < 0
D = K["depth"]; XB = X(-1j*K["a"]+0j); DTH = K["thermal"]
assert abs(XB.imag+D) < 1e-12 and abs(D-(1.5*np.pi+J+np.arccos(J)/K["b"])) < 1e-12
SUB = [3.4, 4.6, 5.5, 6.2]; SUP = [7.0, 7.6, 8.4]

def panel_toy(ax):
    x = np.linspace(-8, 8, 801); H = 1.25
    for w, col in ((1.0, C_G1), (2.0, C_G2)):
        ax.fill_between(x, 0, H/np.cosh(x/w)**2, color=col, alpha=0.10, lw=0); ax.plot(x, H/np.cosh(x/w)**2, color=col, lw=1.0)
        d = np.pi*w/2; ax.plot([0, 0], [0, -d], ":", color=col, lw=0.8); ax.plot(0, -d, "*", ms=9, color=col, mec="w", mew=0.4, zorder=5)
    ax.axhline(0, color="k", lw=1.5, zorder=4)
    xs = np.linspace(-7.6, -3.4, 300); ax.plot(xs, 1.9+0.13*np.sin(2*np.pi*xs/0.8), color="0.3", lw=0.6)
    ax.annotate("", xy=(-2.6, 1.9), xytext=(-3.4, 1.9), arrowprops=dict(arrowstyle="-|>", color="0.3", lw=0.6))
    ax.text(-2.3, 1.9, r"$\omega^2\gg V$", fontsize=FS, va="center", color="0.25")
    ax.text(7.8, 1.25, "$V$, narrow", color=C_G1, fontsize=FS, ha="right"); ax.text(7.8, 0.55, "$V$, wide", color=C_G2, fontsize=FS, ha="right")
    ax.text(-7.8, 0.12, "real $x$", fontsize=FS, va="bottom")
    ax.text(-7.8, -0.35, "complex $x$:\nsingularities\nof $V$", fontsize=FS, va="top")
    ax.text(0.6, -np.pi/2, r"$d_1$", fontsize=FS+0.5, color=C_G1, va="center"); ax.text(0.6, -np.pi, r"$d_2=2d_1$", fontsize=FS+0.5, color=C_G2, va="center")
    ax.set_xlim(-8, 8); ax.set_ylim(-3.6, 2.3); ax.set_yticks([-3, -2, -1, 0]); ax.set_xticks([-6, 0, 6])
    ax.set_xlabel(r"Re$\,x$", labelpad=1); ax.set_ylabel(r"Im$\,x$", labelpad=1)
    ax.set_title("Barrier and hidden singularity", loc="left")

def panel_toy_tail(ax):
    om = np.linspace(0.02, 6, 400)
    for w, col, lab, pos in ((1.0, C_G1, r"slope $-4d_1$", (3.0, -12.0)), (2.0, C_G2, r"slope $-4d_2$", (0.35, -38.0))):
        ax.plot(om, np.log(pt_reflectivity(om, 1.0, w)), color=col, lw=1.2); ax.text(*pos, lab, color=col, fontsize=FS, va="bottom")   # natural logarithm: slope -4d = -2 pi w
    ax.text(0.3, -65.6, "exact:\n" r"$1-\Gamma\to C\,e^{-4\omega d}$", fontsize=FS, va="bottom")
    ax.set_xlim(0, 6); ax.set_ylim(-69, 2.3); ax.set_xlabel(r"$\omega$", labelpad=1); ax.set_ylabel(r"$\ln(1-\Gamma)$", labelpad=0); ax.set_yticks([0, -20, -40, -60])
    ax.set_title("The tail measures the depth", loc="left")

def panel_angles(ax):
    ax.set_aspect("equal", adjustable="datalim"); ax.axis("off")
    def diagram(y0, rp, rm, star, col):
        ax.plot([rp, 4.3], [y0, y0], color="k", lw=1.6, solid_capstyle="butt", zorder=3); ax.plot([-0.5, rp], [y0, y0], color="0.6", lw=0.6, zorder=2)
        ax.plot(star[0], y0+star[1], "*", ms=10, color=col, mec="w", mew=0.4, zorder=6)
        for r0, rad in ((rp, 0.40), (rm, 0.22)):
            if r0 is None: continue
            ax.plot([r0, star[0]], [y0, y0+star[1]], "-", color=col, lw=0.7, zorder=4)
            ang = np.degrees(np.arctan2(star[1], star[0]-r0)) if star[1] != 0 else -180.0
            ax.add_patch(Arc((r0, y0), 2*rad, 2*rad, theta1=ang, theta2=0, color=col, lw=0.8, zorder=4))
            ax.plot(r0, y0, "o", ms=3.8, mfc="w", mec="k", mew=0.8, zorder=7)
    yS, yK, cS = 1.45, 0.0, "0.3"
    diagram(yS, 2.0, None, (0.0, 0.0), cS)
    ax.text(0.0, yS+0.24, r"$r=0$", fontsize=FS, ha="center"); ax.text(2.0, yS+0.17, r"$r_+$", fontsize=FS, ha="center")
    ax.text(2.0, yS-0.47, r"$\pi$", fontsize=FS+0.5, ha="center", va="top", color=cS)
    ax.text(2.5, yS-0.12, "Schwarzschild:", fontsize=FS, va="top", color=cS); ax.text(2.5, yS-0.47, r"$2M\pi=1/(4T_H)$", fontsize=FS, va="top", color=cS)
    diagram(yK, K["rp"], K["rm"], (0.0, -K["a"]), C_BP)
    ax.text(K["rm"], yK+0.17, r"$r_-$", fontsize=FS, ha="center"); ax.text(K["rp"], yK+0.17, r"$r_+$", fontsize=FS, ha="center")
    ax.text(-0.15, yK-K["a"], r"$-ia$", fontsize=FS, ha="right", va="center", color=C_BP)
    ax.text(K["rp"]+0.28, yK-0.45, r"$\theta_+$", fontsize=FS+0.5, color=C_BP, ha="left", va="center")
    ax.text(K["rm"]+0.03, yK-0.40, r"$\theta_-$", fontsize=FS, color=C_BP, ha="center", va="center")
    ax.text(2.45, yK-0.12, rf"Kerr, $j={J}$:", fontsize=FS, va="top", color=C_BP)
    ax.text(2.45, yK-0.47, r"$a+A_+\theta_+-A_-\theta_-$", fontsize=FS, va="top", color=C_BP)
    ax.text(2.45, yK-0.84, rf"$={D:.2f}M$", fontsize=FS, va="top", color=C_BP)
    ax.text(2.45, yK-1.24, rf"$1/(4T_H)={DTH:.2f}M$", fontsize=FS, va="top", color=C_TH)
    ax.set_xlim(-0.75, 4.35); ax.set_ylim(-1.75, 1.85)
    ax.set_title(r"Black holes: depth = angles", loc="left")

def panel_r(ax):
    re = np.linspace(-2.3, 4.3, 900); im = np.linspace(-3.05, -1e-5, 560); R, I = np.meshgrid(re, im); H = -np.imag(X(R+1j*I))
    ax.contour(R, I, H, levels=SUP, colors=[C_SUP], linewidths=0.7)
    ax.contour(R, I, H, levels=SUB, colors=BLUES, linewidths=0.9)
    ax.contour(R, I, H, levels=[D], colors=["k"], linewidths=1.4)
    ax.plot([-2.3, 4.3], [0, 0], color="0.3", lw=0.6); ax.plot([K["rp"], 4.3], [0, 0], color="k", lw=1.6, solid_capstyle="butt")
    ax.plot([K["rm"], K["rp"]], [0, 0], color=C_TH, lw=2.0, solid_capstyle="butt"); ax.plot([K["rm"], K["rp"]], [0, 0], "o", ms=3.5, mfc="w", mec="k", zorder=6)
    ax.plot(0, -K["a"], "*", ms=9, color="k", zorder=7)
    ax.text(K["rp"]+0.06, 0.08, "$r_+$", fontsize=FS, ha="left"); ax.text(K["rm"]-0.06, 0.08, "$r_-$", fontsize=FS, ha="right")
    ax.annotate("saddle\n$r=-ia$", xy=(-0.08, -K["a"]-0.05), xytext=(-2.2, -2.1), fontsize=FS, zorder=8,
                arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"), bbox=dict(fc="w", ec="none", pad=0.8))
    ax.text(2.55, -0.45, r"$h<MD$:" "\n" r"$r_+\to\infty$", fontsize=FS, color=BLUES[3], ha="left", va="center")
    ax.text(-2.2, -0.30, r"$h>MD$:" "\n" r"$r_+\to r_-$", fontsize=FS, color="0.4", va="center")
    ax.set_xlim(-2.3, 4.3); ax.set_ylim(-3.05, 0.38); ax.set_yticks([0, -1, -2, -3])
    ax.set_xlabel(r"Re$\,r/M$", labelpad=1); ax.set_ylabel(r"Im$\,r/M$", labelpad=1)
    ax.set_title(r"Kerr: lines Im$\,r_*=-h$", loc="left")

def panel_rs(ax):
    x0, x1 = XB.real-8.2, XB.real+8.2
    ax.plot([x0, x1], [0, 0], color="k", lw=1.6, zorder=10)
    for h, c in zip(SUB, BLUES): ax.plot([x0, x1], [-h, -h], color=c, lw=0.9)
    ax.plot([x0, x1], [-D, -D], color="k", lw=1.4)
    for h in SUP: ax.plot([x0, XB.real-0.25], [-h, -h], color=C_SUP, lw=0.7); ax.plot([XB.real+0.25, x1], [-h, -h], color=C_SUP, lw=0.7)
    yy = np.linspace(-D, -13.6, 200); ax.plot(XB.real+0.13*np.sin((yy+D)*9), yy, color="k", lw=0.8)
    ax.plot(XB.real, -D, "*", ms=9, color="k", zorder=7)
    ax.plot([x0, x1], [-DTH, -DTH], "--", color=C_TH, lw=1.2)
    ax.annotate("", xy=(x0+0.9, -6.35), xytext=(x0+0.9, -0.25), arrowprops=dict(arrowstyle="->", lw=0.8, color=BLUES[3]))
    ax.text(x0+1.2, -3.0, "lower the\ncontour by $h$:\namplitude ratio\n" r"$\times\,e^{2\omega h}$", fontsize=FS, color=BLUES[3], ha="left", va="center", bbox=dict(fc="w", ec="none", pad=0.6))
    ax.annotate("branch point,\ndepth $MD(j)$", xy=(XB.real+0.15, -D+0.2), xytext=(x1-0.2, -1.6), fontsize=FS, ha="right", va="center",
                bbox=dict(fc="w", ec="none", pad=0.6), zorder=8, arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"))
    ax.text(x1-0.2, -DTH-0.35, r"$1/(4T_H)$: no" "\nsingularity", fontsize=FS, color=C_TH, ha="right", va="top")
    ax.set_xlim(x0, x1); ax.set_ylim(-13.6, 1.0); ax.set_yticks([0, -4, -8, -12])
    ax.set_xlabel(r"Re$\,r_*/M$", labelpad=1); ax.set_ylabel(r"Im$\,r_*/M$", labelpad=1)
    ax.set_title(r"Lowest contour: $1-\Gamma\propto e^{-4MD\omega}$", loc="left")

def panel_spin(ax):
    jj = np.concatenate([np.linspace(1e-4, 0.9, 200), 1-np.geomspace(0.1, 1e-5, 200)])
    ax.axhline(0, color="k", lw=1.5); ax.axhline(-2*np.pi, color="0.6", lw=0.5, ls=":")
    ax.text(1.0, -2*np.pi+0.35, r"$2\pi M$ (Schwarzschild)", fontsize=FS, color="0.4", va="bottom", ha="right")
    ax.plot(jj, [-kerr(j)["depth"] for j in jj], color=C_BP, lw=1.4); ax.plot(jj, [-kerr(j)["thermal"] for j in jj], color=C_TH, lw=1.4)
    with (DATA / "kerr_far_tail_window.csv").open(newline="") as stream:
        scaled = {(float(row["j"]), float(row["k"])): float(row["lnP_win"])
                  for row in csv.DictReader(stream) if row["l"] == row["m"] == "2"}
    for j in (0.3, 0.5, 0.7, 0.9, 0.99):
        d2 = kerr(j)["depth"]/2  # The data use units of 2M.
        low = scaled[j, 700] + 5*np.log(700.0)
        high = scaled[j, 1000] + 5*np.log(1000.0)
        rate = 4*d2 - (high-low)/300.0
        ax.plot(j, -rate/2, "o", ms=3.8, mfc="w", mec=C_BP, mew=0.9, zorder=5)
    ax.text(0.03, -1.0, "$MD(j)$: both horizons\n(circles: measured tail)", color=C_BP, fontsize=FS, va="top")
    ax.text(0.03, -8.3, r"$1/(4T_H)=\pi A_+$:" "\nouter horizon only", color=C_TH, fontsize=FS, va="top")
    ax.set_xlim(0, 1.02); ax.set_ylim(-13.0, 0.9); ax.set_yticks([0, -4, -8, -12]); ax.set_xticks([0, 0.5, 1]); ax.set_xlabel(r"spin $j$", labelpad=1); ax.set_ylabel(r"depth, Im$\,r_*/M$", labelpad=1)
    ax.set_title("The depth barely moves", loc="left")

def draw():
    apply_figure_style(sizes=(7, 6.2, 6))
    fig, axs = plt.subplots(2, 3, figsize=(7.1, 3.75), gridspec_kw=dict(hspace=0.58, wspace=0.46))
    for ax, f, l, dx in zip(axs.flat, (panel_toy, panel_toy_tail, panel_angles, panel_r, panel_rs, panel_spin), "abcdef",
                            (-0.30, -0.36, -0.10, -0.30, -0.33, -0.33)):
        f(ax); panel_letter(ax, l, dx=dx)
    return fig

def check(fig):
    import matplotlib as mpl
    fig.canvas.draw(); r = fig.canvas.get_renderer(); hidden = set()   # draw first: extents taken right after savefig(bbox_inches='tight') are stale
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim)
            for tk in axis.get_major_ticks()+axis.get_minor_ticks():
                if not (lo <= tk.get_loc() <= hi): hidden.update((tk.label1, tk.label2))
    for ax in fig.axes:
        if not ax.axison: hidden.update(ax.xaxis.get_ticklabels(which='both') + ax.yaxis.get_ticklabels(which='both'))
    # text-only extents: Annotation.get_window_extent would include the leader line and report false overlaps
    T = [(t, mpl.text.Text.get_window_extent(t, r)) for t in fig.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible() and t not in hidden]
    sh = lambda bb: mpl.transforms.Bbox.from_extents(bb.x0+1, bb.y0+1, bb.x1-1, bb.y1-1)
    return [(p.get_text()[:22], q.get_text()[:22]) for i, (p, bp) in enumerate(T) for q, bq in T[i+1:] if sh(bp).overlaps(sh(bq)) and p.axes is q.axes]

if __name__ == "__main__":
    fig = draw()
    fig.savefig(HERE.parent / "fig1.pdf", dpi=300, bbox_inches="tight")
    print("overlaps:", check(fig)); print(f"j={J}: MD={D:.4f}, 1/(4T_H)={DTH:.4f}, Re r_*b={XB.real:.3f}")
