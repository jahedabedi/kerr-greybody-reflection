"""Generate the Letter's vector figure from real-axis data and its stated predictions."""
from pathlib import Path
from math import pi, log
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare import dominant, rates, rate_estimate, leading_log, HIGH

def main():
    nodes=dominant()
    blue, rust, ink = "#15566e", "#ac512a", "#121b25"
    plt.rcParams.update({"font.size":9,"axes.labelsize":9,"legend.fontsize":8,
                         "pdf.fonttype":42,"axes.spines.right":False,"axes.spines.top":False,
                         "font.family":"DejaVu Sans","axes.linewidth":0.7})
    fig,(left,right)=plt.subplots(1,2,figsize=(7.0,2.65),layout="constrained")
    spin=np.linspace(0,0.99999,600)
    geo,thermal=np.array([rates(j) for j in spin]).T
    left.plot(spin,4*pi/geo,color=blue,lw=1.8,label=r"$T_\infty$")
    left.plot(spin,4*pi/thermal,color=rust,lw=1.6,ls="--",label=r"$T_H$")
    left.plot([1],[2*pi/(1.5*pi+2)],marker="o",mfc="white",mec=blue,ms=5,zorder=3,clip_on=False)
    left.plot(list(nodes),[4*pi/rate_estimate(n,HIGH)[0] for n in nodes.values()],
              "o",color=ink,ms=3.8,label="Real-axis estimates",clip_on=False,zorder=4)
    left.set(xlabel=r"Spin $j=a/M$",ylabel=r"Decay scale / $T_H(0)$",xlim=(0,1.012),ylim=(0,1.09),
             xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1])
    left.legend(loc="lower left",frameon=False)
    j=.998
    x=np.linspace(12,85)
    reference=nodes[j][12]
    right.plot(x,[(leading_log(j,v)-leading_log(j,12))/log(10) for v in x],
               lw=1.8,c=blue,label="Geometric model")
    right.plot(x,-rates(j)[1]*(x-12)/log(10),color=rust,ls="--",lw=1.6,label="Hawking slope")
    xs=sorted(nodes[j])
    right.plot(xs,[(nodes[j][v]-reference)/log(10) for v in xs],"o",
               ms=4,mfc="white",mec=ink,markeredgewidth=1.0,label="Real-axis flux",zorder=3)
    right.set(xlabel=r"Frequency $x=2M\omega$",ylabel=r"$\log_{10}[\mathcal{R}_{22}(x)/\mathcal{R}_{22}(12)]$",
              xlim=(8,88),ylim=(-3550,180),xticks=[12,30,50,70,85],yticks=[0,-1000,-2000,-3000])
    right.legend(loc="lower left",frameon=False)
    for ax,title in [(left,"(a)   Spin dependence"),(right,r"(b)   Reflected energy at $j=0.998$")]:
        ax.set_title(title,loc="left",fontsize=9.5,pad=6)
        ax.grid(axis="y",linewidth=0.45,color="#dedede")
        ax.set_axisbelow(True)
    fig.savefig(Path(__file__).resolve().parents[1]/"reflection_scales.pdf")
    plt.close(fig)

if __name__=="__main__":
    main()
