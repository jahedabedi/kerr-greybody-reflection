from pathlib import Path
import re
import shutil
import tempfile
import subprocess
import sys

pack = Path(__file__).resolve().parent.parent
if len(sys.argv) != 2:
    sys.exit('Pass the November 27 clean PRL source directory as the single argument.')
original = Path(sys.argv[1]).resolve()
source = (original/'kerr_greybody_prl.tex').read_text()
chunks = re.split(r'(?m)(?=^% (?:ABSTRACT|MAIN TEXT|END MATTER|NEW END MATTER|CONCLUSION|ACKNOWLEDGMENTS)\b)',(pack/'prl_insert.tex').read_text())
blocks = ['\n'.join(l for l in c.splitlines() if not l.startswith('%')).strip() for c in chunks[1:]]
assert len(blocks)==7 and all(blocks)

def replace_block(source,left,right,replacement):
    assert source.count(left)==source.count(right)==1,(left,right)
    start=source.index(left)
    end=source.index(right,start)+len(right)
    return source[:start]+replacement+source[end:]

source=replace_block(source,"For the dominant gravitational mode","in the complex tortoise coordinate.",blocks[0])
source=replace_block(source,"The local connection fixes the","both numerically.",blocks[1])
start="with the logarithms that are real on the exterior."
assert source.count(start)==1
source=source.replace(start,blocks[2])
source=replace_block(source,r"\textit{Assembly.}","provided the propagated solutions converge uniformly to the local waves.",blocks[3])
sep=r"\textit{First correction.}"
assert source.count(sep)==1
source=source.replace(sep,blocks[4]+"\n\n"+sep)
source=replace_block(source,"A uniform global estimate for the local","matching would turn these numerical tests into a theorem.",blocks[5])
start=r"\textit{Acknowledgments.}---"
assert source.count(start)==1
source=replace_block(source, start+"The author thanks",r"NumPy, SciPy and Matplotlib~\cite{MpmathSoftware,NumPySoftware,SciPySoftware,Hunter2007}.",start+blocks[6])
with tempfile.TemporaryDirectory() as work:
    wd=Path(work)
    for fig in original.glob('*.pdf'):
        if fig.name in ('fig1.pdf','reflection_scales.pdf','fig_mode_ratios.pdf'):
            shutil.copy2(fig,wd)
    (wd/'letter.tex').write_text(source)
    (wd/'kerr_greybody_prl.bib').write_text((original/'kerr_greybody_prl.bib').read_text()+'\n'+(pack/'software_addition.bib').read_text())
    for cmd in (['pdflatex','-draftmode','-interaction=nonstopmode','-halt-on-error','letter.tex'],
                ['bibtex','letter'],['pdflatex','-draftmode','-interaction=nonstopmode','-halt-on-error','letter.tex'],
                ['pdflatex','-draftmode','-interaction=nonstopmode','-halt-on-error','letter.tex']):
        run=subprocess.run(cmd,cwd=wd,capture_output=True,text=True)
        if run.returncode:
            sys.exit(run.stdout[-4000:]+run.stderr)
    log=(wd/'letter.log').read_text()
    bib=(wd/'letter.blg').read_text()
    assert not re.search(r'Warning:.*(?:undefined|multiply defined)|There were undefined',log,re.I)
    assert not re.search(r'Warning--I didn.t find|error message',bib)
    print("All 7 insert blocks tested inside a temporary copy of the November 27 REVTeX Letter.")
    print("Three pdflatex draft-mode passes and one BibTeX pass completed.")
    print("Unresolved citations, undefined references, multiply defined labels: 0.")
    print("Manuscript layout and length were not assessed by this syntax check.")
