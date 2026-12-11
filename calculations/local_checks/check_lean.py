"""Check the Lean sources in an isolated build using the pinned workspace toolchain."""
from pathlib import Path
import os, re, subprocess, tempfile

here = Path(__file__).resolve().parent
lean = Path(os.environ["KERR_LEAN_BIN"]).resolve()
lib = Path(os.environ["KERR_MATHLIB_LAKE"]).resolve()
reports = here
sources = [here / (name + ".lean") for name in ("GreybodyAudit", "CurrentDraft", "Letter")]
with tempfile.TemporaryDirectory() as temp:
    build = Path(temp)
    paths = [build, lib / "build/lib/lean", *sorted((lib/"packages").glob("*/.lake/build/lib/lean"))]
    env = dict(os.environ, LEAN_PATH=os.pathsep.join(map(str, paths)))
    for source in sources:
        code = source.read_text()
        names = re.findall(r"^theorem (\w+)", code, re.M)
        ns = source.stem
        code += "\n" + "\n".join(f"#print axioms {ns}.{name}" for name in names)
        (build/source.name).write_text(code)
        job = subprocess.run([lean, "-o", ns+".olean", source.name], cwd=build,
                             env=env, capture_output=True, text=True)
        log = job.stdout + job.stderr
        (reports/(ns+".txt")).write_text(log)
        if job.returncode or "sorryAx" in log:
            raise SystemExit(log)
        for name in names:
            deps = re.search(rf"'{ns}\.{name}' depends on axioms: \[(.*?)\]", log, re.S)
            if f"'{ns}.{name}' does not depend on any axioms" in log:
                continue
            assert deps and set(deps[1].split(", ")) <= {"propext","Classical.choice","Quot.sound"}, name
        print(source.name, len(names), "theorems checked")
