"""Run the kernel on all declarations and audit their transitive axioms."""
from pathlib import Path
import os
import re
import subprocess
import tempfile

here = Path(__file__).resolve().parent
source = here / "Matching.lean"
toolchain = here.parents[1] / "audit-nov20/toolchain"
lean = os.environ.get("KERR_LEAN_BIN", str(toolchain/"lean-4.24.0-darwin_aarch64/bin/lean"))
lake = Path(os.environ.get("KERR_MATHLIB_LAKE", str(toolchain/"mathlib4-4.24.0/.lake")))
env = dict(os.environ, LEAN_PATH=os.pathsep.join(map(str, [
    lake/"build/lib/lean", *sorted((lake/"packages").glob("*/.lake/build/lib/lean"))])))
body = source.read_text()
names = re.findall(r"^theorem (\w+)", body, re.M)
assert names
print(subprocess.check_output([lean, "--version"], text=True).strip())
with tempfile.TemporaryDirectory() as temp:
    file = Path(temp)/source.name
    file.write_text(body+"\n"+"\n".join("#print axioms KerrMatching."+n for n in names))
    job = subprocess.run([lean, file.name], env=env, cwd=temp, text=True, capture_output=True)
    print(job.stdout, job.stderr)
    job.check_returncode()
    for name in names:
        match = re.search(rf"'KerrMatching\.{name}' depends on axioms: \[(.*?)\]", job.stdout, re.S)
        assert match and set(match[1].split(", ")) <= {"Classical.choice", "propext", "Quot.sound"}, name
print(f"{len(names)} theorems checked; only standard foundations.")
