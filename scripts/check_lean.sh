#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.elan/bin:$PATH"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python3 - "$ROOT/lean" <<'PY'
import pathlib, re, sys

lean_root = pathlib.Path(sys.argv[1])
files = list((lean_root / "AtomsLean").rglob("*.lean")) + [lean_root / "Main.lean"]
forbidden = []

def strip_comments(src: str) -> str:
    out, i, n, depth = [], 0, len(src), 0
    while i < n:
        if depth > 0:
            if src[i:i+2] == "/-":
                depth += 1
                i += 2
            elif src[i:i+2] == "-/":
                depth -= 1
                i += 2
            else:
                if src[i] == "\n":
                    out.append("\n")
                i += 1
        elif src[i:i+2] == "/-":
            depth += 1
            i += 2
        elif src[i:i+2] == "--":
            while i < n and src[i] != "\n":
                i += 1
        else:
            out.append(src[i])
            i += 1
    return "".join(out)

for path in files:
    cleaned = strip_comments(path.read_text(encoding="utf-8"))
    for idx, line in enumerate(cleaned.splitlines(), 1):
        if re.search(r"\b(sorry|admit)\b", line) or re.match(r"^\s*axiom\b", line):
            forbidden.append(f"{path}:{idx}: {line.strip()}")

if forbidden:
    print("ERROR: Found forbidden sorry/admit/axiom in Lean sources:", file=sys.stderr)
    print("\n".join(forbidden), file=sys.stderr)
    sys.exit(1)
PY

cd "$ROOT/lean"
if ! OUTPUT="$(lake build 2>&1)"; then
  echo "$OUTPUT" >&2
  exit 1
fi
echo "$OUTPUT"
if echo "$OUTPUT" | grep -qi "uses 'sorry'"; then
  echo "ERROR: Lean build reported 'sorry'." >&2
  exit 1
fi

if [ -f "$ROOT/lean/Audit.lean" ]; then
  if ! AXIOMS="$(lake env lean "$ROOT/lean/Audit.lean" 2>&1)"; then
    echo "$AXIOMS" >&2
    exit 1
  fi
  echo "$AXIOMS"
  AXIOMS_OUT="$AXIOMS" python3 - "$ROOT/lean/Audit.lean" <<'PY'
import os, pathlib, re, sys

allowed = {"propext", "Classical.choice", "Quot.sound"}
audit_src = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
expected = re.findall(r"^\s*#print\s+axioms\s+([A-Za-z0-9_.']+)", audit_src, flags=re.MULTILINE)
out = os.environ["AXIOMS_OUT"]

if re.search(r"\b(sorryAx|Lean\.ofReduceBool|Lean\.trustCompiler)\b|error:", out, flags=re.IGNORECASE):
    print("ERROR: Forbidden axiom or Lean error detected in Audit.lean output.", file=sys.stderr)
    sys.exit(1)

found = {}
for m in re.finditer(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]", out, flags=re.DOTALL):
    decl = m.group(1).strip()
    axs = {tok.strip() for tok in m.group(2).split(",") if tok.strip()}
    found[decl] = axs
for m in re.finditer(r"'([^']+)'\s+does not depend on any axioms", out):
    found[m.group(1).strip()] = set()

missing = [d for d in expected if d not in found]
bad = {d: sorted(axs - allowed) for d, axs in found.items() if not (axs <= allowed)}
if missing:
    print(f"ERROR: Missing #print axioms output for {len(missing)} declaration(s): {missing[:5]}", file=sys.stderr)
    sys.exit(1)
if bad:
    print(f"ERROR: Non-standard axioms detected: {bad}", file=sys.stderr)
    sys.exit(1)
print(f"Verified {len(found)}/{len(expected)} audited declarations use only {sorted(allowed)}.")
PY
fi

echo "Lean audit passed: zero sorry, zero custom axioms."
