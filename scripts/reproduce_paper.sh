#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.elan/bin:$PATH:$HOME/.nix-profile/bin"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

QUICK=0
SKIP_TESTS=0
RERUN_BENCHMARKS=0

usage() {
  cat <<'EOF'
Usage: scripts/reproduce_paper.sh [--quick] [--skip-tests] [--rerun-benchmarks]

Options:
  --quick             Run fast pytest subset (skip slow fuzz/gpu benchmarks) and fast benchmark mode if rerunning.
  --skip-tests        Skip pytest execution (still runs Lean check, PTX audit, ruff, figures, LaTeX PDF, site sync/check).
  --rerun-benchmarks  Re-run benchmark scripts before regenerating figures (default uses verified benchmarks/results/*.json).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick)
      QUICK=1
      shift
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    --rerun-benchmarks)
      RERUN_BENCHMARKS=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

echo "[1/7] Lean 4 zero-sorry & axiom audit (./scripts/check_lean.sh)"
./scripts/check_lean.sh

echo "[2/7] CUDA PTX instruction audit (scripts/audit_ptx.py --markdown)"
uv run python scripts/audit_ptx.py --markdown

echo "[3/7] Python lint (ruff check)"
uv run ruff check src tests benchmarks scripts paper examples

if [[ "$SKIP_TESTS" -eq 0 ]]; then
  if [[ "$QUICK" -eq 1 ]]; then
    echo "[4/7] Pytest (quick subset)"
    uv run pytest -q -m "not slow" tests/test_ptx_audit.py tests/test_lj_fp_cert.py tests/test_ewald_cert.py tests/test_spme.py
  else
    echo "[4/7] Pytest (full suite)"
    uv run pytest
  fi
else
  echo "[4/7] Pytest skipped (--skip-tests)"
fi

if [[ "$RERUN_BENCHMARKS" -eq 1 ]]; then
  BENCH_MODE="full"
  if [[ "$QUICK" -eq 1 ]]; then
    BENCH_MODE="fast"
  fi
  echo "[5/7] Re-running benchmarks (mode=$BENCH_MODE)"
  uv run python benchmarks/bench_validation_md.py --mode "$BENCH_MODE" --json benchmarks/results/validation_md.json
  uv run python benchmarks/bench_openmm_gpu.py --mode "$BENCH_MODE" --json benchmarks/results/openmm_gpu.json
  uv run python benchmarks/bench_mutation.py --json benchmarks/results/mutation_suite.json
else
  echo "[5/7] Using verified benchmarks/results/*.json"
fi

echo "[6/7] Generating paper figures & Supporting Information (paper/generate_figures.py, generate_suppinfo.py)"
uv run python paper/generate_figures.py
uv run python paper/generate_suppinfo.py

echo "[6b/7] Compiling JCTC achemso LaTeX manuscript & Supporting Information"
if ! command -v latexmk >/dev/null 2>&1; then
  echo "Error: latexmk (TeX Live with achemso) not found on PATH." >&2
  exit 1
fi
(
  cd "$ROOT/paper"
  latexmk -pdf -g -interaction=nonstopmode -halt-on-error main.tex >/dev/null
  # Reject undefined citations or cross-references in the compiled log.
  if grep -E "LaTeX Warning: (Reference|Citation)|Package natbib Warning: Citation" main.log >&2; then
    echo "Error: unresolved LaTeX references or citations in paper/main.log" >&2
    exit 1
  fi
  latexmk -c main.tex >/dev/null
  rm -f acs-main.bib

  latexmk -pdf -g -interaction=nonstopmode -halt-on-error suppinfo.tex >/dev/null
  if grep -E "LaTeX Warning: (Reference|Citation)" suppinfo.log >&2; then
    echo "Error: unresolved LaTeX references or citations in paper/suppinfo.log" >&2
    exit 1
  fi
  latexmk -c suppinfo.tex >/dev/null
  rm -f acs-suppinfo.bib
)
test -s "$ROOT/paper/main.pdf"
test -s "$ROOT/paper/suppinfo.pdf"
echo "Compiled $ROOT/paper/main.pdf ($(stat -c%s "$ROOT/paper/main.pdf") bytes)"
echo "Compiled $ROOT/paper/suppinfo.pdf ($(stat -c%s "$ROOT/paper/suppinfo.pdf") bytes)"

echo "[7/7] Syncing site assets & verifying site integrity"
mkdir -p "$ROOT/site/paper" "$ROOT/site/figures"
cp "$ROOT/paper/main.pdf" "$ROOT/site/paper/main.pdf"
cp "$ROOT/paper/suppinfo.pdf" "$ROOT/site/paper/suppinfo.pdf"
find "$ROOT/paper/figures" -maxdepth 1 \( -name '*.png' -o -name '*.svg' \) -exec cp {} "$ROOT/site/figures/" \;

uv run python - "$ROOT/site" <<'PY'
import html.parser
import pathlib
import sys

site_dir = pathlib.Path(sys.argv[1])
index_html = site_dir / "index.html"
if not index_html.is_file():
    raise SystemExit(f"Missing {index_html}")

class LinkParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for k, v in attrs:
            if k in ("href", "src") and v:
                self.refs.append(v)

parser = LinkParser()
parser.feed(index_html.read_text(encoding="utf-8"))

missing: list[str] = []
for ref in parser.refs:
    if ref.startswith(("http://", "https://", "#", "mailto:")):
        continue
    rel = ref.split("#", 1)[0].split("?", 1)[0]
    target = (site_dir / rel).resolve()
    if not target.exists():
        missing.append(ref)

if missing:
    raise SystemExit(f"Broken local site asset/link references: {missing}")

print(f"Site integrity passed ({len(parser.refs)} refs checked, 0 broken).")
PY

echo "reproduce_paper.sh completed successfully."
