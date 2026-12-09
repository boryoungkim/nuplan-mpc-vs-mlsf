#!/usr/bin/env bash
# Builds everything the runs need, from a clean checkout:
#   .venv/                     Python 3.12.15 with the exact package set of setup/requirements.lock (uv, --no-deps)
#   third_party/               upstream planners at the commits in setup/third_party.json (cloned, not edited)
#   checkpoints/               Diffusion Planner weights (Hugging Face, pinned revision, sha256 checked)
#   build/SCMPCC_1.so          pred2plan's compiled MPCC solver (CasADi code generation + gcc)
#
#   bash setup/setup_env.sh          # NVIDIA GPU (CUDA 13 wheels; results were produced on an RTX PRO 6000 Blackwell)
#   bash setup/setup_env.sh --cpu    # no GPU: CPU torch; PC-Diffuser falls back to the CPU (slow, see README)
#
# Needs: git, gcc, curl, internet. About 8 GB (GPU) / 3 GB (CPU), 5-15 min. Re-running is safe.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
UV_VERSION=0.13.1
PY_VERSION=3.12.15
CPU=0
[ "${1:-}" = "--cpu" ] && CPU=1

for c in git gcc curl; do
  command -v "$c" >/dev/null || { echo "missing '$c' (Ubuntu: sudo apt install -y git build-essential curl libgl1 libglib2.0-0)"; exit 1; }
done
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  echo "[setup 1/6] installing uv $UV_VERSION into ~/.local/bin"
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | sh
fi

echo "[setup 2/6] Python $PY_VERSION venv at .venv"
[ -x .venv/bin/python ] || uv venv --quiet --python "$PY_VERSION" .venv
PY="$ROOT/.venv/bin/python"

echo "[setup 3/6] packages (exact pins, --no-deps)"
# --no-deps installs exactly the recorded set. The recorded venv has one conflict that pip allowed
# (metadrive-simulator 0.4.2.3 wants panda3d 1.10.13, the venv has 1.10.16), so a resolver would refuse it.
if [ "$CPU" = 1 ]; then
  uv pip install --quiet --python "$PY" --no-deps -r setup/requirements-cpu.lock \
    --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
else
  uv pip install --quiet --python "$PY" --no-deps -r setup/requirements.lock \
    --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
fi

echo "[setup 4/6] upstream code at pinned commits + checkpoint"
python3 setup/third_party.py
uv pip install --quiet --python "$PY" --no-deps -e third_party/nuplan-devkit -e third_party/tuplan_garage

SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
if [ "$CPU" = 1 ]; then
  echo "[setup 5/6] CPU fallback for PC-Diffuser (setup/cpu_patch/cpu_fallback.py)"
  cp setup/cpu_patch/cpu_fallback.py "$SITE/"
  echo "import cpu_fallback" > "$SITE/cpu_fallback.pth"
else
  echo "[setup 5/6] GPU build: no CPU fallback"
  rm -f "$SITE/cpu_fallback.py" "$SITE/cpu_fallback.pth"
fi

echo "[setup 6/6] pred2plan MPCC solver build/SCMPCC_1.so (CasADi codegen + gcc, about 2-5 min)"
mkdir -p build out   # the smoke script also writes its timing report to out/mpcc_ocp_smoke.json
if [ ! -f build/SCMPCC_1.so ]; then
  (cd build && "$PY" ../scripts/mpcc_ocp_smoke.py > solver_build.log 2>&1) || { tail -20 build/solver_build.log; exit 1; }
fi
ls -l build/SCMPCC_1.so

"$PY" - <<'EOF'
import sys, numpy, torch, casadi
print("python", sys.version.split()[0], "| numpy", numpy.__version__, "| torch", torch.__version__,
      "| casadi", casadi.__version__, "| cuda available:", torch.cuda.is_available())
assert numpy.__version__ == "1.26.4", "numpy must stay 1.26.4 (PC-Diffuser breaks on 2.x)"
EOF
echo "setup done"
