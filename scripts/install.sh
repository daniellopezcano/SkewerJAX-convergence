#!/usr/bin/env bash
# The installation of SkewerJAX-convergence in one command (README: Installation). From anywhere in a clone:
#
#   bash scripts/install.sh                     # the conda environment sjx-convergence and the notebooks' kernel
#   bash scripts/install.sh --env NAME          # another environment (and kernel) name
#   bash scripts/install.sh --no-fake-spectra   # without fake_spectra (needed only to compute its skewers)
#
# 1. SkewerJAX-core and SkewerJAX-stats, next to this repository (../SkewerJAX-core, ../SkewerJAX-stats): used as they
#    are when there, else cloned from https://github.com/daniellopezcano;
# 2. the conda environment of environment.yml (the three repositories editable, CLASS's classy compiled); when it exists
#    already, the three repositories are installed into it again;
# 3. fake_spectra, built into external/builds/ (scripts/build_fake_spectra.sh);
# 4. the Jupyter kernel of the notebooks;
# 5. tests/check.py.
#
# Needs git, conda, make, and a C and C++ compiler with OpenMP (gcc, g++). Safe to run again.
set -euo pipefail

ENV=sjx-convergence
FS=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        --env) ENV="${2:?--env needs a name}"; shift 2 ;;
        --no-fake-spectra) FS=0; shift ;;
        -h|--help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1 (--help)" >&2; exit 2 ;;
    esac
done

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
step() { printf '\n==> %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
in_env() { conda run --no-capture-output -n "$ENV" "$@"; }

command -v git >/dev/null || die "git is not installed"
command -v conda >/dev/null || die "conda is not on PATH (README: Installation, without conda)"
for tool in gcc g++ make; do
    command -v "$tool" >/dev/null || die "$tool is not installed: CLASS and fake_spectra are built from source"
done
cd "$REPO"

for name in SkewerJAX-core SkewerJAX-stats; do
    step "$name"
    if [[ -f "../$name/pyproject.toml" ]]; then
        echo "found: $(cd "../$name" && pwd)"
    else
        git clone "https://github.com/daniellopezcano/$name.git" "../$name"
    fi
done

step "the conda environment $ENV"
if conda env list | awk '{print $1}' | grep -qx "$ENV"; then
    echo "$ENV exists: installing the three repositories into it again"
    in_env pip install -e ../SkewerJAX-core -e ../SkewerJAX-stats -e ".[dev,notebooks,class]"
else
    conda env create -f environment.yml -n "$ENV"
fi

if [[ "$FS" == 1 ]]; then
    step "fake_spectra"
    in_env bash scripts/build_fake_spectra.sh
fi

step "the Jupyter kernel $ENV"
in_env python -m ipykernel install --user --name "$ENV" --display-name "$ENV"

step "tests/check.py"
in_env python tests/check.py

printf '\nDone. Next: conda activate %s\n' "$ENV"
