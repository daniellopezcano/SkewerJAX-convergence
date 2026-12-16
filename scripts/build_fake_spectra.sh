#!/usr/bin/env bash
# Build fake_spectra (S. Bird, https://github.com/sbird/fake_spectra) at the commit this repository runs
# (skewerjax_convergence/fake_spectra.py, FS_VERSION: bee01c8, the head of upstream pull request #77, the version
# SkewerJAX-fake_spectra uses by default), as SkewerJAX-fake_spectra builds it (its scripts/build_fake_spectra.sh):
#
#   bash scripts/build_fake_spectra.sh            # build it, unless it is built already
#   bash scripts/build_fake_spectra.sh --force    # build it again
#
# Run it with the environment's Python on PATH (conda activate sjx-convergence). The sources are the git clone
# external/fake_spectra (with its own submodule, the CLOUDY tables); when it is not there it is cloned from GitHub. The
# build goes to external/builds/fs_<commit>/: the sources of that commit (git archive, the commit fetched from GitHub
# when the clone does not have it), its CLOUDY tables, compiled with OpenMP by `pip install --target`, and BUILD.json
# (the commit, the date, the compiler, whether the C engine is linked to OpenMP). Nothing is installed into the
# environment: skewerjax_convergence.fake_spectra.spectra_class puts the build first on sys.path.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$REPO/external/fake_spectra"
FORCE=0
case "${1:-}" in
    --force) FORCE=1 ;;
    -h|--help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    "") ;;
    *) echo "unknown argument $1 (--force, --help)" >&2; exit 2 ;;
esac
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

command -v python >/dev/null || die "no python on PATH: conda activate sjx-convergence"
read -r short full fetch url < <(cd "$REPO" && python -c "
from skewerjax_convergence.fake_spectra import FS_COMMIT, FS_FETCH, FS_URL, FS_VERSION
print(FS_VERSION, FS_COMMIT, FS_FETCH, FS_URL)
")
dest="$REPO/external/builds/fs_$short"
if [[ -f "$dest/BUILD.json" && "$FORCE" == 0 ]]; then
    echo "fake_spectra $short: built already ($dest; --force to build again)"
    exit 0
fi
if [[ ! -e "$SRC/.git" ]]; then
    echo "cloning $url into $SRC"
    git clone "$url" "$SRC"
fi
if ! git -C "$SRC" cat-file -e "$full^{commit}" 2>/dev/null; then
    echo "fetching $full from origin ($fetch)"
    git -C "$SRC" fetch origin "$fetch" "$full" || die "cannot fetch $full"
fi
git -C "$SRC" -c advice.detachedHead=false checkout -q "$full"
git -C "$SRC" submodule update --init --recursive
tables="$(git -C "$SRC" ls-tree "$full" fake_spectra/cloudy_tables | awk '{print $3}')"
have="$(git -C "$SRC/fake_spectra/cloudy_tables" rev-parse HEAD 2>/dev/null || true)"
[[ -n "$tables" && "$tables" == "$have" ]] || die "the CLOUDY tables of $short ($tables) are not those checked out ($have)"

printf '\n==> fake_spectra %s (%s) into %s\n' "$short" "$full" "$dest"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
git -C "$SRC" archive "$full" | tar -x -C "$work"
cp -a "$SRC/fake_spectra/cloudy_tables/." "$work/fake_spectra/cloudy_tables/"
rm -rf "$dest"
mkdir -p "$dest"
# the environment's numpy and setuptools (no isolated build): the extension is built against the numpy it runs with
python -m pip install --no-deps --no-build-isolation --no-compile --target "$dest" "$work" >"$dest/build.log" 2>&1 \
    || { tail -30 "$dest/build.log"; die "the build failed ($dest/build.log)"; }
so="$(ls "$dest"/fake_spectra/_spectra_priv*.so | head -1)"
omp=false
ldd "$so" | grep -qE 'libgomp|libomp|libiomp' && omp=true
python - "$dest" "$short" "$full" "$omp" <<'EOF'
import json, subprocess, sys, sysconfig, time
dest, short, full, omp = sys.argv[1:]
cc = sysconfig.get_config_var("CC").split()[0]
ver = subprocess.run([cc, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
json.dump(dict(version=short, commit=full, built=time.strftime("%Y-%m-%d %H:%M"), compiler=ver, openmp=omp == "true",
               python=sys.version.split()[0]), open(f"{dest}/BUILD.json", "w"), indent=1)
EOF
[[ "$omp" == true ]] || echo "WARNING: fake_spectra $short is not linked to OpenMP: single-threaded" >&2
echo "fake_spectra $short built in $dest (OpenMP: $omp)"
