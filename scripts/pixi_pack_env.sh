#!/usr/bin/env bash
# Pack a pixi.lock's env for one platform into one tar on shared storage (documents/notes/lem_packed_pixi_env.md).
#
#   [PIXI_PACK_PLATFORM=linux-aarch64] scripts/pixi_pack_env.sh <dir holding pixi.lock> <pack dir> [--force]
#
# Writes <pack dir>/nano-env-<hash>.tar and its unpacker nano-env-<hash>.pixi-unpack,
# <hash> = first 16 hex of sha256(pixi.lock), the same as resolver.pixi_lock_hash().
# Platform linux-64 by default; linux-aarch64 (helios GH200) can be packed on an x86 login node.
# Downloads, caches and the test unpack live in a node-local temp dir removed on exit.
set -euo pipefail

die() { echo "pixi_pack_env: $*" >&2; exit 1; }

PIXI_PACK_VERSION=0.7.12
PLATFORM=${PIXI_PACK_PLATFORM:-linux-64}
# GitHub's digests for that release's static pixi-unpack binaries
case $PLATFORM in
    linux-64)
        UNPACK_TARGET=x86_64-unknown-linux-musl
        PIXI_UNPACK_SHA256=70bddd77078ac2fe320075f8a03e7731e67e0583f732034ff2d7004b0a0b817c ;;
    linux-aarch64)
        UNPACK_TARGET=aarch64-unknown-linux-musl
        PIXI_UNPACK_SHA256=5b814946275e3e24b89f15439f2e289fa3200fe666b9e99e3a95563e541ccc3b ;;
    *) die "PIXI_PACK_PLATFORM must be linux-64 or linux-aarch64, not $PLATFORM" ;;
esac
HOST_PLATFORM=$(case $(uname -m) in x86_64) echo linux-64 ;; aarch64) echo linux-aarch64 ;; *) uname -m ;; esac)

[[ $# -ge 2 ]] || die "usage: $0 <dir holding pixi.lock> <pack dir> [--force]"
MANIFEST_DIR=$(cd "$1" && pwd)
PACK_DIR=$2
FORCE=${3:-}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

PIXI=$(command -v pixi || echo "$HOME/.pixi/bin/pixi")
[[ -x $PIXI ]] || die "pixi not found on PATH or in ~/.pixi/bin"
[[ -f $MANIFEST_DIR/pixi.lock ]] || die "no pixi.lock in $MANIFEST_DIR"

HASH=$(sha256sum "$MANIFEST_DIR/pixi.lock" | cut -c1-16)
OUT=$PACK_DIR/nano-env-$HASH.tar
UNPACKER=$PACK_DIR/nano-env-$HASH.pixi-unpack
echo "pixi.lock hash: $HASH, platform: $PLATFORM"

if [[ -f $OUT && -x $UNPACKER && $FORCE != --force ]]; then
    echo "already packed: $OUT (pass --force to rebuild)"
    exit 0
fi
mkdir -p "$PACK_DIR"

# TMPDIR_LOCAL is the job's node-local NVMe on lem; nothing in WORK may land on Lustre.
SCRATCH_ROOT=${TMPDIR_LOCAL:-${TMPDIR:-/tmp}}
WORK=$(mktemp -d "$SCRATCH_ROOT/nano-pixi-pack.XXXXXX")
trap 'rm -rf "$WORK" "$OUT.partial" "$UNPACKER.partial"' EXIT
echo "scratch: $WORK"

export PIXI_CACHE_DIR=$WORK/cache/pixi RATTLER_CACHE_DIR=$WORK/cache/rattler UV_CACHE_DIR=$WORK/cache/uv
export PIP_CACHE_DIR=$WORK/cache/pip XDG_CACHE_HOME=$WORK/cache/xdg TMPDIR=$WORK/tmp
mkdir -p "$TMPDIR" "$WORK/wheels"

# 1. pixi-pack only packs wheels: build each sdist in the lock into a wheel, injected in step 2.
# Built on this host, so for another platform only pure-Python wheels (py3-none-any) are accepted.
"$PIXI" exec --spec python=3.12 --spec pip --spec pyyaml -- python - "$MANIFEST_DIR/pixi.lock" "$WORK" "$PLATFORM" "$HOST_PLATFORM" <<'PY'
import hashlib, pathlib, re, subprocess, sys, urllib.request
import yaml

lock_path, work, platform, host_platform = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4]
lock = yaml.load(lock_path.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
meta = {p["pypi"]: p for p in lock["packages"] if "pypi" in p}
urls = [e["pypi"] for e in lock["environments"]["default"]["packages"][platform] if "pypi" in e]
sdists = [u for u in urls if not u.endswith(".whl")]
print(f"{len(urls)} pypi packages, {len(sdists)} sdists to build: {[meta[u]['name'] for u in sdists]}")
(work / "sdists").mkdir()
for url in sdists:
    p = meta[url]
    src = work / "sdists" / url.rsplit("/", 1)[1]
    urllib.request.urlretrieve(url, src)
    if hashlib.sha256(src.read_bytes()).hexdigest() != p["sha256"]:
        sys.exit(f"sha256 mismatch for {url}")
    subprocess.run([sys.executable, "-m", "pip", "wheel", "--quiet", "--no-deps",
                    "--wheel-dir", str(work / "wheels"), str(src)], check=True)
    stem = re.sub(r"[-_.]+", "_", p["name"]).lower() + f"-{p['version']}-"
    built = [w.name for w in (work / "wheels").glob("*.whl") if w.name.lower().startswith(stem)]
    if len(built) != 1:
        sys.exit(f"expected one wheel {stem}*.whl for {url}, found {built}")
    if platform != host_platform and not built[0].endswith("-none-any.whl"):
        sys.exit(f"{built[0]} is not pure Python, so a wheel built on {host_platform} does not fit {platform}")
    print(f"built {built[0]}")
PY

inject=()
for whl in "$WORK"/wheels/*.whl; do
    [[ -e $whl ]] && inject+=(--inject "$whl")
done

# 2. Pack: downloads go to WORK (pixi-pack's temp dir), the tar is written straight to the pack dir.
(cd "$MANIFEST_DIR" && "$PIXI" exec --spec "pixi-pack==$PIXI_PACK_VERSION" -- pixi-pack \
    --environment default --platform "$PLATFORM" --ignore-pypi-non-wheel \
    --output-file "$OUT.partial" "${inject[@]}")

# 3. The matching unpacker next to the tar: the static release binary (conda-forge's links the env's OpenSSL).
curl -sSfL -o "$UNPACKER.partial" \
    "https://github.com/Quantco/pixi-pack/releases/download/v$PIXI_PACK_VERSION/pixi-unpack-$UNPACK_TARGET"
echo "$PIXI_UNPACK_SHA256  $UNPACKER.partial" | sha256sum -c --quiet || die "pixi-unpack checksum mismatch"
chmod +x "$UNPACKER.partial"
[[ $PLATFORM != "$HOST_PLATFORM" ]] || "$UNPACKER.partial" --version

mv -f "$OUT.partial" "$OUT"
mv -f "$UNPACKER.partial" "$UNPACKER"
echo "packed: $OUT ($(du -h "$OUT" | cut -f1))"

# 4. Test the published pack exactly as a job would; unpublish it if that fails.
verify() {
    # job shells run without set -eu; set -e is off under `if !` anyway, so each step checks its status
    set +euo pipefail
    export PIXI_PACK_DIR=$PACK_DIR PIXI_LOCK_HASH=$HASH PIXI_ENV_DIR=$WORK/verify
    source "$SCRIPT_DIR/pixi_unpack_env.sh" || return 1
    python - <<'PY' || return 1
import antlr4, hydra, lm_eval, omegaconf, rouge_score, sqlitedict, torch, torchao, torchdata, torchtune, transformers, wandb, word2number
print(f"imports ok: torch {torch.__version__}, cuda available: {torch.cuda.is_available()}")
PY
    torchrun --help > /dev/null || return 1
    echo "torchrun ok: $(command -v torchrun)"
}
if [[ $PLATFORM != "$HOST_PLATFORM" ]]; then
    echo "test unpack skipped: built on $HOST_PLATFORM for $PLATFORM; the first job there unpacks and imports it"
elif ! (verify); then
    rm -f "$OUT" "$UNPACKER"
    die "test unpack failed, removed $OUT"
fi
echo "done: nano-env-$HASH"
