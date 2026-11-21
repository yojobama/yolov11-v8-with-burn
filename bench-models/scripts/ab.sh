#!/bin/bash
# Build the benchmark workspace twice from the same sources -- against upstream Burn 0.23.0-pre.2 as published
# ("stock") and with this repository's vendored patches ("patched", every [patch.crates-io] entry of the root
# Cargo.toml passed as a `--config`) -- and run the same command with both. usage:
#   scripts/ab.sh build                      build both
#   scripts/ab.sh run <bin> <args...>        run <bin> on each build, one JSON line each (BENCH_BUILD=stock|patched)
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
TARGETS="${BENCH_TARGETS:-/tmp/bench-target}"
patch_flags() {
  grep -E '^[a-z0-9_-]+ = \{ path = "vendor/' "$ROOT/Cargo.toml" | sed -E 's/^([a-z0-9_-]+) = \{ path = "(vendor\/[^"]+)" \}.*/\1 \2/' | while read name path; do
    printf -- "--config\npatch.crates-io.%s.path=\"%s/%s\"\n" "$name" "$ROOT" "$path"
  done
}
build() {
  local which=$1; shift
  local flags=()
  if [ "$which" = patched ]; then mapfile -t flags < <(patch_flags); fi
  CARGO_TARGET_DIR="$TARGETS-$which" cargo build --release --manifest-path "$HERE/Cargo.toml" "${flags[@]}" "$@"
}
case "$1" in
  build) shift; build stock "$@"; build patched "$@" ;;
  run)
    shift; bin=$1; shift
    for which in ${BENCH_ONLY:-stock patched}; do
      BENCH_BUILD=$which "$TARGETS-$which/release/$bin" "$@"
    done ;;
  *) echo "usage: $0 build | run <bin> <args...>"; exit 1 ;;
esac
