#!/bin/sh
# Run from the Lina root under the build lock. Only the scratch copy is edited.
set -eu
out="$PWD/target/launch"
mkdir -p "$out"
src=$(mktemp -d "$out/shadow.XXXXXX")
git archive HEAD > "$src/source.tar"
tar -xf "$src/source.tar" -C "$src"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_DEBUG=0
export CARGO_TARGET_DIR="$out/cargo"
(cd "$src" && cargo build --locked --offline --release -j 3 --no-default-features -p lina-cli)
cp "$CARGO_TARGET_DIR/release/lina" "$out/lina"
python3 -B benchmarks/launch/instrument.py "$src/crates/cli/src"
(cd "$src" && cargo build --locked --offline --release -j 3 --no-default-features -p lina-cli)
cp "$CARGO_TARGET_DIR/release/lina" "$out/probe"
/usr/bin/clang -O2 benchmarks/launch/control.c -o "$out/mini"
/usr/bin/clang -O2 benchmarks/launch/control.c -Wl,-needed-liconv -o "$out/iconv"
/usr/bin/clang -O2 benchmarks/launch/parent.c -o "$out/parent"
# Size control: same dependencies, extra read-only bytes never read by main.
mkfile -n 31m "$out/padding"
/usr/bin/clang -O2 benchmarks/launch/control.c -Wl,-needed-liconv \
  -Wl,-sectcreate,__TEXT,__payload,"$out/padding" -o "$out/padded"
