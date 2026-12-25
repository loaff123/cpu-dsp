#!/bin/sh
# make_ref_lib.sh <libarmral.a> <out.a> [cross-prefix]
# Copy real ArmRAL into one relocatable object whose armral_* functions are
# renamed ref_armral_* and whose other symbols are local, so it links into
# the same program as libarmral_compat (tests and benchmarks only).
set -e
in=$1; out=$2; pfx=${3:-}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
${pfx}ld -r --whole-archive "$in" -o "$tmp/all.o"
${pfx}objcopy --wildcard --keep-global-symbol='armral_*' "$tmp/all.o"
${pfx}nm --defined-only -g "$tmp/all.o" | awk '$3 ~ /^armral_/ {print $3, "ref_" $3}' > "$tmp/map"
${pfx}objcopy --redefine-syms="$tmp/map" "$tmp/all.o"
rm -f "$out"
${pfx}ar qc "$out" "$tmp/all.o"
${pfx}ranlib "$out"
