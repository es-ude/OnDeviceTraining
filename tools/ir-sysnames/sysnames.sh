#!/usr/bin/env bash
# Lists the names the C library headers declare in a compiler's default mode, the data of
# python/odt/ir/sysnames.py. It reads the C library headers ir2c's output includes, itself
# or through the framework headers, without -std, as a build of the generated files does;
# run it once per supported toolchain and take the union (see sysnames.py).
# Usage: tools/ir-sysnames/sysnames.sh <cc> <out-prefix>
# Writes <out-prefix>.{macros,tstems,tags,headers}: the object-like macros without a
# leading underscore, the stems X of the X_t typedefs, the struct, union and enum tags,
# and the base names of the headers that sit directly in an include directory (those an
# #include <X.h> finds, which a generated X.h on -I would shadow).
set -euo pipefail
cc="$1"
out="$2"
dir="$(mktemp -d)"
trap 'rm -rf "$dir"' EXIT
src="$dir/sysnames.c"
printf '#include <%s.h>\n' stddef stdbool stdint stdlib stdio string math limits >"$src"
"$cc" -E "$src" >"$dir/sysnames.i"

# a toolchain may declare no name of a kind (newlib 4.4 has no tag): no match is no error
matches() { grep -oE "$1" || true; }

"$cc" -E -dM "$src" | awk '$1 == "#define" && $2 !~ /\(/ && $2 !~ /^_/ { print $2 }' \
    | sort -u >"$out.macros"
matches '\b[a-zA-Z][a-zA-Z0-9_]*_t\b' <"$dir/sysnames.i" | sed 's/_t$//' | sort -u >"$out.tstems"
matches '\b(struct|union|enum)[[:space:]]+[a-zA-Z][a-zA-Z0-9_]*' <"$dir/sysnames.i" \
    | awk '{ print $2 }' | sort -u >"$out.tags"
"$cc" -M "$src" | tr ' \\' '\n\n' | matches '/include/[A-Za-z][A-Za-z0-9_]*\.h$' \
    | sed -E 's#.*/##; s#\.h$##' | sort -u >"$out.headers"
wc -l "$out".macros "$out".tstems "$out".tags "$out".headers | sed '$d'
