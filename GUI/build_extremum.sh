#!/bin/sh
# 编译 C 加速内核（可选；没有它也能跑，只是慢约 2 倍）
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
CC=${CC:-cc}
case "$(uname -s)" in
  Darwin) OUT="$HERE/libextremum.dylib" ;;
  *)      OUT="$HERE/libextremum.so" ;;
esac
$CC -O3 -march=native -fPIC -shared -o "$OUT" "$HERE/extremum.c" -lm
echo "built $OUT"
