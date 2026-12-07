#!/bin/sh
set -eu
if [ "$#" -ne 2 ]; then
    echo "usage: sh build.sh PATCHED_LIBANE_DIR OUTPUT_DIR" >&2
    exit 2
fi
src=$(dirname "$0")
mkdir -p "$2"
"${CC:-cc}" -O2 -Wall -Wextra -Werror -fPIC -shared -Wl,-z,defs \
    -I"$1" "$src/face_api.c" "$1/libane.a" -o "$2/libface.so"
"${CC:-cc}" -O3 -march=armv8.4-a+fp16+fp16fml -fPIC -shared \
    "$src/host_projection.c" -pthread -o "$2/libproj.so"
"${CC:-cc}" -O2 -fPIC -shared -Wl,-z,defs -I"$1" "$src/clip/resident.c" \
    "$1/libane.a" -o "$2/libclip-resident.so"
"${CC:-cc}" -O3 -march=armv8.2-a+fp16 -fPIC -shared "$src/clip/fast_io.c" \
    -o "$2/libclip-io.so"
"${CC:-cc}" -O3 -march=armv8.2-a+fp16 -fPIC -shared -fopenmp \
    "$src/clip/fast_math.c" "$src/clip/attention2.c" "$src/clip/gelu2.c" -lm \
    -o "$2/libclip-math.so"
