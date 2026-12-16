#!/bin/sh
set -eu
# Arguments are the llama.cpp source directory and static CMake build directory.
c++ -std=c++17 -O2 -I"$1/include" -I"$1/ggml/include" research/decode.cpp \
 "$2/src/libllama.a" "$2/ggml/src/libggml.a" "$2/ggml/src/libggml-cpu.a" \
 "$2/ggml/src/ggml-blas/libggml-blas.a" "$2/ggml/src/ggml-metal/libggml-metal.a" \
 "$2/ggml/src/libggml-base.a" -framework Accelerate -framework Foundation \
 -framework Metal -framework MetalKit -o work/decode
