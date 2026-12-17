#!/usr/bin/env bash
# Builds the versions whose compiler is installed. Binaries go to build/.
set -u
cd "$(dirname "$0")/.."
mkdir -p build
status=0
if command -v g++ >/dev/null; then
  g++ -std=c++17 -O3 -march=native -ffp-contract=off -pthread src/injector.cpp -o build/injector_cpp && echo "C++   built" || status=1
else echo "C++   skipped (g++ not found)"; fi
if command -v rustc >/dev/null; then
  rustc --edition 2021 -C opt-level=3 -C target-cpu=native src/injector.rs -o build/injector_rs && echo "Rust  built" || status=1
else echo "Rust  skipped (rustc not found)"; fi
if command -v go >/dev/null; then
  # v3 needs an x86-64 CPU from about 2015 on; run with GOAMD64=v1 for older ones
  GOAMD64="${GOAMD64:-v3}" go build -o build/injector_go src/injector.go && echo "Go    built" || status=1
else echo "Go    skipped (go not found)"; fi
command -v julia >/dev/null && echo "Julia found (no build needed)" || echo "Julia skipped (julia not found)"
exit $status
