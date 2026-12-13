#!/usr/bin/env bash
# Unpacks OpenBLAS's official Windows x64 build (DLL, import library, cblas.h) into $1.
set -euo pipefail
version=0.3.34
sha256=e9cb6134541f36c27346d5fc5995652f060fba227cebbbabcbda5a5a44d7c76b
zip=openblas-download.zip
curl --retry 5 --retry-delay 10 -fsSL -o "$zip" \
  "https://github.com/OpenMathLib/OpenBLAS/releases/download/v$version/OpenBLAS-$version-x64.zip"
echo "$sha256  $zip" | sha256sum -c -
7z x -bd -o"$1" "$zip" >/dev/null
rm "$zip"
