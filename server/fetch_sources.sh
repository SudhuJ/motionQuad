#!/usr/bin/env bash
# Fetch the third-party C++ sources used by build_qex.sh and build_neurcross_extract.sh, at the exact revisions used
# for every result in this repository. They are not committed (GPL/MPL code, ~120 MB); run this once on the machine
# that builds the extractors (it needs git and network access). Re-running is a no-op if the folders exist.
#   libQEx   https://github.com/hcebke/libQEx      c0a4dc69d9b22685d07ea4c8f1ea4e92dd407264 + patches/libqex.patch
#            (cmake_minimum_required 3.5, cmdline_tool built as C++17; no source changes)
#   libigl   https://github.com/libigl/libigl      v2.5.0 (fdaac01bcc52888994f7afd029dcc045dd408484)
#   CoMISo   https://github.com/libigl/CoMISo      536440e714f412e7ef6c0b96b90ba37b1531bb39 (libigl's pinned revision)
#   Eigen    https://gitlab.com/libeigen/eigen     3.4.0 (libigl's pinned revision)
set -euo pipefail
cd "$(dirname "$0")"
get() {  # get <dir> <url> <rev>
  [ -d "$1" ] && { echo "have $1"; return; }
  git init -q "$1" && git -C "$1" remote add origin "$2"
  git -C "$1" fetch -q --depth 1 origin "$3" && git -C "$1" checkout -q FETCH_HEAD
  rm -rf "$1/.git"
  echo "fetched $1"
}
if [ ! -d qex_src/libQEx ]; then
  get qex_src/libQEx https://github.com/hcebke/libQEx.git c0a4dc69d9b22685d07ea4c8f1ea4e92dd407264
  patch -d qex_src/libQEx -p1 < patches/libqex.patch
fi
get nc_src/libigl https://github.com/libigl/libigl.git fdaac01bcc52888994f7afd029dcc045dd408484
get nc_src/comiso-src https://github.com/libigl/CoMISo.git 536440e714f412e7ef6c0b96b90ba37b1531bb39
get nc_src/eigen-src https://gitlab.com/libeigen/eigen.git 3.4.0
