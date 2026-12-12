#!/usr/bin/env bash
# On the SERVER: OpenBLAS (source tarball, no Fortran) + the NeurCross extractor, inside $DQ/tools. Needs build_qex.sh first.
set -euo pipefail
source "$(dirname "$0")/env.sh"
T="$DQ/tools"; S="$T/src"; P="$T/local"; CMAKE="$DQ/.uv/buildtools/bin/cmake"; J=${J:-16}
cd "$S"
if [ ! -f "$P/lib/libopenblas.so" ]; then
  [ -f OpenBLAS-0.3.28.tar.gz ] || curl -fL -o OpenBLAS-0.3.28.tar.gz https://github.com/OpenMathLib/OpenBLAS/releases/download/v0.3.28/OpenBLAS-0.3.28.tar.gz
  tar xzf OpenBLAS-0.3.28.tar.gz
  make -C OpenBLAS-0.3.28 -j "$J" NOFORTRAN=1 USE_OPENMP=0 NUM_THREADS=64 DYNAMIC_ARCH=0 TARGET=HASWELL COMMON_OPT="-O2 -march=native -std=gnu17" NO_LAPACK=1 NO_LAPACKE=1 > openblas_build.log 2>&1
  make -C OpenBLAS-0.3.28 PREFIX="$P" NOFORTRAN=1 TARGET=HASWELL NO_LAPACK=1 NO_LAPACKE=1 install > openblas_install.log 2>&1
fi
QEXA=$(find "$S/qex_build" -name 'libQExStatic.a' | head -1)
[ -n "$QEXA" ] || { "$CMAKE" --build "$S/qex_build" --target QExStatic -j "$J" > qexstatic.log; QEXA=$(find "$S/qex_build" -name 'libQExStatic.a' | head -1); }
NC="$DQ/server/nc_src"; rm -rf nc_build
"$CMAKE" -S "$NC" -B nc_build -DCMAKE_BUILD_TYPE=Release -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DFETCHCONTENT_SOURCE_DIR_COMISO="$NC/comiso-src" -DFETCHCONTENT_SOURCE_DIR_EIGEN="$NC/eigen-src" \
  -DBLAS_LIBRARIES="$P/lib/libopenblas.so" -DBLA_VENDOR=OpenBLAS -DCMAKE_PREFIX_PATH="$P" \
  -DQEX_SRC="$DQ/server/qex_src/libQEx" -DQEX_LIB="$QEXA" -DOM_PREFIX="$P" > nc_cmake.log 2>&1
"$CMAKE" --build nc_build -j "$J" > nc_build.log 2>&1
mkdir -p "$T/neurcross_extract"; cp nc_build/neurcross_extract "$T/neurcross_extract/"
cp -P "$P"/lib/libopenblas*.so* "$T/neurcross_extract/"; cp -P "$P"/lib/libOpenMesh*.so* "$T/neurcross_extract/"
echo "built:"; LD_LIBRARY_PATH="$T/neurcross_extract" ldd "$T/neurcross_extract/neurcross_extract" | grep -E "blas|OpenMesh|not found"
