#!/usr/bin/env bash
# On the SERVER: build OpenMesh 11 + libQEx + QEx cmdline_tool inside $DQ/tools (no sudo, nothing outside the folder).
# Downloads: cmake (pip wheel, via uv into $DQ/.uv/buildtools) and the OpenMesh 11.0 source tarball (RWTH).
set -euo pipefail
source "$(dirname "$0")/env.sh"
T="$DQ/tools"; S="$T/src"; P="$T/local"; mkdir -p "$S" "$P" "$T/qex"
uv venv -q --allow-existing "$DQ/.uv/buildtools" && uv pip install -q --python "$DQ/.uv/buildtools/bin/python" cmake
CMAKE="$DQ/.uv/buildtools/bin/cmake"; J=${J:-8}
if [ ! -f "$P/lib/libOpenMeshCore.so" ]; then
  cd "$S"
  [ -f OpenMesh-11.0.0.tar.gz ] || curl -fL -o OpenMesh-11.0.0.tar.gz https://www.graphics.rwth-aachen.de/media/openmesh_static/Releases/11.0/OpenMesh-11.0.0.tar.gz
  tar xzf OpenMesh-11.0.0.tar.gz
  "$CMAKE" -S OpenMesh-11.0.0 -B om_build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$P" \
     -DBUILD_APPS=OFF -DOPENMESH_DOCS=OFF -DOPENMESH_BUILD_UNIT_TESTS=OFF -DOPENMESH_BUILD_PYTHON_BINDINGS=OFF > om_cmake.log
  "$CMAKE" --build om_build -j "$J" > om_build.log && "$CMAKE" --install om_build > om_install.log
fi
cd "$S"; rm -rf qex_build
"$CMAKE" -S "$DQ/server/qex_src/libQEx" -B qex_build -DCMAKE_BUILD_TYPE=Release -DBUILD_UNIT_TESTS=OFF \
   -DOPENMESH_INCLUDE_DIR="$P/include" -DOPENMESH_LIBRARY_DIR="$P/lib" \
   -DOPENMESH_CORE_LIBRARY="$P/lib/libOpenMeshCore.so" -DOPENMESH_TOOLS_LIBRARY="$P/lib/libOpenMeshTools.so" > qex_cmake.log
"$CMAKE" --build qex_build -j "$J" > qex_build.log
cp "$(find qex_build -name cmdline_tool -type f | head -1)" "$(find qex_build -name 'libQEx.so' | head -1)" "$T/qex/"
cp -P "$P"/lib/libOpenMesh*.so* "$T/qex/"
echo "built: $(ls "$T/qex")"; du -sh "$T"
