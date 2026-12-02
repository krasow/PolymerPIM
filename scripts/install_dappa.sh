#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="${1:-${ROOT}/opt/DaPPA}"
DAPPA_REPO="https://github.com/CMU-SAFARI/DaPPA.git"
DAPPA_COMMIT="044d3221dde6128a0682af2b6a45cb7f05cd360b"
PATCH="${ROOT}/scripts/patches/dappa.patch"
BUILD_DIR="${DEST_DIR}/build/release"
STAMP="${BUILD_DIR}/.polymerpim-stamp"

stamp="${DAPPA_COMMIT} $(sha256sum "${PATCH}" | cut -d' ' -f1)"
if [[ -f "${BUILD_DIR}/libdappa.so" && -f "${STAMP}" &&
      "$(cat "${STAMP}")" == "${stamp}" ]]; then
    echo "DaPPA already installed: ${DEST_DIR}"
    exit 0
fi

if [[ -z "${UPMEM_HOME:-}" ]]; then
    set +u
    source "${UPMEM_ENV:-/usr/upmem_env.sh}" >/dev/null
    set -u
fi

if [[ ! -d "${DEST_DIR}/.git" ]]; then
    [[ ! -e "${DEST_DIR}" ]] || {
        echo "Cannot install DaPPA: ${DEST_DIR} exists and is not a clone" >&2
        exit 1
    }
    git clone "${DAPPA_REPO}" "${DEST_DIR}"
fi

echo "Installing DaPPA ${DAPPA_COMMIT} to ${DEST_DIR}..."
git -C "${DEST_DIR}" fetch --quiet origin
git -C "${DEST_DIR}" checkout --quiet --force "${DAPPA_COMMIT}"
git -C "${DEST_DIR}" clean --quiet -fdx -e build
git -C "${DEST_DIR}" apply "${PATCH}"

cmake -S "${DEST_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release \
    -DDAPPA_BUILD_TESTS=OFF -DDAPPA_BUILD_EXAMPLES=OFF
cmake --build "${BUILD_DIR}" -j "$(nproc)"
echo "${stamp}" > "${STAMP}"

echo "DaPPA installed successfully to ${BUILD_DIR}/libdappa.so"
