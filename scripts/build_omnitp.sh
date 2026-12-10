#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-q4_35b}"
ARCH="${ARCH:-75}"
TRANSPORT="${TRANSPORT:-both}"
CARDS="${CARDS:-2}"
RUN_TESTS="${RUN_TESTS:-0}"
PARALLEL="${PARALLEL:-$(nproc 2>/dev/null || echo 4)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SPLIT_WRAPPER="${SCRIPT_DIR}/split_cmake"
BUILD_ROOT="${BUILD_ROOT:-$(dirname "${REPO_ROOT}")/OmniTP-build}"

case "${MODEL}" in
  q4_35b)
    if [[ ! "${CARDS}" =~ ^(2|4|8)$ ]]; then
      echo "ERROR: MODEL=q4_35b requires CARDS in {2,4,8}, got ${CARDS}" >&2
      exit 1
    fi
    ;;
  fnx)
    if [[ ! "${CARDS}" =~ ^(2|3|4)$ ]]; then
      echo "ERROR: MODEL=fnx requires CARDS in {2,3,4}, got ${CARDS}" >&2
      exit 1
    fi
    ;;
  *)
    echo "ERROR: MODEL must be q4_35b or fnx, got ${MODEL}" >&2
    exit 1
    ;;
esac

if command -v ninja >/dev/null 2>&1; then
  GEN_ARGS=(-G Ninja)
else
  GEN_ARGS=()
fi

case "${TRANSPORT}" in
  both) TRANSPORTS=(nvlink hostring) ;;
  nvlink|hostring) TRANSPORTS=("${TRANSPORT}") ;;
  *)
    echo "ERROR: TRANSPORT must be nvlink, hostring, or both (got ${TRANSPORT})" >&2
    exit 1
    ;;
esac

mkdir -p "${BUILD_ROOT}/engines"
BUILD_ROOT="$(cd "${BUILD_ROOT}" && pwd)"

for tr in "${TRANSPORTS[@]}"; do
  nvlink_flag="OFF"
  [[ "${tr}" == "nvlink" ]] && nvlink_flag="ON"
  build_dir="${BUILD_ROOT}/${MODEL}-sm${ARCH}-${tr}"
  echo "=== [OmniTP] Building model=${MODEL} arch=sm_${ARCH} cards=${CARDS} transport=${tr} ==="
  cmake "${GEN_ARGS[@]}" \
    -S "${SPLIT_WRAPPER}" \
    -B "${build_dir}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="${ARCH}" \
    -DSTRATA_SPLIT_ARCH="${ARCH}" \
    -DSTRATA_SPLIT_CARDS="${CARDS}" \
    -DSTRATA_SPLIT_MODEL="${MODEL}" \
    -DOMNITP_NVLINK_P2P="${nvlink_flag}" \
    -DSTRATA_BUILD_TESTS=ON

  cmake --build "${build_dir}" --parallel "${PARALLEL}"

  exe_path="${build_dir}/split/omnitp-tp${CARDS}"
  if [[ ! -f "${exe_path}" || ! -x "${exe_path}" ]]; then
    echo "ERROR: Expected executable missing or not executable: ${exe_path}" >&2
    exit 1
  fi
  module_path="${BUILD_ROOT}/engines/omnitp-${MODEL}-sm${ARCH}-tp${CARDS}-${tr}"
  cp "${build_dir}/omnitp" "${BUILD_ROOT}/omnitp"
  cp "${exe_path}" "${module_path}"
  echo "[OmniTP] Built: ${module_path}"

  if [[ "${RUN_TESTS}" == "1" ]]; then
    echo "=== [OmniTP] Running unit tests (${MODEL} sm_${ARCH} ${tr}) ==="
    ctest --test-dir "${build_dir}" --output-on-failure --timeout 120
  fi
done

echo "[OmniTP] Launcher: ${BUILD_ROOT}/omnitp"
