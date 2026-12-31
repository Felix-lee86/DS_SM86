#!/usr/bin/env bash
# sm_86 오프라인 cubin 병렬·증분 빌드 + SASS 감사 스크립트.
#
# kernels/sm86/*.cu 를 `nvcc -O3 -arch=sm_86 -cubin --ptxas-options=-v`로 컴파일하고,
# `cuobjdump --dump-sass`로 함수별 레지스터 수(최대 R 인덱스), STACK spill(STL/LDL), BSSY 개수를 집계해
# TSV 리포트로 남긴다.
#   - 병렬: `JOBS`(기본 nproc, 최대 16)개 nvcc를 동시에 돌린다(소스 큰 순서로 시작).
#   - 증분: `nvcc -M` 의존 파일(kernels/sm86 안) 내용 + nvcc 버전·플래그 해시를 `<stem>.stamp`에 기록,
#           같으면 건너뛴다(.cu/.cuh 1줄 수정 → 영향받는 모듈만 재컴파일). `FORCE=1`이면 전부 재빌드.
#   - 대상 지정: 인자로 stem(또는 glob, 예: `qwen4_fitq_*`)을 주면 그것만 빌드한다. 인자 없으면 전부.
#   - `AUDIT=0`이면 cuobjdump SASS 감사를 건너뛴다(반복 개발용, 기본 1).
#
# 빠른 반복(Rust 재컴파일 0초):
#   OUT_DIR=build/sm86-cubins AUDIT=0 bash scripts/build_sm86_cubins.sh qwen4_fitq_moe_sm86
#   DS_RUNTIME_CUBIN_DIR=build/sm86-cubins ./target/release/ds-server ...
#
# Linux 서버의 `strata-opt:sm86` 컨테이너 안에서 실행하는 것을 기준으로 하며,
# 호스트에 nvcc가 없고 docker + strata-opt:sm86 이미지가 있으면 컨테이너로 자동 재진입한다.
#
# 사용법:
#   bash scripts/build_sm86_cubins.sh [stem|glob ...]
#   NVCC=/usr/local/cuda/bin/nvcc OUT_DIR=/tmp/sm86 JOBS=12 bash scripts/build_sm86_cubins.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
KERNEL_DIR="${KERNEL_DIR:-${ROOT_DIR}/kernels/sm86}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/build/sm86-cubins}"
DOCKER_IMAGE="${DOCKER_IMAGE:-strata-opt:sm86}"
AUDIT="${AUDIT:-1}"
FORCE="${FORCE:-0}"
NVCC_FLAGS="-O3 -arch=sm_86 -cubin --ptxas-options=-v"

# 명시 환경변수가 없으면 PATH → /usr/local/cuda/bin 순으로 도구를 자동 탐색한다.
find_tool() {
  local explicit="$1" default_name="$2" cuda_path="$3"
  if [[ -n "${explicit}" ]]; then
    printf '%s\n' "${explicit}"
    return 0
  fi
  if command -v "${default_name}" >/dev/null 2>&1; then
    command -v "${default_name}"
    return 0
  fi
  if [[ -x "${cuda_path}" ]]; then
    printf '%s\n' "${cuda_path}"
    return 0
  fi
  printf '%s\n' "${default_name}"
}

NVCC="$(find_tool "${NVCC:-}" nvcc /usr/local/cuda/bin/nvcc)"
CUOBJDUMP="$(find_tool "${CUOBJDUMP:-}" cuobjdump /usr/local/cuda/bin/cuobjdump)"

# 호스트에 nvcc가 없으면 strata-opt:sm86 컨테이너에서 동일 스크립트를 재실행한다.
if ! command -v "${NVCC}" >/dev/null 2>&1; then
  if command -v docker >/dev/null 2>&1 \
    && docker image inspect "${DOCKER_IMAGE}" >/dev/null 2>&1; then
    echo "[build_sm86_cubins] 호스트 nvcc 없음 -> ${DOCKER_IMAGE} 컨테이너로 실행"
    KERNEL_REL="${KERNEL_DIR#"${ROOT_DIR}"/}"
    if [[ "${KERNEL_REL}" == "${KERNEL_DIR}" ]]; then
      KERNEL_REL="kernels/sm86"
    fi
    OUT_REL="${OUT_DIR#"${ROOT_DIR}"/}"
    if [[ "${OUT_REL}" == "${OUT_DIR}" ]]; then
      OUT_REL="build/sm86-cubins"
    fi
    exec docker run --rm \
      --entrypoint "" \
      -v "${ROOT_DIR}:/work" \
      -w /work \
      -e "KERNEL_DIR=/work/${KERNEL_REL}" \
      -e "OUT_DIR=/work/${OUT_REL}" \
      -e "NVCC=${NVCC}" \
      -e "CUOBJDUMP=${CUOBJDUMP}" \
      -e "JOBS=${JOBS:-}" \
      -e "AUDIT=${AUDIT}" \
      -e "FORCE=${FORCE}" \
      "${DOCKER_IMAGE}" \
      bash scripts/build_sm86_cubins.sh "$@"
  fi
  echo "[build_sm86_cubins] 오류: nvcc(${NVCC})를 찾을 수 없고 ${DOCKER_IMAGE} 컨테이너도 없습니다." >&2
  exit 127
fi

if ! command -v "${CUOBJDUMP}" >/dev/null 2>&1; then
  echo "[build_sm86_cubins] 오류: cuobjdump(${CUOBJDUMP})를 찾을 수 없습니다." >&2
  exit 127
fi

if [[ ! -d "${KERNEL_DIR}" ]]; then
  echo "[build_sm86_cubins] 오류: 커널 디렉터리 없음: ${KERNEL_DIR}" >&2
  exit 1
fi

# ptxas -v 로그를 함수별 맵으로 변환한다.
# `Compiling entry function '<mangled>'` 블록마다 그 뒤의
# `Used N registers` / `bytes stack frame` / `bytes spill *`를
# 해당 함수에만 귀속시켜 `name<TAB>regs<TAB>stack<TAB>spill_stores<TAB>spill_loads`로 쓴다.
# (첫 발생값 전역 추출 금지: 함수가 여러 개인 cubin에서 전부 첫 함수 값으로 오염됨.)
parse_ptxas_map() {
  local log="$1" map_file="$2"
  awk '
    function flush() {
      if (cur != "") printf "%s\t%d\t%d\t%d\t%d\n", cur, regs, stack, ss, sl
    }
    /Compiling entry function/ {
      flush()
      cur = ""; regs = 0; stack = 0; ss = 0; sl = 0
      nq = split($0, qparts, sprintf("%c", 39))
      if (nq >= 3 && qparts[2] != "") {
        cur = qparts[2]
      } else if (NF >= 4) {
        cur = $4
      }
      next
    }
    cur != "" {
      if (match($0, /Used [0-9]+ registers/)) regs = substr($0, RSTART + 5, RLENGTH - 5) + 0
      if (match($0, /[0-9]+ bytes stack frame/)) stack = substr($0, RSTART, RLENGTH) + 0
      if (match($0, /[0-9]+ bytes spill stores/)) ss = substr($0, RSTART, RLENGTH) + 0
      if (match($0, /[0-9]+ bytes spill loads/)) sl = substr($0, RSTART, RLENGTH) + 0
    }
    END { flush() }
  ' "${log}" > "${map_file}"
}

# SASS에서 함수별 지표를 추출해 `out_file`에 쓴다(헤더 없음).
# 인자: cubin 파일명, SASS 파일, ptxas 함수별 맵 파일, 출력 파일
audit_sass() {
  local cubin_name="$1" sass_file="$2" ptxas_map="$3" out_file="$4"

  awk -v cubin="${cubin_name}" '
    FNR == NR {
      regs[$1] = $2 + 0; stack[$1] = $3 + 0
      ss[$1] = $4 + 0; sl[$1] = $5 + 0
      next
    }
    function flush() {
      if (name == "") return
      printf "%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n",
        cubin, name, max_reg + 1,
        (name in regs ? regs[name] : 0), (name in stack ? stack[name] : 0),
        (name in ss ? ss[name] : 0), (name in sl ? sl[name] : 0), bssy, stl, ldl
    }
    /^[[:space:]]*Function : / {
      flush()
      name = $0
      sub(/^[[:space:]]*Function : /, "", name)
      sub(/[[:space:]]+$/, "", name)
      max_reg = -1; bssy = 0; stl = 0; ldl = 0
      next
    }
    name != "" {
      line = $0
      if (match(line, /(^|[^A-Za-z0-9_])BSSY([^A-Za-z0-9_]|$)/)) bssy++
      if (match(line, /(^|[^A-Za-z0-9_])STL([^A-Za-z0-9_]|$)/)) stl++
      if (match(line, /(^|[^A-Za-z0-9_])LDL([^A-Za-z0-9_]|$)/)) ldl++
      rest = line
      while (match(rest, /(^|[^A-Za-z0-9_])R[0-9]+/)) {
        token = substr(rest, RSTART, RLENGTH)
        sub(/[^R0-9]/, "", token)
        reg = substr(token, 2) + 0
        if (reg > max_reg) max_reg = reg
        rest = substr(rest, RSTART + RLENGTH)
      }
    }
    END { flush() }
  ' "${ptxas_map}" "${sass_file}" > "${out_file}"
}

# 의존 해시: nvcc 버전 + 플래그 + `nvcc -M`이 보고한 kernels/sm86 안 파일 내용(.cu 자신 포함).
dep_hash() {
  local cu="$1"
  {
    printf '%s\n%s\n' "${NVCC_VERSION}" "${NVCC_FLAGS}"
    "${NVCC}" -M -arch=sm_86 "-I${KERNEL_DIR}" "${cu}" 2>/dev/null \
      | tr -d '\\' | tr ' ' '\n' \
      | grep -F "${KERNEL_DIR}/" | sort -u \
      | while IFS= read -r dep; do
          printf '%s\n' "${dep##*/}"
          cat "${dep}"
        done
  } | sha256sum | cut -d' ' -f1
}

# stem 1개 빌드(+감사). 종료코드 0=성공(빌드/건너뜀), 1=실패. 상태는 `<stem>.status`에 기록한다.
build_one() {
  local stem="$1"
  local cu="${KERNEL_DIR}/${stem}.cu"
  local cubin="${OUT_DIR}/${stem}.cubin"
  local stamp="${OUT_DIR}/${stem}.stamp"
  local ptxas_log="${OUT_DIR}/${stem}.ptxas.log"
  local ptxas_map="${OUT_DIR}/${stem}.ptxas.map"
  local sass_file="${OUT_DIR}/${stem}.sass"
  local audit_file="${OUT_DIR}/${stem}.audit.tsv"
  local status_file="${OUT_DIR}/${stem}.status"
  local hash t0 t1 built=0

  hash="$(dep_hash "${cu}")"
  if [[ "${FORCE}" != "1" && -s "${cubin}" && -f "${stamp}" && "$(cat "${stamp}")" == "${hash}" ]]; then
    printf 'skip\t0\n' > "${status_file}"
    echo "[build_sm86_cubins] 최신: ${stem}"
  else
    t0="$(date +%s%N)"
    rm -f "${stamp}" "${status_file}"
    # shellcheck disable=SC2086
    if ! "${NVCC}" ${NVCC_FLAGS} "-I${KERNEL_DIR}" "${cu}" -o "${cubin}" >"${ptxas_log}" 2>&1; then
      printf 'fail\t0\n' > "${status_file}"
      echo "[build_sm86_cubins] 오류: ${stem}.cu 컴파일 실패" >&2
      cat "${ptxas_log}" >&2
      return 1
    fi
    t1="$(date +%s%N)"
    printf '%s' "${hash}" > "${stamp}"
    printf 'built\t%d\n' $(( (t1 - t0) / 1000000 )) > "${status_file}"
    built=1
    printf '[build_sm86_cubins] nvcc %s.cu -> %s.cubin (%d.%03d s)\n' "${stem}" "${stem}" \
      $(( (t1 - t0) / 1000000000 )) $(( ((t1 - t0) / 1000000) % 1000 ))
  fi

  if [[ "${AUDIT}" == "1" ]]; then
    # 새로 빌드했거나 감사 결과가 없으면 SASS를 (재)추출한다.
    if [[ "${built}" == "1" || ! -s "${audit_file}" ]]; then
      if ! "${CUOBJDUMP}" --dump-sass "${cubin}" >"${sass_file}" 2>&1; then
        echo "[build_sm86_cubins] 오류: ${stem}.cubin SASS 덤프 실패" >&2
        cat "${sass_file}" >&2
        printf 'fail\t0\n' > "${status_file}"
        return 1
      fi
      parse_ptxas_map "${ptxas_log}" "${ptxas_map}"
      audit_sass "${stem}.cubin" "${sass_file}" "${ptxas_map}" "${audit_file}"
    fi
  fi
  return 0
}

# 워커 모드: `build_sm86_cubins.sh --one <stem>` (xargs가 병렬로 호출한다).
if [[ "${1:-}" == "--one" ]]; then
  NVCC_VERSION="$("${NVCC}" --version | tail -1)"
  build_one "$2"
  exit $?
fi

# ---- 대상 stem 결정 ----
shopt -s nullglob
declare -a ALL_STEMS=()
# 큰 소스부터 시작해 병렬 꼬리를 줄인다(`ls -S`).
while IFS= read -r f; do
  ALL_STEMS+=("$(basename "${f}" .cu)")
done < <(ls -S "${KERNEL_DIR}"/*.cu 2>/dev/null)
shopt -u nullglob
if [[ ${#ALL_STEMS[@]} -eq 0 ]]; then
  echo "[build_sm86_cubins] 오류: ${KERNEL_DIR}에 *.cu 파일이 없습니다." >&2
  exit 1
fi

declare -a STEMS=()
if [[ $# -eq 0 ]]; then
  STEMS=("${ALL_STEMS[@]}")
else
  for pat in "$@"; do
    pat="${pat%.cu}"
    matched=0
    for s in "${ALL_STEMS[@]}"; do
      # shellcheck disable=SC2053
      if [[ "${s}" == ${pat} ]]; then
        STEMS+=("${s}")
        matched=1
      fi
    done
    if [[ "${matched}" -eq 0 ]]; then
      echo "[build_sm86_cubins] 오류: 일치하는 .cu 없음: ${pat}" >&2
      exit 1
    fi
  done
  mapfile -t STEMS < <(printf '%s\n' "${STEMS[@]}" | awk '!seen[$0]++')
fi

mkdir -p "${OUT_DIR}"
if [[ $# -eq 0 ]]; then
  # 전체 빌드: 사라진(이름 변경·분할된) .cu의 고아 산출물을 지워 런타임 오버라이드가 낡은 cubin을 집지 않게 한다.
  for f in "${OUT_DIR}"/*.cubin; do
    [[ -e "${f}" ]] || continue
    base="$(basename "${f}" .cubin)"
    if [[ ! -f "${KERNEL_DIR}/${base}.cu" ]]; then
      rm -f "${OUT_DIR}/${base}".{cubin,stamp,ptxas.log,ptxas.map,sass,audit.tsv,status}
    fi
  done
fi

JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
if (( JOBS > 16 )); then JOBS=16; fi
if (( JOBS > ${#STEMS[@]} )); then JOBS=${#STEMS[@]}; fi

NVCC_VERSION="$("${NVCC}" --version | tail -1)"
T_START="$(date +%s%N)"
echo "[build_sm86_cubins] ${#STEMS[@]}개 모듈, JOBS=${JOBS}, AUDIT=${AUDIT}, FORCE=${FORCE}"

export NVCC CUOBJDUMP KERNEL_DIR OUT_DIR AUDIT FORCE
FAILED=0
printf '%s\n' "${STEMS[@]}" \
  | xargs -P "${JOBS}" -I{} bash "${BASH_SOURCE[0]}" --one {} || FAILED=1
T_END="$(date +%s%N)"

if [[ "${FAILED}" -ne 0 ]]; then
  echo "[build_sm86_cubins] 실패한 모듈이 있습니다(위 오류 참조)." >&2
  exit 1
fi

BUILT=0; SKIPPED=0
for s in "${STEMS[@]}"; do
  case "$(cut -f1 "${OUT_DIR}/${s}.status" 2>/dev/null)" in
    built) BUILT=$((BUILT + 1)) ;;
    skip) SKIPPED=$((SKIPPED + 1)) ;;
  esac
done
WALL_MS=$(( (T_END - T_START) / 1000000 ))
printf '[build_sm86_cubins] 빌드 %d · 최신 %d · 벽시계 %d.%03d s\n' "${BUILT}" "${SKIPPED}" \
  $((WALL_MS / 1000)) $((WALL_MS % 1000))

if [[ "${AUDIT}" != "1" ]]; then
  echo "[build_sm86_cubins] AUDIT=0: SASS 감사 생략"
  exit 0
fi

# 모듈별 감사 행을 합쳐 TSV 리포트(전체 stem 기준)로 만든다. 일부 stem만 빌드해도 기존 결과를 유지한다.
REPORT="${OUT_DIR}/sass_audit.tsv"
printf 'cubin\tsymbol\tregisters_max\tptxas_registers\tstack_frame_bytes\tspill_stores\tspill_loads\tbssy\tstl\tldl\n' > "${REPORT}"
for s in "${ALL_STEMS[@]}"; do
  [[ -s "${OUT_DIR}/${s}.audit.tsv" ]] && cat "${OUT_DIR}/${s}.audit.tsv" >> "${REPORT}"
done
sort -t$'\t' -k1,1 -k2,2 -o "${REPORT}.body" <(tail -n +2 "${REPORT}")
{ head -1 "${REPORT}"; cat "${REPORT}.body"; } > "${REPORT}.tmp" && mv "${REPORT}.tmp" "${REPORT}" && rm -f "${REPORT}.body"

TOTAL_BSSY="$(awk -F'\t' 'NR > 1 { s += $8 } END { print s + 0 }' "${REPORT}")"
TOTAL_SPILL="$(awk -F'\t' 'NR > 1 { s += $6 + $7 } END { print s + 0 }' "${REPORT}")"
TOTAL_STACK="$(awk -F'\t' 'NR > 1 { s += ($5 > 0) } END { print s + 0 }' "${REPORT}")"
TOTAL_LSTL="$(awk -F'\t' 'NR > 1 { s += ($9 + $10 > 0) } END { print s + 0 }' "${REPORT}")"
FUNC_COUNT="$(awk -F'\t' 'NR > 1 { c++ } END { print c + 0 }' "${REPORT}")"
CUBIN_COUNT="$(awk -F'\t' 'NR > 1 { print $1 }' "${REPORT}" | sort -u | wc -l)"
echo "[build_sm86_cubins] SASS 감사 (${REPORT})"
echo "[build_sm86_cubins] 완료: cubin ${CUBIN_COUNT}개, 함수 ${FUNC_COUNT}개, BSSY ${TOTAL_BSSY}, spill bytes ${TOTAL_SPILL}, stack>0 함수 ${TOTAL_STACK}, LDL/STL 보유 함수 ${TOTAL_LSTL}"
