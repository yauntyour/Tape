#!/usr/bin/env bash
# ============================================================================
# tests/run_all_tests.sh — 一键跑完整套测试（CMake 构建 + ctest + 全部示例）
#
# 和 tests/run_tests.sh 的区别：
#   tests/run_tests.sh  自己用 g++ 逐个编译（CPU-only、不走 CMake、不含 examples）
#   这个脚本            复用/新建 CMake build 目录，把三部分按顺序跑一遍：
#                         1) ctest 注册的全部自检程序（tests/*.cpp，含 CUDA 对拍）
#                         2) example/ 下的 5 个示例（tape_example1..5）
#                         3) 可选：tests/run_tests.sh（g++ 版）与 PyTorch 权重对齐
#                       最后给一张汇总表，任何一项失败都返回非 0。
#
# 用法：
#   ./tests/run_all_tests.sh                # 缺 build 就先配置，然后构建 + 全跑
#   ./tests/run_all_tests.sh --no-build     # 不重新配置/编译，直接跑（build 必须已就绪）
#   ./tests/run_all_tests.sh --cpu          # 示例强制 CPU（默认 auto）
#   ./tests/run_all_tests.sh --cuda         # 示例强制 CUDA（build 需带 CUDA，否则示例自己报错）
#   ./tests/run_all_tests.sh --steps 60     # example1 的训练步数（默认 20，跑得快）
#   ./tests/run_all_tests.sh --with-script  # 再加跑 tests/run_tests.sh（独立 g++ 构建）
#   ./tests/run_all_tests.sh --with-python  # 再加跑 example/gpt_torch_check.py（需 torch+safetensors）
#   ./tests/run_all_tests.sh --ctest-only   # 只跑 ctest 自检程序，不跑示例
#   ./tests/run_all_tests.sh --build-dir build --jobs 8 --timeout 900
#
# 环境变量：TAPE_BUILD_DIR / TAPE_TEST_TIMEOUT / TAPE_TEST_THREADS 也可覆盖默认值。
# 日志：<build>/test_logs/*.log（失败时脚本会打印末尾 25 行）。
# ============================================================================
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${TAPE_BUILD_DIR:-$ROOT/build}"
STEPS=20
THREADS="${TAPE_TEST_THREADS:-8}"
DEVICE=auto
TIMEOUT="${TAPE_TEST_TIMEOUT:-600}"
DO_BUILD=1
DO_CTEST=1
DO_EXAMPLES=1
WITH_SCRIPT=0
WITH_PYTHON=0
JOBS=""
CTEST_JOBS=1

usage() {
    sed -n '2,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --build-dir)  BUILD="$2"; shift 2 ;;
        --jobs|-j)    JOBS="$2"; shift 2 ;;
        --ctest-jobs) CTEST_JOBS="$2"; shift 2 ;;
        --steps)      STEPS="$2"; shift 2 ;;
        --threads)    THREADS="$2"; shift 2 ;;
        --timeout)    TIMEOUT="$2"; shift 2 ;;
        --cpu)        DEVICE=cpu; shift ;;
        --cuda)       DEVICE=cuda; shift ;;
        --no-build)   DO_BUILD=0; shift ;;
        --with-script) WITH_SCRIPT=1; shift ;;
        --with-python) WITH_PYTHON=1; shift ;;
        --ctest-only) DO_EXAMPLES=0; shift ;;
        --help|-h)    usage 0 ;;
        *) echo "未知参数：$1（--help 看用法）" >&2; exit 2 ;;
    esac
done

# 相对路径的 --build-dir 相对仓库根解释，方便任意目录下调用
case "$BUILD" in
    /* | ?:*) : ;;
    *) BUILD="$ROOT/$BUILD" ;;
esac

if [ -z "$JOBS" ]; then
    JOBS="$( (command -v nproc >/dev/null 2>&1 && nproc) \
             || (command -v getconf >/dev/null 2>&1 && getconf _NPROCESSORS_ONLN) \
             || echo 4 )"
fi

# 只有 GNU coreutils 的 timeout 支持 -k；Windows 自带的 timeout.exe 语法完全不同，
# 遇到它就退化成不包超时（否则示例会被误杀）
HAVE_TIMEOUT=0
if command -v timeout >/dev/null 2>&1 && timeout --version 2>/dev/null | grep -q 'GNU coreutils'; then
    HAVE_TIMEOUT=1
fi

if [ -t 1 ]; then
    C_OK=$'\033[32m'; C_ERR=$'\033[31m'; C_DIM=$'\033[2m'; C_OFF=$'\033[0m'
else
    C_OK=""; C_ERR=""; C_DIM=""; C_OFF=""
fi

LOGS="$BUILD/test_logs"
OUTDIR="$BUILD/test_out"
mkdir -p "$LOGS"

# ---------------------------------------------------------------------------
# 结果记录 + 单个步骤执行器
# ---------------------------------------------------------------------------
TOTAL=0
FAILS=0
declare -a R_NAME=() R_STATUS=() R_SECS=()
T_START=$SECONDS

record() {  # record <name> <PASS|FAIL|SKIP> <secs>
    R_NAME+=("$1"); R_STATUS+=("$2"); R_SECS+=("$3")
    TOTAL=$((TOTAL + 1))
    if [ "$2" = "FAIL" ]; then FAILS=$((FAILS + 1)); fi
}

# 在仓库根目录执行命令并计时；输出进日志，失败时回显末尾若干行
step() {  # step <name> <logfile> <cmd...>
    local name="$1" log="$2"; shift 2
    local t0=$SECONDS
    printf '  %-30s ' "$name"
    if ( cd "$ROOT" && run_guarded "$@" ) >"$log" 2>&1; then
        local d=$((SECONDS - t0))
        printf '%sPASS%s %s(%ss)%s\n' "$C_OK" "$C_OFF" "$C_DIM" "$d" "$C_OFF"
        record "$name" PASS "$d"
    else
        local rc=$? d=$((SECONDS - t0))
        printf '%sFAIL%s %s(%ss, rc=%s)%s\n' "$C_ERR" "$C_OFF" "$C_DIM" "$d" "$rc" "$C_OFF"
        tail -n 25 "$log" | sed 's/^/      | /'
        printf '      | 完整日志：%s\n' "$log"
        record "$name" FAIL "$d"
    fi
}

# 统一的超时包装（GNU timeout 才带 -k，见上面的 HAVE_TIMEOUT 探测）
run_guarded() {
    if [ "$HAVE_TIMEOUT" = "1" ]; then
        timeout -k 10 "$TIMEOUT" "$@"
    else
        "$@"
    fi
}

banner() { printf '\n%s== %s ==%s\n' "$C_DIM" "$1" "$C_OFF"; }

find_exe() {  # find_exe <path-without-suffix>；Windows/MSYS 上可能是 .exe
    local b="$1"
    if [ -x "$b" ]; then printf '%s' "$b"; return 0; fi
    if [ -x "$b.exe" ]; then printf '%s' "$b.exe"; return 0; fi
    return 1
}

# ---------------------------------------------------------------------------
echo "Tape 全量测试"
echo "  仓库:      $ROOT"
echo "  build:     $BUILD"
echo "  并行:      构建 -j $JOBS, ctest -j $CTEST_JOBS"
echo "  示例:      device=$DEVICE, example1 steps=$STEPS, threads=$THREADS, 单项超时 ${TIMEOUT}s"

# ---------------------------------------------------------------------------
banner "1/4 配置与构建"
# ---------------------------------------------------------------------------
if [ "$DO_BUILD" = "0" ]; then
    echo "  --no-build：跳过配置与编译"
else
    if [ -f "$BUILD/CMakeCache.txt" ]; then
        # 复用现有缓存：只把测试/示例两个开关补成 ON，编译器、CUDA、BLAS 等保持原样
        if grep -q '^TAPE_BUILD_TESTS:BOOL=ON' "$BUILD/CMakeCache.txt" \
           && grep -q '^TAPE_BUILD_EXAMPLES:BOOL=ON' "$BUILD/CMakeCache.txt"; then
            echo "  [configure] 复用已有缓存（tests/examples 已开）"
        else
            echo "  [configure] 复用已有缓存，打开 TAPE_BUILD_TESTS/TAPE_BUILD_EXAMPLES"
            if ! cmake -S "$ROOT" -B "$BUILD" \
                    -DTAPE_BUILD_TESTS=ON -DTAPE_BUILD_EXAMPLES=ON >"$LOGS/configure.log" 2>&1; then
                echo "${C_ERR}  配置失败${C_OFF}，见 $LOGS/configure.log"
                tail -n 25 "$LOGS/configure.log" | sed 's/^/      | /'
                exit 1
            fi
        fi
    else
        gen=()
        if command -v ninja >/dev/null 2>&1; then gen=(-G Ninja); fi
        echo "  [configure] 新建 $BUILD（${gen[*]:-默认生成器}, Release, CPU-only；CUDA 需自己 -DTAPE_ENABLE_CUDA=ON 配一次）"
        if ! cmake -S "$ROOT" -B "$BUILD" ${gen[@]+"${gen[@]}"} \
                -DCMAKE_BUILD_TYPE=Release \
                -DTAPE_BUILD_TESTS=ON -DTAPE_BUILD_EXAMPLES=ON >"$LOGS/configure.log" 2>&1; then
            echo "${C_ERR}  配置失败${C_OFF}，见 $LOGS/configure.log"
            tail -n 25 "$LOGS/configure.log" | sed 's/^/      | /'
            exit 1
        fi
        grep -E '^-- Tape:' "$LOGS/configure.log" | sed 's/^-- /  /'
    fi

    echo "  [build] cmake --build"
    t0=$SECONDS
    if ! cmake --build "$BUILD" -j "$JOBS" >"$LOGS/build.log" 2>&1; then
        echo "${C_ERR}  编译失败${C_OFF}，见 $LOGS/build.log"
        tail -n 30 "$LOGS/build.log" | sed 's/^/      | /'
        exit 1
    fi
    echo "  编译完成（$((SECONDS - t0))s）"
fi

if [ ! -f "$BUILD/CTestTestfile.cmake" ]; then
    echo "${C_ERR}$BUILD 里没有 CTestTestfile.cmake：先不带 --no-build 跑一次，或确认 build 目录${C_OFF}"
    exit 1
fi

# ---------------------------------------------------------------------------
banner "2/4 ctest 自检程序"
# ---------------------------------------------------------------------------
if [ "$DO_CTEST" = "0" ]; then
    echo "  跳过"
else
    mapfile -t CTEST_NAMES < <(
        ctest --test-dir "$BUILD" -N 2>/dev/null \
            | sed -n 's/^[[:space:]]*Test[[:space:]]*#[0-9]*:[[:space:]]*//p'
    )
    if [ "${#CTEST_NAMES[@]}" -eq 0 ]; then
        echo "  ${C_ERR}ctest 里没有注册任何测试${C_OFF}"
        record "ctest(空)" FAIL 0
    else
        echo "  共 ${#CTEST_NAMES[@]} 项：${CTEST_NAMES[*]}"
        # 逐个跑（而不是一次 ctest 全跑）：这样每项都有独立日志和独立 PASS/FAIL
        for name in "${CTEST_NAMES[@]}"; do
            step "ctest/$name" "$LOGS/ctest_${name}.log" \
                ctest --test-dir "$BUILD" -j "$CTEST_JOBS" -R "^${name}\$" --output-on-failure
        done
    fi
fi

# ---------------------------------------------------------------------------
banner "3/4 example/ 示例"
# ---------------------------------------------------------------------------
if [ "$DO_EXAMPLES" = "0" ]; then
    echo "  跳过"
else
    dev_args=()
    case "$DEVICE" in
        cpu)  dev_args=(--cpu) ;;
        cuda) dev_args=(--cuda) ;;
    esac

    ex1="$(find_exe "$BUILD/example/tape_example1" || true)"
    if [ -n "$ex1" ]; then
        step "example1(gpt)" "$LOGS/example1.log" \
            "$ex1" ${dev_args[@]+"${dev_args[@]}"} \
            --steps "$STEPS" --threads "$THREADS" --out "$OUTDIR/example1"
    else
        echo "  example1 未构建（缺 $BUILD/example/tape_example1），已跳过"
        record "example1(gpt)" SKIP 0
    fi

    ex2="$(find_exe "$BUILD/example/tape_example2" || true)"
    if [ -n "$ex2" ]; then
        step "example2(model_pkg)" "$LOGS/example2.log" \
            "$ex2" ${dev_args[@]+"${dev_args[@]}"} \
            --threads "$THREADS" --out "$OUTDIR/example2"
    else
        echo "  example2 未构建，已跳过"
        record "example2(model_pkg)" SKIP 0
    fi

    for i in 3 4 5; do
        ex="$(find_exe "$BUILD/example/tape_example$i" || true)"
        if [ -n "$ex" ]; then
            step "example$i" "$LOGS/example$i.log" "$ex"
        else
            echo "  example$i 未构建，已跳过"
            record "example$i" SKIP 0
        fi
    done
fi

# ---------------------------------------------------------------------------
banner "4/4 可选附加套件"
# ---------------------------------------------------------------------------
if [ "$WITH_SCRIPT" = "1" ]; then
    step "script/run_tests.sh" "$LOGS/run_tests_sh.log" bash tests/run_tests.sh
else
    echo "  tests/run_tests.sh（g++ 版）未跑：加 --with-script"
fi

if [ "$WITH_PYTHON" = "1" ]; then
    py=""
    for cand in python3 python; do
        if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import torch, safetensors' >/dev/null 2>&1; then
            py="$cand"; break
        fi
    done
    if [ -z "$py" ]; then
        echo "  gpt_torch_check.py 跳过：没找到带 torch + safetensors 的 python"
        record "python/gpt_torch_check" SKIP 0
    elif [ ! -f "$OUTDIR/example1/gpt.safetensors" ]; then
        echo "  gpt_torch_check.py 跳过：$OUTDIR/example1/gpt.safetensors 不存在（example1 没跑成功？）"
        record "python/gpt_torch_check" SKIP 0
    else
        step "python/gpt_torch_check" "$LOGS/gpt_torch_check.log" \
            "$py" example/gpt_torch_check.py --dir "$OUTDIR/example1"
    fi
else
    echo "  example/gpt_torch_check.py 未跑：加 --with-python"
fi

# ---------------------------------------------------------------------------
banner "汇总"
# ---------------------------------------------------------------------------
pass=0; fail=0; skip=0
for i in "${!R_NAME[@]}"; do
    case "${R_STATUS[$i]}" in
        PASS) pass=$((pass + 1)); tag="${C_OK}PASS${C_OFF}" ;;
        FAIL) fail=$((fail + 1)); tag="${C_ERR}FAIL${C_OFF}" ;;
        *)    skip=$((skip + 1)); tag="${C_DIM}SKIP${C_OFF}" ;;
    esac
    printf '  %-14s %-28s %s\n' "$tag" "${R_NAME[$i]}" "${R_SECS[$i]}s"
done

printf '\n  共 %d 项：%sPASS %d%s / %sFAIL %d%s / %sSKIP %d%s   总耗时 %ds\n' \
    "$TOTAL" "$C_OK" "$pass" "$C_OFF" "$C_ERR" "$fail" "$C_OFF" "$C_DIM" "$skip" "$C_OFF" \
    "$((SECONDS - T_START))"
echo "  日志目录：$LOGS"

if [ "$fail" -gt 0 ]; then
    echo "${C_ERR}有 $fail 项失败${C_OFF}"
    exit 1
fi
echo "${C_OK}全部通过${C_OFF}"
exit 0
