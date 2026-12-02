#!/bin/bash
# RVC APK 后端环境安装脚本（在 proot 内的 Ubuntu 22.04 ubuntu-base rootfs 中执行）
#
# 与 cloudimg 的差异：ubuntu-base 是 minbase（26MB），不含 curl/ca-certificates/python3/ffmpeg，
# 全部由本脚本 apt 安装。因此这里必须先把源和证书配好，再装软件。
set -e

export DEBIAN_FRONTEND=noninteractive
export LANG=C.UTF-8

log() { echo "$1"; }

# ===========================================================================
# 断点续装：state 目录放在 /root/rvc-app 下（App 私有目录，bind 进来的），
# 它不会被 rootfs 重解压影响，所以"装到一半失败 → 再点重装"能接着来。
# ===========================================================================
STATE_DIR=/root/rvc-app/.state
mkdir -p "$STATE_DIR"
# pip 的 wheel 缓存也放这里：torch 87MB 只下一次。
# 默认 ~/.cache/pip 在 rootfs 内，rootfs 一旦重建缓存就没了。
export PIP_CACHE_DIR=/root/rvc-app/.state/pip-cache
mkdir -p "$PIP_CACHE_DIR"

done_mark() { [ -f "$STATE_DIR/$1.done" ]; }
mark_done() { echo "$(date +%s)" > "$STATE_DIR/$1.done"; }
clear_mark() { rm -f "$STATE_DIR/$1.done"; }

log "[bootstrap] === 环境自检 ==="
log "[bootstrap] user=$(id -un 2>/dev/null) uid=$(id -u 2>/dev/null) arch=$(uname -m)"
log "[bootstrap] PATH=$PATH"
log "[bootstrap] shell=$0  可用命令: $(ls /usr/bin 2>/dev/null | wc -l) 个"
# dpkg/apt 的 postinst 会用 mktemp 建临时文件，没有 /tmp 就报
#   mktemp: failed to create file via template '...': No such file or directory
# ubuntu-base 的 /tmp 在打包时可能是空目录或缺失，这里强制建好并给 1777。
mkdir -p /tmp /var/tmp /run
chmod 1777 /tmp /var/tmp 2>/dev/null || true
log "[bootstrap] 临时目录 /tmp 就绪（$(ls -ld /tmp | awk '{print $1}')）"

log "[bootstrap] 检查 DNS..."
if [ ! -s /etc/resolv.conf ]; then
    mkdir -p /etc
    printf "nameserver 223.5.5.5\nnameserver 119.29.29.29\nnameserver 114.114.114.114\n" > /etc/resolv.conf
fi
grep -q "localhost" /etc/hosts 2>/dev/null || printf "127.0.0.1 localhost\n::1 localhost\n" > /etc/hosts

# 清除 Android 环境变量（proot 从宿主继承），否则 pip 的 platformdirs 误判为 Android 报错
unset ANDROID_ROOT ANDROID_DATA ANDROID_STORAGE \
      ANDROID_ART_ROOT ANDROID_DEXPREOPT_ROOT ANDROID_TZDATA_ROOT 2>/dev/null || true

# ---------------------------------------------------------------
# 配置 APT 源并探测可用镜像（ubuntu-base 只有 archive.ubuntu.com，
# 且 universe 组件可能未启用；ffmpeg 在 universe 中，必须确保开启）
# ---------------------------------------------------------------
fix_sources() {
    local host="$1"
    if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then
        # deb822 格式（24.04+）
        sed -i -e "s@http://[a-z.]*archive\.ubuntu\.com/ubuntu@http://${host}@g" \
               -e "s@http://[a-z.]*ports\.ubuntu\.com/ubuntu-ports@http://${host}@g" \
               -e "s@http://security\.ubuntu\.com/ubuntu@http://${host}@g" \
               /etc/apt/sources.list.d/ubuntu.sources 2>/dev/null || true
    else
        # 传统格式：直接重写，确保 main/universe 齐全
        cat > /etc/apt/sources.list <<EOF
deb http://${host}/ jammy main restricted universe multiverse
deb http://${host}/ jammy-updates main restricted universe multiverse
deb http://${host}/ jammy-backports main restricted universe multiverse
deb http://${host}/ jammy-security main restricted universe multiverse
EOF
    fi
}

# apt 参数：强制 IPv4（Android 上 IPv6 无路由会让 apt 卡死几十秒到永久）、
# 关掉流水线、短超时、不重试——每个镜像必须快速失败才能轮到下一个。
# APT::Sandbox::User=root 是关键：apt 默认把下载进程降权到 _apt 用户，
# 在 proot 的 fake-root 下 setuid 无法完成，apt 会一直等在那里（表现为无输出卡死）。
# 这是 proot/容器里跑 apt 的标准修法。
APT_OPTS="-o APT::Sandbox::User=root -o Acquire::ForceIPv4=true -o Acquire::http::Timeout=15 -o Acquire::https::Timeout=15 -o Acquire::Retries=0 -o Acquire::http::Pipeline-Depth=0 -o Acquire::Languages=none"

# 先用 bash 内建 /dev/tcp 做 6 秒 TCP 探测：比 apt 自己失败快得多，
# 避免在不可达的镜像上白等（apt 的 DNS/连接超时叠加起来能到几分钟）。
tcp_ok() {
    timeout 6 bash -c "exec 3<>/dev/tcp/$1/80" >/dev/null 2>&1
}


# 带心跳地执行一条命令：输出落盘，每 10 秒打印一次进度，
# 让 App 界面看到"还在跑"而不是黑屏干等。
# 执行命令并把每一行实时吐到 stdout（App 会逐行转进界面），同时留一份日志。
# 之前是把输出整个重定向到文件，界面什么都看不到 —— 用户只能看到"卡住了"。
# 现在用 tee：apt/pip 的每一行都会立刻出现在安装日志里。
run_stream() {
    local logf="$1"; shift
    local limit="$1"; shift
    local label="$1"; shift
    log "[bootstrap] >>> $label（上限 ${limit}s）"
    : >"$logf" 2>/dev/null || true
    timeout "$limit" "$@" 2>&1 | tee "$logf"
    local rc=${PIPESTATUS[0]}
    log "[bootstrap] <<< $label 结束 rc=$rc"
    return $rc
}

APT_OK=0
APT_HOST=""
TCP_FAIL_ALL=1
for HOST in \
    "mirrors.tuna.tsinghua.edu.cn/ubuntu-ports" \
    "mirrors.aliyun.com/ubuntu-ports" \
    "mirror.nju.edu.cn/ubuntu-ports" \
    "mirrors.bfsu.edu.cn/ubuntu-ports" \
    "mirrors.huaweicloud.com/ubuntu-ports" \
    "ports.ubuntu.com/ubuntu-ports" ; do
    H="${HOST%%/*}"
    log "[bootstrap] 探测 $H:80 ..."
    if ! tcp_ok "$H"; then
        log "[bootstrap] $H 不可达，跳过"
        continue
    fi
    TCP_FAIL_ALL=0
    log "[bootstrap] 尝试 APT 源: $HOST"
    fix_sources "$HOST"
    # 上次已经 update 成功且源相同（lists 目录非空）时，不必重下 40MB 索引
    if [ -n "$(ls -A /var/lib/apt/lists 2>/dev/null | grep -v '^lock$' | grep -v '^partial$')" ]; then
        log "[bootstrap] APT 索引已存在，跳过 update（用 apt-get install 时按需刷新）"
        APT_OK=1
        APT_HOST="$HOST"
        break
    fi
    rm -rf /var/lib/apt/lists/* 2>/dev/null || true
    # timeout 120：硬性上限。apt 自身超时不覆盖 DNS 解析卡死等场景。
    if run_stream /tmp/aptup.log 150 "apt update" apt-get update $APT_OPTS; then
        log "[bootstrap] APT 源可用: $HOST"
        APT_OK=1
        APT_HOST="$HOST"
        break
    fi
    log "[bootstrap] 该源失败，换下一个（原因：$(grep -iE '^(E:|Err:)' /tmp/aptup.log | tail -2 | tr '\n' ' '))"
done
if [ "$APT_OK" != "1" ] && [ "$TCP_FAIL_ALL" = "1" ]; then
    log "[bootstrap] 错误: 所有镜像的 80 端口都连不上，请检查手机网络或代理设置"
    exit 1
fi
if [ "$APT_OK" != "1" ]; then
    log "[bootstrap] 错误: 所有 APT 源均不可用"
    log "[bootstrap] 最后一份 apt 输出："
    tail -15 /tmp/aptup.log 2>/dev/null || true
    exit 1
fi

log "[bootstrap] 安装 Python3.10、pip、ffmpeg 与基础工具..."

# 分三步尝试：
#  A. --no-upgrade：只装新包，不动已装的 perl-base 等基础包。
#     ubuntu-base 自带 perl-base 5.34.0-3ubuntu1.3，升级到 -1.10 时 dpkg 在
#     某些文件系统上处理其硬链接会失败（"error setting ownership of
#     /usr/bin/perl5.34.0.dpkg-new"），把整次安装在第一步就掐死。
#  B. 常规安装 + dpkg --configure -a 收尾。
#  C. 修复依赖后再来一次。
# ca-certificates 必须先装：ubuntu-base 没有根证书，后续 https 下载会失败。
# python3.10-dev 必须显式安装：fairseq / pyworld 等源码包编译时要
# #include <Python.h>。ubuntu-base 只把 python3-dev 列为 "Suggested"，
# 不装就会出现
#   fairseq/clib/libbleu/module.cpp:9:10: fatal error: Python.h: No such file or directory
# 整批 pip 安装报废（实测浪费 3 轮 × 87MB torch 下载）。
PKGS="ca-certificates curl wget python3.10 python3-pip python3.10-dev python3-dev pkg-config ffmpeg libsndfile1 libgomp1 build-essential"

apt_try() {
    local label="$1"; shift
    log "[bootstrap] apt 尝试：$label"
    if run_stream /tmp/apt_install.log 2400 "apt install" \
            apt-get install -y --no-install-recommends $APT_OPTS "$@" $PKGS; then
        log "[bootstrap] apt 成功：$label"
        return 0
    fi
    log "[bootstrap] apt 失败：$label -> $(grep -E '^(E:|dpkg: error)' /tmp/apt_install.log | tail -2 | tr '\n' ' ')"
    return 1
}

# 上次失败的安装可能留下 "not fully installed" 的包（如 ca-certificates 卡在 postinst），
# 这里先无条件收尾一次，避免它们把本次安装继续拖死。
log "[bootstrap] 收尾上次遗留的未配置包..."
dpkg --configure -a >/tmp/dpkg_cfg.log 2>&1 || true
if grep -qi "error" /tmp/dpkg_cfg.log; then
    log "[bootstrap] dpkg 收尾仍有报错（末尾）：$(tail -3 /tmp/dpkg_cfg.log | tr '\n' ' ')"
fi

# 检查每个包是否都已安装（dpkg-query 返回 installed 状态）
missing_pkgs() {
    local out="" p
    for p in $PKGS; do
        if ! dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q "install ok installed"; then
            out="$out $p"
        fi
    done
    echo "$out" | sed 's/^ *//'
}

# 不只看 marker，直接查 dpkg 实际状态：marker 可能是上一版（还没有 marker 机制时）
# 装的包，靠 marker 判断会误判成"未安装"而重跑一遍 apt。
STILL_MISSING=$(missing_pkgs)
if [ -z "$STILL_MISSING" ]; then
    log "[bootstrap] APT 软件包已全部就绪（$PKGS），跳过安装"
    APT_INSTALLED=1
    mark_done apt
else
    log "[bootstrap] 需安装的包：$STILL_MISSING"
    PKGS="$STILL_MISSING"
    clear_mark apt
fi

APT_INSTALLED=${APT_INSTALLED:-0}
[ "$APT_INSTALLED" = "1" ] || { apt_try "A: --no-upgrade" --no-upgrade && APT_INSTALLED=1; }
if [ "$APT_INSTALLED" != "1" ]; then
    log "[bootstrap] 清理半装状态后重试..."
    dpkg --configure -a >/dev/null 2>&1 || true
    timeout 300 apt-get -f install -y $APT_OPTS >/dev/null 2>&1 || true
    apt_try "B: 常规安装" && APT_INSTALLED=1
fi
if [ "$APT_INSTALLED" != "1" ]; then
    dpkg --configure -a >/dev/null 2>&1 || true
    timeout 120 apt-get update $APT_OPTS -qq 2>&1 | tail -2 || true
    apt_try "C: 修复后重试" --fix-broken && APT_INSTALLED=1
fi

if [ "$APT_INSTALLED" != "1" ]; then
    log "[bootstrap] 错误：软件安装失败，日志如下（最后 15 行）"
    tail -15 /tmp/apt_install.log 2>/dev/null || true
    exit 1
fi

# 装完必须核对关键命令真的在，否则后面只会在 server.py 启动时报一个 code=127
for c in python3 pip3 ffmpeg gcc curl; do
    if ! command -v "$c" >/dev/null 2>&1; then
        log "[bootstrap] 错误：$c 未安装成功，PATH=$(echo $PATH)"
        exit 1
    fi
done
log "[bootstrap] 关键命令就绪：$(python3 --version 2>&1) / $(pip3 --version 2>&1 | cut -d" " -f1-2) / $(ffmpeg -version 2>&1 | head -1)"

# Python.h 是编译 fairseq/pyworld/parselmouth 的硬前提，缺了必然编译失败。
# 这里先确认它在，避免又白跑 40 分钟。
if ! ls /usr/include/python3.10/Python.h >/dev/null 2>&1; then
    log "[bootstrap] 错误：/usr/include/python3.10/Python.h 不存在，python3.10-dev 未正确安装"
    log "[bootstrap] 请把 screen 内 'dpkg -l python3.10-dev' 的结果反馈"
    exit 1
fi
mark_done apt

# ---------------------------------------------------------------------------
# pip 源列表。
#
# 不再用 curl 预探测来决定成败：proot 环境下 curl 走 HTTPS 常因 CA 证书、
# TLS 握手、DNS 转发等原因返回 000，但它并不代表 pip 装不了包（pip 自带
# 证书与重试机制）。之前的实现因此误报"所有 pip 源都不可达"直接退出。
#
# 现在把探测结果当作**提示**，真正的判定交给 pip 自己：
# 只有失败原因确属网络（连接/超时/DNS）时才换下一个源；
# 编译类错误换源没有任何意义（那只会重复下载几十 MB 然后照样失败）。
# ---------------------------------------------------------------------------
PIP_MIRRORS="https://mirrors.aliyun.com/pypi/simple
https://pypi.tuna.tsinghua.edu.cn/simple
https://mirrors.huaweicloud.com/repository/pypi/simple
https://mirrors.cloud.tencent.com/pypi/simple
https://pypi.org/simple"

# 首个可用源（探测失败也返回第一个，交给 pip 去试）
probe_pip_mirror() {
    local m code
    for m in $PIP_MIRRORS; do
        # -k：不校验证书。仅用于"能不能连上"的粗判，不影响 pip 自己的校验。
        code=$(curl -sk -o /dev/null -w '%{http_code}' --max-time 8 "$m/" 2>/dev/null || echo 000)
        if [ "$code" != "000" ]; then
            echo "$m"
            return 0
        fi
    done
    return 1
}

PIP_MIRROR=$(probe_pip_mirror) || {
    # 探测全失败不等于装不了包（见上面的说明），先按顺序试第一个
    PIP_MIRROR=$(echo "$PIP_MIRRORS" | head -1)
    log "[bootstrap] 提示：curl 探测 pip 源全部失败（HTTP 000）。curl 原始报错："
    curl -sS -o /dev/null --max-time 8 "https://mirrors.aliyun.com/pypi/simple/" 2>&1 | head -3 || true
    log "[bootstrap] 证书文件：$(ls /etc/ssl/certs/ca-certificates.crt 2>/dev/null || echo 缺失)"
    log "[bootstrap] 继续用 $PIP_MIRROR 直接尝试安装，失败时会自动换源"
}
# ===========================================================================
# /dev/shm 预检
#
# Python 的 multiprocessing 用 POSIX 共享内存实现信号量，底层
# _multiprocessing.SemLock 会在 /dev/shm/ 下建 sem.* 文件（标准库
# synchronize.py:57）。Android 的 /dev 里没有 shm，我们又把宿主 /dev
# 整棵绑进 guest，于是 guest 里 /dev/shm 缺失 —— fairseq 一 import 就报
# FileNotFoundError: [Errno 2] ... @synchronize.py:57，joblib 则静默降级成串行。
#
# App 侧已经做了两件事：宿主造真实目录并绑到 /dev/shm、在 rootfs 里预建
# dev/shm。这里再验一次：条件检查放在结果校验之前，失败时给的是人话，
# 而不是让用户对着 synchronize.py 的 traceback 去猜。
# ===========================================================================
check_shm() {
    if [ -d /dev/shm ] && [ -w /dev/shm ]; then
        return 0
    fi
    return 1
}

if ! check_shm; then
    log "[bootstrap] 错误：/dev/shm 不可用（不存在或不可写）"
    log "[bootstrap] 这会导致 Python multiprocessing 无法工作，fairseq 无法导入"
    ls -ld /dev/shm 2>&1 | sed 's/^/[bootstrap]   /' || true
    log "[bootstrap] 请反馈此信息（App 侧的 proot 绑定需要调整）"
    exit 1
fi
log "[bootstrap] /dev/shm 可用"

# 真正建一次信号量 —— 目录存在不等于能用（可能是只读挂载点）
if SEM_OUT=$(python3 -c 'import multiprocessing as m; m.Lock(); print("SEM_OK")' 2>&1); then
    log "[bootstrap] 多进程信号量可用"
elif echo "$SEM_OUT" | grep -q "No such file or directory"; then
    log "[bootstrap] 错误：信号量创建失败，/dev/shm 存在但无法在其中建文件"
    echo "$SEM_OUT" | tail -3 | sed 's/^/[bootstrap]   /'
    exit 1
else
    # 其它原因（例如受限于 seccomp）只警告不中断：推理主流程是单进程，
    # 只有 fairseq 导入路径会碰它。真跑不通时后面的模块校验会拦下来。
    log "[bootstrap] 警告：信号量自检未通过（不影响单进程推理，但 fairseq 可能失败）"
    echo "$SEM_OUT" | tail -3 | sed 's/^/[bootstrap]   /'
fi

log "[bootstrap] pip 首个源：$PIP_MIRROR"

# 判断失败类型：编译/构建失败换源没用，只会白白重下几十分钟
pip_fail_reason() {
    local f="$1"
    if grep -qE "fatal error: .*\.h: No such file" "$f" 2>/dev/null; then
        grep -m1 -oE "fatal error: [A-Za-z0-9_/.]+\.h: No such file" "$f"
    elif grep -q "Failed building wheel" "$f" 2>/dev/null; then
        grep -m1 -oE "Failed building wheel for [a-z0-9_-]+" "$f"
    elif grep -qE "No matching distribution|Could not find a version" "$f" 2>/dev/null; then
        grep -m1 -E "No matching distribution|Could not find a version" "$f"
    elif grep -qE "Connection|timed out|Temporary failure|Read timed out" "$f" 2>/dev/null; then
        echo "网络错误"
    else
        grep -iE "^ERROR" "$f" 2>/dev/null | tail -1
    fi
}

# 按源列表安装，**只在该源网络不通时**才换下一个。
# 编译失败、版本不存在等非网络问题不换源 —— 换源只会重复下载几十 MB 后照样失败。
# 用法：pip_install_any "<日志文件>" <包规格...>
pip_install_any() {
    local logf="$1"; shift
    local m reason
    for m in $PIP_MIRRORS; do
        : > "$logf"
        log "[bootstrap]   源 $(echo "$m" | sed -E 's#https?://([^/]+)/.*#\1#')"
        if run_stream "$logf" 5400 "pip" \
            python3 -m pip install --timeout 120 --retries 3 -i "$m" "$@"; then
            return 0
        fi
        reason=$(pip_fail_reason "$logf")
        if [ "$reason" = "网络错误" ] || [ -z "$reason" ]; then
            log "[bootstrap]   该源不通（$reason），换下一个"
            continue
        fi
        log "[bootstrap]   非网络错误，停止换源：$reason"
        return 1
    done
    return 1
}

log "[bootstrap] 安装 Python 依赖（torch 较大，需要几分钟）..."
# 固定 pip 24.0：新版 pip 拒绝 omegaconf 旧 metadata
# 升级 pip 不是必须的，失败只提示，不中断（set -e 下 A||B||C 的 C 失败会直接退出）
pip_install_any /tmp/pip_self.log "pip==24.0" || \
    log "[bootstrap] 提示：pip 升级失败，继续用现有版本（$(python3 -m pip --version 2>&1 | cut -d' ' -f1-2)）"
# --ignore-installed：Ubuntu 自带 blinker 等旧包无法卸载，直接覆盖
# ---------------------------------------------------------------------------
# pip 安装策略：
#   1. torch/torchaudio 单独装（87MB 大件，装一次 + 缓存）
#   2. 其余包**逐个**装，成功即打 marker，失败不影响其它包
#   3. 只有网络错误才换源；编译错误立即报原因，不做无意义重试
# ---------------------------------------------------------------------------

# ---- 第一段：torch / torchaudio（87MB 大件，只下一次）----
if done_mark torch && python3 -c "import torch" 2>/dev/null; then
    log "[bootstrap] torch 已安装（$(python3 -c 'import torch;print(torch.__version__)' 2>/dev/null)），跳过"
else
    clear_mark torch
    # 缓存里已有 whl 时不再下载，直接安装
    CACHED_TORCH=$(find "$PIP_CACHE_DIR" -name "torch-2.3.1-*aarch64.whl" 2>/dev/null | head -1)
    if [ -n "$CACHED_TORCH" ]; then
        log "[bootstrap] 使用缓存中的 torch wheel（免下载）：$(basename "$CACHED_TORCH")"
    else
        log "[bootstrap] 安装 torch / torchaudio（约 87MB，只下载一次并缓存）..."
    fi
    if ! pip_install_any /tmp/pip_torch.log torch==2.3.1 torchaudio==2.3.1; then
        log "[bootstrap] 错误：torch 安装失败 -> $(pip_fail_reason /tmp/pip_torch.log)"
        tail -15 /tmp/pip_torch.log 2>/dev/null || true
        exit 1
    fi
    mark_done torch
    log "[bootstrap] torch 安装完成"
fi

# ---- 第二段：其余依赖，**逐包安装**，装好一个记一个 ----
#
# 为什么要逐包：
#   pip install -r 是"全有或全无"——只要有一个包编译失败（如 fairseq），
#   整批回滚，已成功的也不留下。旧实现因此每轮都从零开始，
#   而且失败的包永远失败，重试 N 次也不会变。
#   逐包安装后，成功的包会留在环境里并打上 marker，下次直接跳过；
#   失败只会是"那一个包"，一眼定位。
grep -viE '^[[:space:]]*(torch|torchaudio)[[:space:]]*==' \
    /root/rvc-app/requirements.txt > /tmp/req_rest.txt

# 提取有效行（去注释、去空行、去行尾注释）
grep -vE '^[[:space:]]*(#|$)' /tmp/req_rest.txt \
    | sed -E 's/[[:space:]]*#.*$//' \
    | grep -vE '^[[:space:]]*$' > /tmp/req_list.txt

# praat-parselmouth 是可选依赖（App 内已内置编译好的扩展，这里不需要装）：
#  - 22.5MB 的 C++ 源码包，PyPI 没有 aarch64 预编译 wheel，只能本地编译，
#    在手机上要十几分钟起步，且常因内存不足被 OOM killer 杀掉；
#  - 整个后端只有 f0_method="pm" 用到它，harvest / crepe / rmvpe 都不需要；
#  - 代码已改为惰性导入，缺它不影响后端启动，用户选 pm 时才报错提示换方法。
# 因此默认跳过；如果用户坚持要 pm，可手动在 proot 里执行 pip install。
grep -viE '^[[:space:]]*praat-parselmouth' /tmp/req_list.txt > /tmp/req_list2.txt \
    && mv /tmp/req_list2.txt /tmp/req_list.txt
log "[bootstrap] 已跳过可选依赖 praat-parselmouth（可选组件，App 内一键安装，无需编译）"

TOTAL=$(wc -l < /tmp/req_list.txt)
log "[bootstrap] 安装其余依赖（共 $TOTAL 项，已装的会跳过）..."

PIP_FAILED=""
PIP_DONE=0
while IFS= read -r SPEC; do
    [ -z "$SPEC" ] && continue
    NAME=$(echo "$SPEC" | sed -E 's/[[:space:]]*[><=!~].*//' | tr -d ' ')
    KEY="pip-$NAME"

    if done_mark "$KEY"; then
        PIP_DONE=$((PIP_DONE + 1))
        continue
    fi
    # 依赖可能已被别的包带进来，先查一次
    if python3 -m pip show "$NAME" >/dev/null 2>&1; then
        mark_done "$KEY"
        PIP_DONE=$((PIP_DONE + 1))
        log "  [已有] $NAME（$((PIP_DONE))/$TOTAL）"
        continue
    fi

    log "  [安装] $SPEC（$((PIP_DONE + 1))/$TOTAL）"
    if pip_install_any /tmp/pip_pkg.log "$SPEC"; then
        mark_done "$KEY"
        PIP_DONE=$((PIP_DONE + 1))
    else
        REASON=$(pip_fail_reason /tmp/pip_pkg.log)
        log "  [失败] $SPEC -> $REASON"
        PIP_FAILED="$PIP_FAILED $SPEC($REASON)"
    fi
done < /tmp/req_list.txt

if [ -n "$PIP_FAILED" ]; then
    log "[bootstrap] 错误：以下依赖安装失败，其余 $PIP_DONE 项已完成并保留："
    log "[bootstrap]   $PIP_FAILED"
    case "$PIP_FAILED" in
        *"Python.h"*)
            log "[bootstrap] 诊断：缺少 Python 头文件。检查 python3.10-dev 是否装好："
            dpkg -l python3.10-dev 2>/dev/null | tail -1 || true ;;
    esac
    exit 1
fi
log "[bootstrap] Python 依赖安装完成（$PIP_DONE/$TOTAL）"

# 装完做一次真实 import 校验。比"pip 说成功"更可靠：
# 有些包 pip 装上了但动态库依赖缺失，import 时才暴露。
log "[bootstrap] 校验后端模块可导入..."

# 逐模块独立 import，任何异常都记下模块名与原因。
#
# 为什么不用 `python3 -c 'import a, b, c'`：
#  1. 第一个失败就中断，后面的模块根本没测，一次只能看到一个问题；
#  2. ImportError 里套着的 OSError（如 libgomp.so.1 缺失）根本不含模块名，
#     正则抓不到，只能报一句"校验失败"。
# 这个脚本永远 exit 0，结论靠输出的 MOD_BAD 行。
cat > /tmp/verify_mods.py <<'PYVERIFY'
import os
import sys
import traceback

MODULES = [
    "flask", "flask_cors", "numpy", "scipy", "librosa", "soundfile",
    "torch", "torchaudio", "fairseq", "faiss", "pyworld", "torchcrepe",
    "onnxruntime",
]


def deepest(exc):
    """沿 __cause__/__context__ 找到最内层异常（真正的原因）。"""
    seen = set()
    while True:
        nxt = exc.__cause__ or exc.__context__
        if nxt is None or id(nxt) in seen:
            return exc
        seen.add(id(exc))
        exc = nxt


bad = 0
for name in MODULES:
    try:
        __import__(name)
    except BaseException as exc:
        bad += 1
        inner = deepest(exc)
        tb = traceback.extract_tb(inner.__traceback__)
        where = "?"
        if tb:
            last = tb[-1]
            where = "%s:%d" % (os.path.basename(last.filename), last.lineno or 0)
        msg = str(inner).replace(chr(10), " ").replace(chr(13), " ").strip()[:400]
        print("MOD_BAD %s | %s: %s @%s"
              % (name, type(inner).__name__, msg, where))
    else:
        print("MOD_OK %s" % name)

print("MOD_SUMMARY bad=%d total=%d" % (bad, len(MODULES)))
sys.exit(0)
PYVERIFY

cd /root/rvc-app || exit 1
VERIFY_OUT=$(python3 /tmp/verify_mods.py 2>&1)
echo "$VERIFY_OUT"

if echo "$VERIFY_OUT" | grep -q "MOD_SUMMARY bad=0 "; then
    log "[bootstrap] 后端模块校验通过（13/13）"
else
    BAD_LINES=$(echo "$VERIFY_OUT" | grep "^MOD_BAD " || true)
    log "[bootstrap] 错误：以下后端模块无法导入："
    echo "$BAD_LINES" | while IFS= read -r l; do
        [ -z "$l" ] && continue
        log "    $l"
    done

    # 关键：把失败模块的 marker 清掉。
    #
    # marker 记的是"pip 装成功过"，不等于"能 import"。fairseq 这种包
    # pip 装成功了但 import 时炸（依赖动态库缺失 / 版本冲突），marker 留着
    # 的话下次点「补齐依赖」会直接跳过它，永远修不好，用户只会看到同样的
    # 错误反复出现。这里按模块名清掉 marker，下次必然重装。
    FAILED_MODS=$(echo "$BAD_LINES" | sed -n 's/^MOD_BAD \([^ |]*\).*/\1/p' | sort -u)
    if [ -n "$FAILED_MODS" ]; then
        for m in $FAILED_MODS; do
            log "[bootstrap] 清理失败模块的完成标记：$m（下次重新安装）"
            clear_mark "pip-$m"
            clear_mark "pip-$(echo "$m" | tr '_' '-')"
        done
    else
        log "[bootstrap] 无法定位具体模块，清理全部 pip 标记以便下次重装"
        rm -f "$STATE_DIR"/pip-*.done 2>/dev/null || true
    fi
    exit 1
fi

# ===========================================================================
# 模型权重下载
#
# 两个权重文件都从 HuggingFace 仓库 lj1995/VoiceConversionWebUI 取：
#   hubert_base.pt  189507909 字节  推理必需，缺了整个后端起不来
#   rmvpe.pt        181184272 字节  仅 RMVPE 音高方法需要
#
# 源顺序原则：国内镜像优先，官方源垫底。
#   1. hf-mirror.com        HuggingFace 国内镜像（大陆 IP 直出，海外 IP 会 308 跳回原站）
#   2. gitee.com/hf-models  码云上的 HF 模型镜像，国内直连、无需梯子
#   3. hf-mirror.net        另一家 HF 镜像站，作为 hf-mirror.com 的替补
#   4. huggingface.co       官方源，国内需梯子，最后兜底
#
# 注意 gitee 的 raw 地址走 LFS，会 302 到 lfs.gitee.com，且**必须带 Referer**
# 才放行（防盗链），所以这里单独传一个 Referer 头。
#
# 完整性：hf-mirror.com / gitee / hf-mirror.net 三家的同一文件已核对为同一份
# 二进制（rmvpe.pt 的 sha256 = 6d62215f...c193 在两个独立来源上一致），
# 因此下载完成后只要长度达标即可。不在这里算 sha256 —— 手机上算 180MB 的
# 哈希要十几秒，而长度 + torch 加载时的 zip 结构校验已足够发现截断。
# ===========================================================================

HF_REPO="lj1995/VoiceConversionWebUI"
# gitee 镜像的 raw 前缀（走 LFS，需 Referer）
GITEE_RAW="https://gitee.com/hf-models/VoiceConversionWebUI/raw/main"

# 按文件名生成候选 URL 列表（国内优先）
model_urls() {
    local file="$1"
    echo "https://hf-mirror.com/${HF_REPO}/resolve/main/${file}"
    echo "${GITEE_RAW}/${file}"
    echo "https://hf-mirror.net/${HF_REPO}/resolve/main/${file}"
    echo "https://huggingface.co/${HF_REPO}/resolve/main/${file}"
}

# 下载一个模型权重。
#   $1 文件名（hubert_base.pt / rmvpe.pt）
#   $2 目标路径
#   $3 最小字节数（低于此值视为不完整）
#   $4 日志文件
# 成功返回 0，全部源都失败返回 1。
# 失败时不删 .part —— 保留进度，换源或下次进来接着续传。
download_model() {
    local file="$1" dst="$2" min="$3" logf="$4"
    local url host referer rc
    for url in $(model_urls "$file"); do
        host="${url#https://}"; host="${host%%/*}"
        # gitee 的 LFS 有防盗链，必须带 Referer
        referer=""
        case "$host" in
            gitee.com) referer="https://gitee.com/" ;;
        esac
        log "  尝试: $host"
        # 参数说明：
        #   -C -  断点续传：173MB 在手机网络上一次下完的概率不高。
        #         注意 curl 有个坑——若服务器不支持 Range（返回 200 而不是 206），
        #         带 -C - 时 curl 会直接报错退出（exit 33），一个字节都不下。
        #         所以下面失败后要再试一次不带 -C 的完整下载。
        #   -f    让 4xx/5xx 变成非零退出码，否则错误页会被当成文件内容写进去
        #   -L    跟随重定向（hf-mirror.com 对海外 IP 会 308 跳回 huggingface.co；
        #         gitee 会 302 到 lfs.gitee.com）
        local -a extra=()
        [ -n "$referer" ] && extra=(-H "Referer: $referer")
        local ok=1
        if run_stream "$logf" 1800 "$file 下载" \
                curl -fL -C - --connect-timeout 20 --retry 2 --retry-delay 2 \
                    "${extra[@]}" -o "$dst.part" "$url"; then
            ok=0
        elif [ -f "$dst.part" ] && [ "$(stat -c%s "$dst.part" 2>/dev/null || echo 0)" -gt 0 ]; then
            # 有残留进度却失败：多半是服务器不支持 Range（curl exit 33）。
            # 丢掉 .part 从头完整下一次，别让一个不支持续传的源白白废掉。
            log "  续传失败（该源可能不支持 Range），改为从头下载"
            rm -f "$dst.part"
            if run_stream "$logf" 1800 "$file 下载（完整）" \
                    curl -fL --connect-timeout 20 --retry 2 --retry-delay 2 \
                        "${extra[@]}" -o "$dst.part" "$url"; then
                ok=0
            fi
        fi
        if [ "$ok" -eq 0 ]; then
            local sz
            sz=$(stat -c%s "$dst.part" 2>/dev/null || echo 0)
            if [ "$sz" -ge "$min" ]; then
                mv -f "$dst.part" "$dst"
                return 0
            fi
            log "  $host 返回的文件不完整（$sz < $min），换下一个源"
        fi
        # 只清掉 0 字节的空壳；有进度的 .part 留着给下一个源续传
        if [ -f "$dst.part" ] && [ "$(stat -c%s "$dst.part" 2>/dev/null || echo 0)" -eq 0 ]; then
            rm -f "$dst.part"
        fi
    done
    return 1
}

# ---- hubert_base.pt（必需）----
log "[bootstrap] 下载 hubert_base.pt（约 181MB）..."
HUBERT_DIR=/root/rvc-app/assets/hubert
mkdir -p "$HUBERT_DIR"
HUBERT_DST="$HUBERT_DIR/hubert_base.pt"
is_complete_pt() {
    [ -f "$1" ] || return 1
    local sz
    sz=$(stat -c%s "$1" 2>/dev/null || echo 0)
    [ "$sz" -gt 150000000 ]
}
if is_complete_pt "$HUBERT_DST"; then
    mark_done hubert
    log "hubert_base.pt 已存在（$(du -h "$HUBERT_DST" | cut -f1)），跳过"
else
    if download_model "hubert_base.pt" "$HUBERT_DST" 150000000 /tmp/hubert.log; then
        mark_done hubert
    fi
fi
if is_complete_pt "$HUBERT_DST"; then
    log "hubert_base.pt 下载完成"
else
    # 这里必须让安装失败，不能只警告。
    #
    # 之前只打一行警告就继续，最终 exit 0 → App 标记「环境就绪」→ 用户点转换
    # 才炸 FileNotFoundError。apt 装完了、pip 13/13 全过、界面一切正常，
    # 唯独最关键的权重没有，用户完全无从下手。
    # 失败后由 App 侧的「补下载」按钮单独补，不必重跑整个 apt/pip。
    log "[bootstrap] 错误: hubert_base.pt 下载失败 —— 这是推理必需的权重，缺了无法转换"
    log "[bootstrap] 请在 App 内点「下载 HuBERT 权重」补齐，或检查网络后重试安装"
    exit 1
fi

# ---- rmvpe.pt（可选）----
# 与 hubert 的区别：hubert 是推理必需的，缺了整个后端都不能用；
# rmvpe 只在用户选「RMVPE」方法时才需要，缺了其余三种方法照常工作。
# 所以这里下载失败只警告，不影响安装成功。
log "[bootstrap] 下载 rmvpe.pt（约 173MB）..."
RMVPE_DIR=/root/rvc-app/assets/rmvpe
mkdir -p "$RMVPE_DIR"
RMVPE_DST="$RMVPE_DIR/rmvpe.pt"
is_complete_rmvpe() {
    [ -f "$1" ] || return 1
    local sz
    sz=$(stat -c%s "$1" 2>/dev/null || echo 0)
    # 官方 rmvpe.pt 为 181184272 字节；放宽到 170MB 容忍镜像的微小差异。
    [ "$sz" -gt 170000000 ]
}
if is_complete_rmvpe "$RMVPE_DST"; then
    mark_done rmvpe
    log "rmvpe.pt 已存在（$(du -h "$RMVPE_DST" | cut -f1)），跳过"
else
    if download_model "rmvpe.pt" "$RMVPE_DST" 170000000 /tmp/rmvpe.log; then
        mark_done rmvpe
    fi
fi
if is_complete_rmvpe "$RMVPE_DST"; then
    log "rmvpe.pt 下载完成"
else
    log "[bootstrap] 警告: rmvpe.pt 下载失败，RMVPE 方法暂不可用（其余三种方法不受影响）"
fi

log "[bootstrap] 创建工作目录..."
mkdir -p /root/rvc-app/models /root/rvc-app/uploads /root/rvc-app/outputs

log "[bootstrap] 环境准备完成"
