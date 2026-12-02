package com.rvc.android.env

import android.content.Context
import android.os.Build
import com.rvc.android.log.RvcLog
import java.io.File
import java.util.concurrent.Executors

/**
 * proot 执行器：在 rootfs 内运行命令。
 *
 * 关键点：
 *  - proot 二进制来自 Termux 官方包（5.1.107.102），依赖 libtalloc.so.2 与
 *    libandroid-shmem.so，两者也随 APK 打包在 assets/lib/ 下，运行时释放到 bin/lib/，
 *    并通过 LD_LIBRARY_PATH 注入。
 *  - Termux 版 proot 的 DT_RUNPATH 写死为 /data/data/com.termux/files/usr/lib，
 *    所以 LD_LIBRARY_PATH 必须显式给出，否则会报 "library libtalloc.so.2 not found"。
 *  - proot 会用 TMPDIR 做 f2fs 探测，Android 上该变量常指向不可写路径，必须重设。
 *  - 不 bind 宿主 /etc/resolv.conf：Android 没有该文件，bind 会失败；DNS 由
 *    EnvManager 在解压后直接写入 rootfs。
 */
class ProotRunner(private val context: Context) {

    companion object {
        /** assets 下随 APK 打包的运行时依赖库。 */
        private val RUNTIME_LIBS = listOf("libtalloc.so.2", "libandroid-shmem.so")
    }

    private val single = Executors.newSingleThreadExecutor { r ->
        Thread(r, "proot-runner")
    }

    /** 释放 proot 依赖库到 bin/lib/ 并返回该目录。 */
    fun ensureLibs(): File {
        val libDir = File(EnvPaths.binDir(context), "lib")
        libDir.mkdirs()
        for (name in RUNTIME_LIBS) {
            val dest = File(libDir, name)
            if (dest.exists() && dest.length() > 0) continue
            try {
                context.assets.open("lib/$name").use { input ->
                    dest.outputStream().use { input.copyTo(it) }
                }
                dest.setReadable(true, false)
                RvcLog.i("proot: lib released $name (${dest.length()} bytes)")
            } catch (e: Exception) {
                RvcLog.w("proot: lib release failed $name: ${e.message}")
            }
        }
        return libDir
    }

    /**
     * 释放 proot 的 loader 到 bin/libexec/proot/loader。
     *
     * 这是整个 proot 能跑起来的关键：proot 执行 glibc 二进制时，内核无法直接解析
     * 其解释器 /lib/ld-linux-aarch64.so.1（Android 上没有这个路径），必须由 loader
     * 先行 mmap 解释器再跳转。proot 把 loader 路径编译死为 Termux 的
     * /data/data/com.termux/files/usr/libexec/proot/loader，该路径在别处必然缺失，
     * 于是每次 execve 都失败——表现为 execve("/usr/bin/sh"): Permission denied。
     * 必须通过 PROOT_LOADER 环境变量指到我们自己的路径。
     */
    fun ensureLoader(): File {
        val dest = File(File(EnvPaths.binDir(context), "libexec/proot"), "loader")
        if (!dest.exists() || dest.length() == 0L) {
            dest.parentFile?.mkdirs()
            context.assets.open("bin/proot-loader").use { input ->
                dest.outputStream().use { input.copyTo(it) }
            }
            RvcLog.i("proot: loader released to ${dest.absolutePath} (${dest.length()} bytes)")
        }
        dest.setReadable(true, false)
        dest.setExecutable(true, false)
        if (!dest.canExecute()) dest.setExecutable(true, true)
        return dest
    }

    /** 释放 proot 二进制到 bin/proot（若不存在），并设置可执行位。 */
    fun ensureProot(): File {
        val dest = EnvPaths.prootBinary(context)
        if (dest.exists() && dest.length() > 0) {
            if (!dest.canExecute()) dest.setExecutable(true, true)
            return dest
        }
        dest.parentFile?.mkdirs()
        context.assets.open("bin/proot").use { input ->
            dest.outputStream().use { input.copyTo(it) }
        }
        dest.setReadable(true, false)
        dest.setExecutable(true, true)
        RvcLog.i("proot: binary released to ${dest.absolutePath} (${dest.length()} bytes)")
        return dest
    }

    /**
     * 准备 /dev/shm 的宿主侧目录。
     *
     * 为什么需要它 —— fairseq 导入失败的真正原因：
     *
     *   Python 的 multiprocessing 在 Linux 上用 POSIX 共享内存实现信号量，
     *   底层是 `_multiprocessing.SemLock`，它在 /dev/shm 目录下创建 sem.* 文件。
     *   标准库 synchronize.py:57 就是这一句：
     *       self._semlock = _multiprocessing.SemLock(kind, value, maxvalue, ...)
     *   拿不到 /dev/shm 时抛 FileNotFoundError: [Errno 2] No such file or directory。
     *
     *   Android 的 /dev 里没有 shm 目录（Android 不用 POSIX 共享内存文件），
     *   而我们又把宿主的 /dev 整棵绑进了 guest，于是 guest 里 /dev/shm 也不存在。
     *   表现是：fairseq 装得好好的（pip rc=0），一 import 就炸；
     *   joblib 同时报 "will operate in serial mode"（同一根因，它只是降级不报错）。
     *
     * 解法：在应用可写目录里造一个真实目录，绑到 guest 的 /dev/shm。
     * 绑定必须放在 `-b /dev` **之前** —— proot 按路径具体程度匹配，
     * /dev/shm 比 /dev 更长更具体，会盖在整棵 /dev 之上。
     */
    fun ensureShm(): File {
        val shm = File(File(EnvPaths.root(context), "tmp"), "shm")
        if (!shm.exists()) shm.mkdirs()
        // 1777（含 sticky）无法用 File API 完整表达，这里退一步：全员可读写执行。
        // sticky 位在容器内只影响多用户删除语义，本场景只有一个 fake-root 用户。
        shm.setReadable(true, false)
        shm.setWritable(true, false)
        shm.setExecutable(true, false)
        return shm
    }

    /**
     * proot 子进程需要的环境变量。
     *
     * Android 上必须清掉一批宿主变量（ANDROID_*、LD_PRELOAD），否则 rootfs 内的
     * glibc 程序会被 Android 的 linker 设置干扰；TMPDIR 必须指向应用可写目录。
     */
    private fun applyEnv(pb: ProcessBuilder) {
        val env = pb.environment()
        val libDir = ensureLibs().absolutePath
        val tmp = File(EnvPaths.root(context), "tmp").apply { mkdirs() }

        env["LD_LIBRARY_PATH"] = libDir
        // TMPDIR 会被 guest（dpkg/mktemp/apt）直接读取，必须是 rootfs 内的路径。
        // 之前错填宿主路径 /data/user/0/.../rvc-env/tmp，guest 里不存在该目录，
        // 导致 ca-certificates 的 postinst 执行
        //   mktemp: failed to create file via template '/data/.../tmp/ca-certificates.tmp.XXXXXX'
        // 而 dpkg 报 "installed ca-certificates package post-installation script
        // subprocess returned error exit status 1"，把整次 apt install 拖死。
        env["TMPDIR"] = "/tmp"
        // PROOT_TMP_DIR 由 proot 自身在本机文件系统上使用，保持宿主路径。
        env["PROOT_TMP_DIR"] = tmp.absolutePath
        // 关键：proot 的 loader 路径编译死为 Termux 的 libexec 目录，
        // 不覆盖它，任何 guest 程序的 execve 都会失败。
        env["PROOT_LOADER"] = ensureLoader().absolutePath
        env["PROOT_NO_SECCOMP"] = "1"   // 部分国产 ROM 的 seccomp 过滤器会拦住 ptrace 加速路径
        env["HOME"] = "/root"
        env["LANG"] = "C.UTF-8"
        env["TERM"] = "xterm-256color"
        // 关键：proot 继承的是 Android 的 PATH（/product/bin:/apex/...），
        // guest 里根本没有这些目录，于是 bash/python3/apt 全部 "command not found"（127）。
        // 必须换成 rootfs 内的标准路径；绝对路径调用也照此生效。
        env["PATH"] = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

        // proot 用 ptrace 转译 syscall，PyTorch 的线程池在这种环境下
        // clone()/futex() 可能失败，抛 std::future_error: Broken promise。
        // 限制 OpenMP / MKL / OpenBLAS 的线程数能显著降低触发概率；
        // 真正的兜底是 pipeline.run_with_thread_fallback 的逐级降级。
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(1, 4).toString()
        env["OMP_NUM_THREADS"] = threads
        env["MKL_NUM_THREADS"] = threads
        env["OPENBLAS_NUM_THREADS"] = threads
        env["NUMEXPR_NUM_THREADS"] = threads
        env["VECLIB_MAXIMUM_THREADS"] = threads

        // 清掉 Android 注入的变量，避免 rootfs 内程序误判平台
        env.remove("LD_PRELOAD")
        for (k in listOf(
            "ANDROID_ROOT", "ANDROID_DATA", "ANDROID_STORAGE", "ANDROID_ART_ROOT",
            "ANDROID_DEXPREOPT_ROOT", "ANDROID_TZDATA_ROOT", "ANDROID_I18N_ROOT",
            "BOOTCLASSPATH", "DEX2OATBOOTCLASSPATH", "EXTERNAL_STORAGE"
        )) {
            env.remove(k)
        }

    }

    /**
     * 组装 proot 基础命令：绑定 /proc /sys /dev 等系统目录 + 挂载 app 工作副本。
     */
    fun baseCommand(): List<String> {
        val proot = ensureProot().absolutePath
        val env = EnvPaths.envRoot(context).absolutePath
        val app = EnvPaths.appRoot(context).absolutePath
        return listOf(
            proot,
            "-r", env,
            // -0 = --fake-root：proot 冒充 uid 0。缺了它 apt/dpkg 会以普通用户身份运行，
            //     安装时立刻 "Permission denied" 失败。这是 proot 跑发行版的前提。
            "-0",
            // -l = --link2symlink：把硬链接降级为符号链接。
            //     Android 的 /data 分区不允许跨目录硬链接，dpkg 解包时会失败。
            "-l",
            "-b", "/proc",
            "-b", "/sys",
            // 顺序有意义：proot 按"更具体的路径优先"匹配绑定，
            // /dev/shm 必须排在 /dev 之前，否则会被整棵 /dev 覆盖掉，
            // guest 里就又没有 shm 了（fairseq 导入失败的根因）。
            "-b", "${ensureShm().absolutePath}:/dev/shm",
            "-b", "/dev",
            "-b", "/dev/urandom",
            "-b", "$app:/root/rvc-app",
            // 音频/模型与用户文件隔离到外层目录：后端代码同步、故障重装不会误删；
            // 同时 App 可直接管理文件，不必通过下载副本才能删除。
            "-b", "${EnvPaths.modelsDir(context).apply { mkdirs() }.absolutePath}:/root/rvc-app/models",
            "-b", "${EnvPaths.uploadsDir(context).apply { mkdirs() }.absolutePath}:/root/rvc-app/uploads",
            "-b", "${EnvPaths.outputsDir(context).apply { mkdirs() }.absolutePath}:/root/rvc-app/outputs",
            "-w", "/root/rvc-app",
        )
    }

    /**
     * 同步执行一条命令，返回退出码。输出重定向到日志文件。
     * 适用于 bootstrap 等一次性安装命令。
     */
    fun execSync(args: List<String>, logFile: File): Int {
        val full = baseCommand() + args
        RvcLog.i("proot: exec ${full.joinToString(" ") { quote(it) }}")
        val pb = ProcessBuilder(full)
        pb.directory(EnvPaths.appRoot(context))
        pb.redirectErrorStream(true)
        pb.redirectOutput(ProcessBuilder.Redirect.appendTo(logFile))
        applyEnv(pb)
        val proc = pb.start()
        val code = proc.waitFor()
        RvcLog.i("proot: exec exited code=$code")
        return code
    }

    /**
     * 启动后端 server.py 进程（不等待，交由调用方持有 Process）。
     * 返回 Process 以便服务层监控存活。
     */
    fun startServer(logFile: File): Process {
        val full = baseCommand() + listOf(
            "/bin/bash", "-lc",
            "cd /root/rvc-app && exec python3 server.py"
        )
        RvcLog.i("proot: start server ${full.joinToString(" ") { quote(it) }}")
        val pb = ProcessBuilder(full)
        pb.directory(EnvPaths.appRoot(context))
        pb.redirectErrorStream(true)
        pb.redirectOutput(ProcessBuilder.Redirect.appendTo(logFile))
        applyEnv(pb)
        pb.environment()["RVC_HOME"] = EnvPaths.root(context).absolutePath
        pb.environment()["PYTHONUNBUFFERED"] = "1"
        return pb.start()
    }

    /**
     * 启动后端子进程并实时转发输出（服务层用来判断是否已监听端口）。
     */
    fun startServerStreaming(logFile: File, onLine: (String) -> Unit): Process {
        val full = baseCommand() + listOf(
            "/bin/bash", "-lc",
            "cd /root/rvc-app && exec python3 server.py"
        )
        val pb = ProcessBuilder(full)
        pb.directory(EnvPaths.appRoot(context))
        pb.redirectErrorStream(true)
        applyEnv(pb)
        pb.environment()["PYTHONUNBUFFERED"] = "1"
        val proc = pb.start()
        Thread {
            try {
                proc.inputStream.bufferedReader().forEachLine { line ->
                    try {
                        java.io.FileOutputStream(logFile, true).use { it.write((line + "\n").toByteArray()) }
                    } catch (_: Exception) { }
                    try { onLine(line) } catch (_: Exception) { }
                }
            } catch (_: Exception) { }
        }.apply { isDaemon = true; name = "server-log" }.start()
        return proc
    }

    /**
     * 在 proot 内执行一条命令并实时读取输出（用于安装进度回调）。
     */
    fun execStreaming(
        args: List<String>,
        onLine: (String) -> Unit,
        onExit: (Int) -> Unit
    ) {
        single.submit {
            val full = baseCommand() + args
            RvcLog.i("proot: stream exec ${full.joinToString(" ") { quote(it) }}")
            val pb = ProcessBuilder(full)
            pb.directory(EnvPaths.appRoot(context))
            pb.redirectErrorStream(true)
            applyEnv(pb)
            val proc = try {
                pb.start()
            } catch (e: Exception) {
                onLine("[错误] 无法启动 proot: ${e.message}")
                onExit(-1)
                return@submit
            }
            val reader = proc.inputStream.bufferedReader()
            try {
                while (reader.readLine()?.let { onLine(it); true } == true) {
                }
            } catch (_: Exception) {
            }
            val code = proc.waitFor()
            onExit(code)
        }
    }

    /**
     * 环境自检：在 rootfs 内执行一条最小命令，用于把 proot 的真实报错暴露给用户。
     */
    fun selfCheck(onResult: (Boolean, String) -> Unit) {
        single.submit {
            val sb = StringBuilder()
            // 先把依赖物释放到位，否则 diagnose 会把尚未释放的 loader 误报为不存在
            runCatching { ensureProot(); ensureLibs(); ensureLoader() }
            // 关键文件的真实状态：报错 EACCES 时，这行决定了下一步查什么
            sb.append(diagnose()).append('\n')

            var ok = false
            var semOk = false
            var stderr = ""
            // 自检分两步：
            //  1. 基本可执行性（echo + uname）
            //  2. POSIX 信号量可用性 —— 这是 fairseq/joblib 这类库的硬前提。
            //     只测第 1 步的话，缺 /dev/shm 要到用户真正跑推理时才暴露，
            //     报错还落在 synchronize.py 里，完全看不出和 /dev/shm 有关。
            // python3 此刻可能还没装（自检发生在 bootstrap 之前），
            // 所以信号量测试做成有条件的：装了才测，没装只报目录状态。
            val probe = listOf(
                "echo RVC_SELFCHECK_OK",
                "uname -m",
                "ls -ld /dev/shm 2>&1 | sed 's/^/SHM_DIR: /'",
                "if command -v python3 >/dev/null 2>&1; then " +
                    "python3 -c 'import multiprocessing as m; m.Lock(); print(\"RVC_SEM_OK\")' " +
                    "2>&1 | tail -2 | sed 's/^/SHM_SEM: /'; " +
                    "else echo 'SHM_SEM: python3 尚未安装，跳过'; fi",
            ).joinToString("; ")
            val full = baseCommand() + listOf("/bin/sh", "-c", probe)
            try {
                val pb = ProcessBuilder(full)
                pb.directory(EnvPaths.appRoot(context))
                pb.redirectErrorStream(true)
                applyEnv(pb)
                val proc = pb.start()
                proc.inputStream.bufferedReader().forEachLine { line ->
                    if (sb.length < 4000) sb.append(line).append('\n')
                    if (line.contains("RVC_SELFCHECK_OK")) ok = true
                    if (line.contains("RVC_SEM_OK")) semOk = true
                }
                proc.waitFor()
            } catch (e: Exception) {
                stderr = "启动失败: ${e.message}"
                sb.append(stderr)
            }

            // EACCES 兜底：把 rootfs 里所有 ELF/脚本强制补执行位后再试一次。
            // 这一步专门对付"proot 能跑、但 rootfs 里的 /usr/bin/sh 不可执行"。
            if (!ok) {
                val fixed = forceExecAll()
                if (fixed > 0) {
                    sb.append("\n[已强制修复 $fixed 个文件的可执行位，重试一次]\n")
                    try {
                        val pb2 = ProcessBuilder(full)
                        pb2.directory(EnvPaths.appRoot(context))
                        pb2.redirectErrorStream(true)
                        applyEnv(pb2)
                        val p2 = pb2.start()
                        p2.inputStream.bufferedReader().forEachLine { line ->
                            if (sb.length < 6000) sb.append(line).append('\n')
                            if (line.contains("RVC_SELFCHECK_OK")) ok = true
                        }
                        p2.waitFor()
                    } catch (e: Exception) {
                        sb.append("重试失败: ${e.message}")
                    }
                }
            }
            // 结论行单独打一条，方便在安装日志里一眼看到 /dev/shm 是否就位。
            sb.append("\n[结论] proot=").append(if (ok) "OK" else "FAIL")
                .append(" sem=").append(if (semOk) "OK" else "FAIL(或 python3 未装)")
            onResult(ok, sb.toString().trim())
        }
    }

    /** 打印关键文件的真实权限状态，用于定位 execve 的 EACCES。 */
    private fun diagnose(): String {
        val env = EnvPaths.envRoot(context)
        val targets = listOf(
            "usr/bin/sh", "usr/bin/dash", "usr/bin/bash",
            "usr/lib/ld-linux-aarch64.so.1", "usr/lib/aarch64-linux-gnu/ld-linux-aarch64.so.1",
            "bin/proot", "bin/proot-loader", "bin/libexec/proot/loader", "bin/lib/libtalloc.so.2"
        )
        val sb = StringBuilder("[诊断] rootfs=${env.absolutePath} exists=${env.exists()}\n")
        val shm = ensureShm()
        sb.append("  [shm] host=${shm.absolutePath} exists=${shm.exists()} " +
            "w=${shm.canWrite()} len=${shm.list()?.size ?: -1}\n")
        sb.append("  [shm] guest dev/shm exists=${File(env, "dev/shm").exists()}\n")
        for (t in targets) {
            val f = if (t.startsWith("bin/")) File(EnvPaths.root(context), t) else File(env, t)
            val link = if (isSymlink(f)) " -> " + readLink(f) else ""
            sb.append("  $t exists=${f.exists()} exec=${f.canExecute()} len=${f.length()}$link\n")
        }
        return sb.toString()
    }

    private fun isSymlink(f: File): Boolean = try {
        java.nio.file.Files.isSymbolicLink(f.toPath())
    } catch (_: Exception) {
        false
    }

    private fun readLink(f: File): String = try {
        java.nio.file.Files.readSymbolicLink(f.toPath()).toString()
    } catch (_: Exception) {
        "?"
    }

    /** 遍历 rootfs，把 ELF / shebang 文件强制 chmod +x，返回实际改动的文件数。 */
    private fun forceExecAll(): Int {
        val env = EnvPaths.envRoot(context)
        if (!env.exists()) return 0
        var n = 0
        val stack = ArrayDeque<File>()
        stack.add(env)
        val head = ByteArray(4)
        while (stack.isNotEmpty()) {
            val dir = stack.removeLast()
            for (f in (dir.listFiles() ?: continue)) {
                if (isSymlink(f)) continue
                if (f.isDirectory) {
                    f.setExecutable(true, false); f.setReadable(true, false)
                    stack.add(f)
                    continue
                }
                if (!f.isFile || f.canExecute()) continue
                var need = false
                try {
                    java.io.FileInputStream(f).use { input ->
                        val r = input.read(head)
                        if (r >= 4 && head[0] == 0x7f.toByte() && head[1] == 'E'.code.toByte() &&
                            head[2] == 'L'.code.toByte() && head[3] == 'F'.code.toByte()
                        ) need = true
                        else if (r >= 2 && head[0] == '#'.code.toByte() && head[1] == '!'.code.toByte()) need = true
                    }
                } catch (_: Exception) {
                }
                if (need) {
                    f.setExecutable(true, false)
                    if (f.canExecute()) n++
                }
            }
        }
        RvcLog.i("proot: forceExecAll fixed=$n")
        return n
    }

    private fun quote(s: String): String = if (s.contains(" ")) "\"$s\"" else s
}
