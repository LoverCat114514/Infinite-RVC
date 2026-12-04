# -*- coding: utf-8 -*-
"""
Synthesizer ONNX 导出端点端到端测试。

不依赖真模型：现场用随机权重造一份 v2 / 40kHz / f0=1 的 .pth（结构与
真模型完全一致，只是数值随机），然后走真实的 Flask 路由：
    GET    /api/models/<name>/onnx   → none
    POST   /api/models/<name>/onnx   → task_id
    GET    ...                       → exporting → ready
    GET    /api/models               → has_onnx / onnx_size
    GET    /api/models/<name>/info   → has_onnx
    POST   ...（重复）                → 409
    DELETE /api/models/<name>/onnx   → freed
    DELETE /api/models/<name>        → .pth 与 .onnx 一起消失

用法: python3 tools/test_onnx_export.py
"""
import os
import shutil
import sys
import time

# 构建机内存有限：把线程压到 1，避免导出 + ORT + PyTorch 同时铺开把机器打爆。
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import torch

torch.set_num_threads(1)

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "app", "src", "main", "assets", "app")
WORK = "/tmp/rvcapp-onnx-test"

V2_40K_CONFIG = [
    1025, 12800, 192, 192, 768, 2, 6, 3, 0, "1",
    [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
    [10, 8, 2, 2], 512, [16, 16, 4, 4],
    109, 256, 40000,
]

MODEL_NAME = "测试模型"


def fail(msg):
    print("FAIL: " + msg)
    sys.exit(1)


def ok(msg):
    print("  ok  " + msg)


def make_fake_pth(path):
    from infer.lib.infer_pack.models import SynthesizerTrnMs768NSFsid

    net = SynthesizerTrnMs768NSFsid(*V2_40K_CONFIG, is_half=False)
    cpt = {
        "weight": net.state_dict(),
        "config": list(V2_40K_CONFIG),
        "f0": 1,
        "version": "v2",
    }
    del net
    torch.save(cpt, path)


def install_fairseq_stub():
    """fairseq 只被 HuBERT 加载用到，导出路径完全不碰它。

    构建机没有 fairseq（Python 3.12 上装不上），这里放一个只满足 import 的
    空壳，让 server / rvc_inference 能被导入。真机上 fairseq 是装好的。
    """
    import types

    fairseq = types.ModuleType("fairseq")
    ckpt = types.ModuleType("fairseq.checkpoint_utils")
    utils = types.ModuleType("fairseq.utils")
    ckpt.load_model_ensemble_and_task = lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("测试环境没有真实 fairseq")
    )
    utils.index_put = lambda *a, **k: None
    fairseq.checkpoint_utils = ckpt
    fairseq.utils = utils
    sys.modules.setdefault("fairseq", fairseq)
    sys.modules.setdefault("fairseq.checkpoint_utils", ckpt)
    sys.modules.setdefault("fairseq.utils", utils)


def main():
    if os.path.isdir(WORK):
        shutil.rmtree(WORK)
    shutil.copytree(SRC, WORK)
    sys.path.insert(0, WORK)
    os.chdir(WORK)
    install_fairseq_stub()

    import server

    models_dir = server.app.config["MODELS_FOLDER"]
    pth = os.path.join(models_dir, MODEL_NAME + ".pth")
    make_fake_pth(pth)
    print("造出假模型 %.0f MB" % (os.path.getsize(pth) / 1048576))

    c = server.app.test_client()

    def get(path):
        r = c.get(path)
        return r.status_code, r.get_json()

    def post(path):
        r = c.post(path)
        return r.status_code, r.get_json()

    def delete(path):
        r = c.delete(path)
        return r.status_code, r.get_json()

    print("\n[1] 初始状态")
    code, body = get("/api/models")
    if code != 200 or not body["success"]:
        fail("模型列表失败 %s %s" % (code, body))
    item = body["models"][0]
    if item["has_onnx"] or item["onnx_size"] != 0:
        fail("初始不该有 onnx: %s" % item)
    ok("列表 has_onnx=false onnx_size=0")

    code, body = get("/api/models/%s/onnx" % MODEL_NAME)
    if body["state"] != "none":
        fail("初始状态应为 none，实际 %s" % body)
    ok("GET onnx → none")

    print("\n[2] 启动导出")
    code, body = post("/api/models/%s/onnx" % MODEL_NAME)
    if code != 200 or not body.get("success"):
        fail("启动导出失败 %s %s" % (code, body))
    task_id = body["task_id"]
    ok("POST onnx → task_id=%s" % task_id[:8])

    code, body = get("/api/models/%s/onnx" % MODEL_NAME)
    if body["state"] != "exporting":
        fail("应处于 exporting，实际 %s" % body)
    ok("GET onnx → exporting progress=%s" % body.get("progress"))

    print("\n[3] 等待导出完成")
    t0 = time.time()
    last = None
    while time.time() - t0 < 300:
        code, body = get("/api/models/%s/onnx" % MODEL_NAME)
        if body["state"] != "exporting":
            break
        if body.get("progress") != last:
            last = body.get("progress")
            print("      %3s%%  %s" % (last, body.get("message", "")))
        time.sleep(0.4)
    else:
        fail("导出超时")

    if body["state"] != "ready":
        fail("导出未成功: %s" % body)
    ok("导出完成 size=%.0f MB，用时 %.1fs" % (body["size"] / 1048576, time.time() - t0))

    task = server.get_task(task_id)
    if task["status"] != "done" or task["progress"] != 100:
        fail("任务状态不对: %s" % task)
    ok("任务 done: %s" % task["message"])

    print("\n[4] 导出结果可被识别")
    code, body = get("/api/models")
    item = body["models"][0]
    if not item["has_onnx"] or item["onnx_size"] != body["models"][0]["onnx_size"]:
        fail("列表没识别到 onnx: %s" % item)
    if item["onnx_size"] < 1024 * 1024:
        fail("onnx 体积异常小: %d" % item["onnx_size"])
    ok("列表 has_onnx=true onnx_size=%.0f MB" % (item["onnx_size"] / 1048576))

    code, body = get("/api/models/%s/info" % MODEL_NAME)
    if not body["model"]["has_onnx"]:
        fail("info 没带 has_onnx: %s" % body)
    ok("info has_onnx=true")

    print("\n[5] 重复导出被拒")
    code, body = post("/api/models/%s/onnx" % MODEL_NAME)
    if code != 409:
        fail("重复导出应 409，实际 %s %s" % (code, body))
    ok("409 %s" % body["error"])

    print("\n[6] 转换进行中禁止导出")
    with server.TASKS_LOCK:
        server.TASKS["fake-convert"] = {
            "id": "fake-convert", "status": "running", "kind": "convert",
            "model_path": pth, "created_at": "2026-12-04T00:00:00",
        }
    code, body = post("/api/models/%s/onnx" % MODEL_NAME)
    if code != 409:
        fail("有任务在跑时应 409，实际 %s %s" % (code, body))
    if "同时进行" not in body.get("error", ""):
        fail("409 原因应是「导出与转换不能同时进行」，实际 %s" % body)
    ok("409 %s" % body["error"])
    with server.TASKS_LOCK:
        server.TASKS.pop("fake-convert", None)

    print("\n[7] 删除 ONNX")
    code, body = delete("/api/models/%s/onnx" % MODEL_NAME)
    if code != 200 or not body.get("success"):
        fail("删除失败 %s %s" % (code, body))
    ok("释放 %.0f MB" % (body["freed"] / 1048576))
    code, body = get("/api/models/%s/onnx" % MODEL_NAME)
    if body["state"] != "none":
        fail("删除后应为 none，实际 %s" % body)
    ok("GET onnx → none")

    code, body = delete("/api/models/%s/onnx" % MODEL_NAME)
    if code != 404:
        fail("重复删除应 404，实际 %s" % code)
    ok("重复删除 404")

    print("\n[8] 旧版 ONNX 识别与覆盖重导")
    # 旧版（v0.0.17 及更早）的图里带 nsff0 但没有 rand_ini —— 图内仍留着
    # RandomNormalLike/RandomUniformLike 随机节点，会出电音。检测器只看这两个
    # 字节串，所以这里造一个最小假文件就能覆盖判定逻辑。
    onnx_path = os.path.join(models_dir, MODEL_NAME + ".onnx")
    with open(onnx_path, "wb") as fp:
        fp.write(b"ONNX-fake-graph" + b"\x00" * 64 + b"nsff0" + b"\x00" * 64)
    code, body = get("/api/models/%s/onnx" % MODEL_NAME)
    if body.get("state") != "legacy":
        fail("旧版图应判为 legacy，实际 %s" % body)
    ok("GET onnx → legacy：%s" % body.get("error", "")[:40])

    code, body = post("/api/models/%s/onnx" % MODEL_NAME)
    if code != 200 or not body.get("success"):
        fail("旧版图应允许直接覆盖重导，实际 %s %s" % (code, body))
    ok("旧版图 POST onnx → 允许覆盖，task=%s" % body["task_id"][:8])

    t0 = time.time()
    while time.time() - t0 < 300:
        code, body = get("/api/models/%s/onnx" % MODEL_NAME)
        if body["state"] != "exporting":
            break
        time.sleep(0.4)
    if body["state"] != "ready":
        fail("覆盖重导未成功: %s" % body)
    ok("覆盖重导完成 size=%.0f MB" % (body["size"] / 1048576))

    print("\n[9] 删模型连带删 ONNX")
    if not os.path.isfile(onnx_path):
        fail("onnx 文件不存在")
    code, body = delete("/api/models/%s" % MODEL_NAME)
    if code != 200 or not body.get("success"):
        fail("删模型失败 %s %s" % (code, body))
    if os.path.isfile(onnx_path):
        fail("删模型后 onnx 仍在: %s" % onnx_path)
    ok("deleted=%s" % body["deleted"])

    print("\n全部通过")


if __name__ == "__main__":
    main()
