"""
RVC翻唱工具 Web服务器
提供翻唱功能的Web API

Android APK 专用改造：
- /api/convert 异步任务化：提交后立即返回 task_id，后台线程执行转换
- 切片级落盘：pipeline 每推理完一段立即写分片 WAV，进程崩溃/被杀也不丢已完成部分
- /api/task/<task_id> 轮询任务状态：阶段、进度百分比、结果、错误
- 启动时扫描孤儿分片目录，合并恢复上次崩溃遗留的部分结果
- 默认仅监听 127.0.0.1，只允许 App 本机访问
"""

import os
import sys

# ---------------------------------------------------------------------------
# 线程数收敛
#
# proot 靠 ptrace 转译 syscall，PyTorch 的 at::parallel_for 在这种环境下
# 可能因为 clone()/futex() 失败而抛 std::future_error: Broken promise ——
# 任务提交出去，工作线程没跑起来，promise 析构时没 set_value，future.get()
# 就炸。RMVPE 的 E2E 是纯卷积网络，第一个把 8 个核心全吃满的算子，所以在
# 它身上先炸出来。
#
# 这里在导入 torch 之前就把线程数压到 4，配合 pipeline 里的逐级降级重试，
# 双保险。环境变量优先（ProotRunner 会设好），没设就自己取。
# ---------------------------------------------------------------------------
if not os.environ.get('OMP_NUM_THREADS'):
    _threads = str(min(4, os.cpu_count() or 4))
    os.environ['OMP_NUM_THREADS'] = _threads
    os.environ.setdefault('MKL_NUM_THREADS', _threads)
    os.environ.setdefault('OPENBLAS_NUM_THREADS', _threads)
    os.environ.setdefault('NUMEXPR_NUM_THREADS', _threads)

import uuid
import json
import logging
import re
import time
import threading
import traceback
import faulthandler
import atexit
import gc
from pathlib import Path
from datetime import datetime

import numpy as np
from scipy.io import wavfile

from flask import Flask, request, jsonify, send_file, render_template, Response
from flask_cors import CORS
from werkzeug.utils import secure_filename

# 添加当前目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from rvc_inference import RVCInference

# torch 已经由 rvc_inference 导入，这里补一次线程数收敛。
# 放在 import 之后是因为 torch.set_num_threads 只能操作已加载的库；
# 环境变量在导入前设好（见上文），两者配合覆盖两种启动路径。
try:
    import torch as _torch

    _torch.set_num_threads(min(4, os.cpu_count() or 4))
    # interop 池（JIT/并行算子间的并发）在 proot 下更容易出问题，压到 1
    _torch.set_num_interop_threads(1)
except Exception:  # 已设置过会抛 RuntimeError，忽略即可
    pass

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 原生崩溃（SIGSEGV / SIGABRT / std::future_error）不会走 Python 的 except，
# 进程直接消失，server.log 里只剩最后一行普通日志 —— 真机上的表现就是
# 「进度卡在 5%，然后后端悄悄重启了，一句报错都没有」。
# faulthandler 把原生栈直接写进独立文件，下次能看到到底死在哪一步。
CRASH_LOG = os.path.join(current_dir, '.state', 'crash.log')
try:
    os.makedirs(os.path.dirname(CRASH_LOG), exist_ok=True)
    _crash_fp = open(CRASH_LOG, 'a', encoding='utf-8', buffering=1)
    faulthandler.enable(file=_crash_fp, all_threads=True)
    atexit.register(faulthandler.disable)
except Exception:
    _crash_fp = None

# 创建Flask应用
app = Flask(__name__,
            static_folder='static',
            template_folder='templates')
CORS(app)

# 配置
app.config['UPLOAD_FOLDER'] = os.path.join(current_dir, 'uploads')
app.config['OUTPUT_FOLDER'] = os.path.join(current_dir, 'outputs')
app.config['MODELS_FOLDER'] = os.path.join(current_dir, 'models')
app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 1024  # 1GB限制（RVC模型.pth可能达上百MB）

# 分片落盘目录：崩溃恢复用
PARTS_DIR = os.path.join(app.config['OUTPUT_FOLDER'], '.parts')
os.makedirs(PARTS_DIR, exist_ok=True)

# 允许的音频格式
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'flac', 'ogg', 'm4a', 'aac'}

# 确保目录存在
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)
os.makedirs(app.config['MODELS_FOLDER'], exist_ok=True)

# 文件清理配置
FILE_RETENTION_HOURS = 24  # 文件保留时间（小时）



def cleanup_old_files(folder, hours=FILE_RETENTION_HOURS):
    """清理指定目录中超过保留时间的文件"""
    try:
        cutoff_time = time.time() - hours * 3600
        for f in os.listdir(folder):
            filepath = os.path.join(folder, f)
            if os.path.isfile(filepath):
                if os.path.getmtime(filepath) < cutoff_time:
                    os.remove(filepath)
                    logger.info(f"已清理过期文件: {filepath}")
    except Exception as e:
        logger.error(f"清理文件失败: {str(e)}")


# 初始化RVC推理器
inference = RVCInference(models_dir=app.config['MODELS_FOLDER'])


def allowed_file(filename):
    """检查文件是否允许上传"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def safe_model_filename(filename):
    """清理模型文件名，同时保留中文等非 ASCII 字符。

    werkzeug.secure_filename('中文模型.pth') 会返回 'pth'，扩展名也一起丢失；
    文件虽然保存成功，list_models() 的 *.pth 却永远扫不到。模型名只用于
    models 目录内的普通文件，因此这里去掉路径与控制字符即可，不做 ASCII 转写。
    """
    name = os.path.basename(str(filename or '').replace('\\', '/')).strip()
    name = re.sub(r'[\x00-\x1f<>:"/\\|?*]', '_', name)
    if not name.lower().endswith('.pth'):
        raise ValueError('只支持 .pth 格式的模型文件')
    stem = name[:-4].strip(' .')
    if not stem or stem in ('.', '..'):
        stem = 'model_' + uuid.uuid4().hex[:8]
    # 给扩展名和文件系统编码留出余量。
    return stem[:160] + '.pth'


def model_path_for_name(model_name):
    """把接口中的模型名解析为 models 内的 .pth 路径，拒绝路径穿越。"""
    name = str(model_name or '')
    if not name or name in ('.', '..') or '/' in name or '\\' in name or '\x00' in name:
        raise ValueError('无效的模型名称')
    path = os.path.abspath(os.path.join(app.config['MODELS_FOLDER'], name + '.pth'))
    root = os.path.abspath(app.config['MODELS_FOLDER'])
    if os.path.commonpath([root, path]) != root:
        raise ValueError('无效的模型名称')
    return path


def repair_legacy_model_names():
    """恢复旧版本用 secure_filename 上传后丢失扩展名的模型。"""
    folder = app.config['MODELS_FOLDER']
    for filename in os.listdir(folder):
        src = os.path.join(folder, filename)
        if not os.path.isfile(src) or '.' in filename:
            continue
        # 避免把 README 等小文件误认成模型；旧版错误命名的 pth 通常至少数 MB。
        if os.path.getsize(src) < 1024 * 1024:
            continue
        base = filename if filename.lower() != 'pth' else 'model'
        candidate = base + '.pth'
        counter = 2
        while os.path.exists(os.path.join(folder, candidate)):
            candidate = '%s_%d.pth' % (base, counter)
            counter += 1
        try:
            os.rename(src, os.path.join(folder, candidate))
            logger.info('恢复旧版模型文件名: %s -> %s', filename, candidate)
        except OSError as exc:
            logger.warning('恢复旧版模型文件名失败: %s', exc)


# ==================== 异步任务管理 ====================

TASKS = {}           # task_id -> task dict
TASKS_LOCK = threading.Lock()

STAGE_QUEUED = '排队中'
STAGE_LOADING = '加载模型'
STAGE_CONVERTING = '转换中'
STAGE_DONE = '完成'
STAGE_FAILED = '失败'
STAGE_PARTIAL = '部分完成'


# 任务账本：TASKS 是纯内存字典，进程一死就全没了，前端轮询只会拿到 404，
# 分不清「任务不存在」和「后端刚重启过、任务丢了」。落一份账本到磁盘，
# 重启后就能把 404 翻译成「后端中断，任务丢失」，而不是让界面无限重试。
TASKS_FILE = os.path.join(current_dir, '.state', 'tasks.json')
TASKS_KEEP = 50


def _load_task_ledger():
    try:
        with open(TASKS_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _save_task_ledger():
    """把内存任务表刷到磁盘。失败只记日志，绝不影响转换主流程。"""
    try:
        with TASKS_LOCK:
            items = sorted(
                TASKS.values(),
                key=lambda t: t.get('created_at') or '',
                reverse=True,
            )[:TASKS_KEEP]
        os.makedirs(os.path.dirname(TASKS_FILE), exist_ok=True)
        temp = TASKS_FILE + '.tmp'
        with open(temp, 'w', encoding='utf-8') as f:
            json.dump(items, f, ensure_ascii=False)
        os.replace(temp, TASKS_FILE)
    except Exception as exc:
        logger.warning('任务账本写入失败: %s', exc)


def _recover_task_ledger():
    """启动时把上次没跑完的任务标成「后端中断」，让前端拿到明确结论。"""
    items = _load_task_ledger()
    if not items:
        return 0
    changed = 0
    now = datetime.now().isoformat(timespec='seconds')
    with TASKS_LOCK:
        for item in items:
            tid = item.get('id')
            if not tid:
                continue
            if item.get('status') in ('pending', 'running'):
                item['status'] = 'failed'
                item['stage'] = STAGE_FAILED
                item['error'] = '后端进程中断（多为内存不足被系统结束），任务已丢失'
                item['message'] = '后端中断，请重试或改用更短的音频'
                item['finished_at'] = now
                changed += 1
            TASKS[tid] = item
    if changed:
        logger.warning('任务账本恢复: %d 个中断任务已标记失败', changed)
    _save_task_ledger()
    return changed


def create_task(**fields):
    task_id = uuid.uuid4().hex
    task = {
        'id': task_id,
        'status': 'pending',   # pending / running / done / failed / partial
        'stage': STAGE_QUEUED,
        'progress': 0,         # 0~100
        'message': '',
        'error': '',
        # 出错时的完整 traceback 与异常类型，供「导出诊断报告」带出去。
        # error 只放一句给人看的话，error_trace 才是给开发者看的。
        'error_trace': '',
        'error_type': '',
        'output_file': None,
        'download_url': None,
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'finished_at': None,
    }
    task.update(fields)
    with TASKS_LOCK:
        TASKS[task_id] = task
    _save_task_ledger()
    return task


def update_task(task_id, **fields):
    with TASKS_LOCK:
        task = TASKS.get(task_id)
        if task is None:
            return
        task.update(fields)
        snapshot = dict(task)
    # 只有终态或阶段切换才落盘：进度回调每段都会调 update_task，
    # 每段都刷盘会让慢速 eMMC 上的转换变慢。
    if snapshot.get('status') in ('done', 'failed', 'partial') or 'stage' in fields:
        _save_task_ledger()


def get_task(task_id):
    with TASKS_LOCK:
        task = TASKS.get(task_id)
        if task is None:
            return None
        # 返回副本，避免竞态
        return dict(task)


def _brief_error(exc):
    """把异常压成一句人话，放进 task['error'] 给界面直接显示。

    完整栈帧走 _record_error，两者分工不同：这条是给用户看的，
    那条是给开发者看的。用户看到 "KeyError: 'weight'" 只会更困惑。
    """
    name = type(exc).__name__
    msg = str(exc).strip()
    # PyTorch 线程池在 proot 下崩掉时的报错对用户毫无意义，
    # 直接翻译成能指导操作的句子。
    if 'Broken promise' in msg or 'future_error' in msg:
        return ('推理线程异常（std::future_error）。已自动降级重试，'
                '若仍失败请改用 Crepe 或 Harvest 音高算法')
    # 常见异常翻译成人话，剩下的原样带上类型名，至少能搜
    table = {
        'OutOfMemoryError': '内存不足，请换短一点的音频或关闭其它应用后重试',
        'MemoryError': '内存不足，请换短一点的音频或关闭其它应用后重试',
        'FileNotFoundError': '文件缺失：%s',
        'PermissionError': '没有权限访问：%s',
        'KeyError': '模型文件不兼容（缺少字段 %s），请确认是 RVC 的 .pth 模型',
        'RuntimeError': '%s',
        'ValueError': '%s',
        'OSError': '%s',
    }
    if name in table:
        try:
            return table[name] % msg if '%s' in table[name] else table[name]
        except TypeError:
            return f'{name}: {msg}'
    return f'{name}: {msg}' if msg else name


def _record_error(task_id, exc, tb):
    """把异常类型与完整 traceback 记到任务上（不覆盖 error 的人话）。"""
    update_task(task_id, error_type=type(exc).__name__, error_trace=tb or '')


# 历史记录仅保存元数据，删除时连同真实输入/输出音频一起删除。
HISTORY_FILE = os.path.join(current_dir, '.state', 'history.json')
HISTORY_LIMIT = 100
HISTORY_LOCK = threading.Lock()


def read_history():
    with HISTORY_LOCK:
        try:
            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except (OSError, ValueError):
            return []


def remove_audio_file(path, folder):
    """删除指定目录内的普通文件，防止历史数据造成路径穿越。"""
    ok, _, _ = purge_file(path, folder)
    return ok


def purge_file(path, folder, fallback_name=None):
    """删除文件并**回读磁盘确认**。

    只相信 os.remove 不抛异常是不够的：proot / FUSE / 部分安卓存储驱动下
    删除可能"成功返回但文件仍在"，用户看到的后果就是删了不释放空间。
    返回 (是否已确认删除, 释放字节数, 残留路径或 None)。

    fallback_name 用于老记录：早期版本写历史时 output_path 可能为 None，
    只有 output_file 名字，靠名字回拼路径才不会漏删。
    """
    if not path and fallback_name:
        path = os.path.join(folder, os.path.basename(fallback_name))
    if not path:
        return False, 0, None
    path = os.path.abspath(path)
    root = os.path.abspath(folder)
    try:
        if os.path.commonpath([root, path]) != root or not os.path.isfile(path):
            return False, 0, None
        size = os.path.getsize(path)
    except (OSError, ValueError):
        return False, 0, None
    try:
        os.remove(path)
    except OSError:
        pass
    # 回读确认：不存在的才算删掉，否则如实报告残留
    if os.path.exists(path):
        return False, 0, path
    return True, size, None


def trim_history(items):
    """最多保留 100 条，超出即删除最旧记录与对应的真实音频。"""
    removed = []
    while len(items) > HISTORY_LIMIT:
        old = items.pop()
        remove_audio_file(old.get('output_path'), app.config['OUTPUT_FOLDER'])
        remove_audio_file(old.get('input_path'), app.config['UPLOAD_FOLDER'])
        removed.append(old.get('id'))
    return removed


def write_history(items):
    with HISTORY_LOCK:
        trim_history(items)
        os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
        temp = HISTORY_FILE + '.tmp'
        with open(temp, 'w', encoding='utf-8') as f:
            json.dump(items, f, ensure_ascii=False)
        os.replace(temp, HISTORY_FILE)


def record_task_history(task):
    """在任务终态落历史；即使转换失败也记录，方便定位。"""
    path = task.get('output_path') or ''
    exists = bool(path and os.path.isfile(path))
    item = {
        'id': task['id'],
        'created_at': task.get('created_at'),
        'finished_at': task.get('finished_at'),
        'model': os.path.basename(task.get('model_path') or '').removesuffix('.pth'),
        'input_name': os.path.basename(task.get('input_path') or ''),
        'input_path': task.get('input_path'),
        'output_file': task.get('output_file') if exists else None,
        'output_path': path if exists else None,
        'params': task.get('params') or {},
        'status': task.get('status'),
        'size': os.path.getsize(path) if exists else 0,
        # 失败任务也进历史，错误信息要一起留下 —— 用户回头翻记录时
        # 才知道当初为什么没出来音频，而不是只看到一条空记录。
        'error': task.get('error') or '',
        'error_type': task.get('error_type') or '',
        'error_trace': task.get('error_trace') or '',
    }
    items = read_history()
    items = [old for old in items if old.get('id') != item['id']]
    items.insert(0, item)
    write_history(items)


def merge_segments(parts_dir, output_path):
    """把分片 WAV 顺序合并为一个完整 WAV。返回是否成功。"""
    seg_files = sorted(
        [f for f in os.listdir(parts_dir) if re.match(r'^seg_\d+\.wav$', f)],
        key=lambda f: int(re.search(r'\d+', f).group())
    )
    if not seg_files:
        return False
    sample_rates = set()
    chunks = []
    for fn in seg_files:
        sr, data = wavfile.read(os.path.join(parts_dir, fn))
        sample_rates.add(sr)
        chunks.append(data)
    if len(sample_rates) != 1 or not chunks:
        return False
    merged = np.concatenate(chunks, axis=0)
    wavfile.write(output_path, sample_rates.pop(), merged)
    return True


def recover_parts_for_task(task_id):
    """任务失败/崩溃后，尝试用已落盘分片合并出部分结果，返回输出文件名。"""
    parts_dir = os.path.join(PARTS_DIR, task_id)
    if not os.path.isdir(parts_dir):
        return None
    seg_files = [f for f in os.listdir(parts_dir) if re.match(r'^seg_\d+\.wav$', f)]
    if not seg_files:
        return None
    partial_name = f"partial_{task_id}.wav"
    partial_path = os.path.join(app.config['OUTPUT_FOLDER'], partial_name)
    if merge_segments(parts_dir, partial_path):
        # 合并成功，清理分片目录
        for f in os.listdir(parts_dir):
            try:
                os.remove(os.path.join(parts_dir, f))
            except OSError:
                pass
        try:
            os.rmdir(parts_dir)
        except OSError:
            pass
        return partial_name
    return None


def cleanup_parts(task_id):
    """任务正常完成，清理分片目录。"""
    parts_dir = os.path.join(PARTS_DIR, task_id)
    if not os.path.isdir(parts_dir):
        return
    for f in os.listdir(parts_dir):
        try:
            os.remove(os.path.join(parts_dir, f))
        except OSError:
            pass
    try:
        os.rmdir(parts_dir)
    except OSError:
        pass


# ==================== 路由 ====================

@app.route('/')
def index():
    """健康检查 / 根路径。

    APK 使用原生界面，未打包 templates/ 与 static/，
    因此这里不再渲染模板，直接返回服务状态 JSON，便于排查后端是否真的活着。
    """
    return jsonify({
        'ok': True,
        'service': 'RVC-Android backend',
        'models': len(inference.list_models()),
        'ui': 'android-native',
    })


@app.route('/api/models', methods=['GET'])
def list_models():
    """获取所有可用模型"""
    try:
        repair_legacy_model_names()
        models = inference.list_models()
        models.sort(key=lambda item: item['name'].casefold())
        return jsonify({
            'success': True,
            'models': models
        })
    except Exception as e:
        logger.error(f"获取模型列表失败: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/models/<model_name>', methods=['DELETE'])
def delete_model(model_name):
    """删除模型及其配套索引；正在运行的任务仍持有原文件时拒绝删除。"""
    try:
        path = model_path_for_name(model_name)
        if not os.path.isfile(path):
            return jsonify({'success': False, 'error': '模型不存在'}), 404
        with TASKS_LOCK:
            running = any(t.get('status') in ('pending', 'running') and
                          t.get('model_path') == path for t in TASKS.values())
        if running:
            return jsonify({'success': False, 'error': '该模型正在转换，请等待任务完成'}), 409
        indexes = sorted(Path(app.config['MODELS_FOLDER']).glob(model_name + '*.index'))
        onnx_path = os.path.splitext(path)[0] + '.onnx'
        os.remove(path)
        deleted = [os.path.basename(path)]
        for idx in indexes:
            try:
                os.remove(str(idx))
                deleted.append(idx.name)
            except OSError:
                pass
        # 同名 .onnx 是从这份 .pth 导出的，.pth 没了它就是孤儿：留着既占
        # 105MB 左右的空间，又会在 load_model 里被当成可用图去加载。
        if os.path.isfile(onnx_path):
            try:
                os.remove(onnx_path)
                deleted.append(os.path.basename(onnx_path))
            except OSError:
                pass
        # 清除当前模型缓存，防止下一次转换加载已不存在的文件。
        if inference.current_model_path == path:
            inference.current_model_path = None
            inference.net_g = None
            inference.pipeline = None
            inference.cpt = None
        return jsonify({'success': True, 'deleted': deleted})
    except ValueError as exc:
        return jsonify({'success': False, 'error': str(exc)}), 400
    except Exception as exc:
        return jsonify({'success': False, 'error': str(exc)}), 500


@app.route('/api/models/<model_name>/index', methods=['POST'])
def upload_index(model_name):
    """给指定模型上传配套索引；同一模型只保留一份，保证 glob 命中它。"""
    try:
        model_path = model_path_for_name(model_name)
        if not os.path.isfile(model_path):
            return jsonify({'success': False, 'error': '请先导入该模型的 .pth 文件'}), 404
        file = request.files.get('index')
        if file is None or not file.filename:
            return jsonify({'success': False, 'error': '请选择 .index 文件'}), 400
        if not file.filename.lower().endswith('.index'):
            return jsonify({'success': False, 'error': '只支持 .index 格式的索引文件'}), 400
        dest = os.path.join(app.config['MODELS_FOLDER'], model_name + '.index')
        temp = dest + '.uploading'
        file.save(temp)
        if os.path.getsize(temp) < 16:
            os.remove(temp)
            return jsonify({'success': False, 'error': '索引文件内容为空或已损坏'}), 400
        for old in Path(app.config['MODELS_FOLDER']).glob(model_name + '*.index'):
            if os.path.abspath(str(old)) != os.path.abspath(dest):
                os.remove(str(old))
        os.replace(temp, dest)
        return jsonify({'success': True, 'index_file': os.path.basename(dest), 'linked': True})
    except ValueError as exc:
        return jsonify({'success': False, 'error': str(exc)}), 400
    except Exception as exc:
        logger.exception('索引上传失败')
        return jsonify({'success': False, 'error': str(exc)}), 500


@app.route('/api/models/upload', methods=['POST'])
def upload_model():
    """上传模型文件"""
    try:
        if 'model' not in request.files:
            return jsonify({
                'success': False,
                'error': '没有上传模型文件'
            }), 400

        file = request.files['model']
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': '未选择文件'
            }), 400

        if not file.filename.lower().endswith('.pth'):
            return jsonify({
                'success': False,
                'error': '只支持.pth格式的模型文件'
            }), 400

        # 保留中文模型名；secure_filename 会把“中文.pth”错误地变成无扩展名文件。
        filename = safe_model_filename(file.filename)
        filepath = os.path.join(app.config['MODELS_FOLDER'], filename)
        file.save(filepath)

        # 获取模型信息
        model_info = inference.get_model_info(filepath)

        logger.info(f"模型上传成功: {filename}")
        return jsonify({
            'success': True,
            'message': '模型上传成功',
            'model': {
                'name': filename.rsplit('.', 1)[0],
                'path': filepath,
                'info': model_info
            }
        })

    except Exception as e:
        logger.error(f"模型上传失败: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/models/<model_name>/info', methods=['GET'])
def get_model_info(model_name):
    """获取模型详细信息"""
    try:
        try:
            model_path = model_path_for_name(model_name)
        except ValueError as exc:
            return jsonify({'success': False, 'error': str(exc)}), 400
        if not os.path.exists(model_path):
            return jsonify({
                'success': False,
                'error': f'模型不存在: {model_name}'
            }), 404

        model_info = inference.get_model_info(model_path)
        index_files = list(Path(app.config['MODELS_FOLDER']).glob(model_name + '*.index'))
        onnx_path = os.path.splitext(model_path)[0] + '.onnx'
        has_onnx = os.path.isfile(onnx_path)

        return jsonify({
            'success': True,
            'model': {
                'name': model_name,
                'info': model_info,
                'has_index': bool(index_files),
                'index_file': index_files[0].name if index_files else None,
                'has_onnx': has_onnx,
                'onnx_size': os.path.getsize(onnx_path) if has_onnx else 0,
            }
        })

    except Exception as e:
        logger.error(f"获取模型信息失败: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# ---------------------------------------------------------------------------
# Synthesizer ONNX 导出
#
# 实测（OnePlus 13T / SM8750，64s 音频）：HuBERT 12.93s、RMVPE 79.17s、
# Synthesizer 260.80s —— Synthesizer 占总时长 74%。同一份随机权重在
# 8 线程下对比，3800 帧（设备单段实际帧数）PyTorch 49.67s → ORT CPU EP
# 27.65s，约 1.80x，推算设备上 infer 260.80s → 约 145s。
#
# 设备的 ORT 1.23.2 只有 AzureExecutionProvider + CPUExecutionProvider，
# 没有 XNNPACK（libonnxruntime.so 里 Xnnpack 字样只在 provider 名表里），
# 所以这里是「裸 CPU EP 仍比 PyTorch 快」，不是 XNNPACK 的功劳。
#
# 模型是用户自备的，没法替用户托管 ONNX，只能在 App 里就地导出。
# ---------------------------------------------------------------------------
ONNX_TMP_DIR = os.path.join(app.config['MODELS_FOLDER'], '.onnx-export')


def _onnx_path_for(model_path):
    return os.path.splitext(model_path)[0] + '.onnx'


def _onnx_is_legacy(onnx_path):
    """图内仍带随机节点或 float32 相位累加的旧版 ONNX 返回 True（会产生电音）。

    判据与实现都在 onnx_engine.onnx_is_legacy，这里只做懒加载转发：
    server 启动时不 import onnxruntime，避免拉长冷启动。
    """
    try:
        from onnx_engine import onnx_is_legacy
    except Exception as exc:
        logger.warning("无法加载 onnx_engine，跳过旧版 ONNX 检查: %s", exc)
        return False
    return onnx_is_legacy(onnx_path)


def _running_export(model_name):
    with TASKS_LOCK:
        for t in TASKS.values():
            if (t.get('kind') == 'onnx_export'
                    and t.get('model_name') == model_name
                    and t.get('status') in ('pending', 'running')):
                return dict(t)
    return None


def _last_export(model_name):
    with TASKS_LOCK:
        items = [t for t in TASKS.values()
                 if t.get('kind') == 'onnx_export' and t.get('model_name') == model_name]
    if not items:
        return None
    items.sort(key=lambda t: t.get('created_at') or '', reverse=True)
    return dict(items[0])


@app.route('/api/models/<model_name>/onnx', methods=['GET'])
def model_onnx_status(model_name):
    """查询该模型的 Synthesizer ONNX 状态。"""
    try:
        try:
            model_path = model_path_for_name(model_name)
        except ValueError as exc:
            return jsonify({'success': False, 'error': str(exc)}), 400
        if not os.path.isfile(model_path):
            return jsonify({'success': False, 'error': '模型不存在'}), 404

        job = _running_export(model_name)
        if job is not None:
            return jsonify({
                'success': True,
                'state': 'exporting',
                'task_id': job.get('id'),
                'progress': job.get('progress', 0),
                'message': job.get('message', ''),
            })
        onnx_path = _onnx_path_for(model_path)
        if os.path.isfile(onnx_path):
            size = os.path.getsize(onnx_path)
            # 旧版图内带随机节点或 float32 相位累加，会出电音且每次结果都不同，必须重新导出。
            if _onnx_is_legacy(onnx_path):
                return jsonify({
                    'success': True,
                    'state': 'legacy',
                    'size': size,
                    'path': onnx_path,
                    'error': '这个 ONNX 是旧版导出的（图内是 float32 相位累加或随机节点，会出电音），请重新导出',
                })
            return jsonify({
                'success': True,
                'state': 'ready',
                'size': size,
                'path': onnx_path,
            })
        last = _last_export(model_name)
        if last is not None and last.get('status') == 'failed':
            return jsonify({
                'success': True,
                'state': 'failed',
                'error': last.get('error') or '导出失败',
                'error_type': last.get('error_type', ''),
            })
        return jsonify({'success': True, 'state': 'none'})
    except Exception as exc:
        logger.error(f"查询 ONNX 状态失败: {exc}")
        return jsonify({'success': False, 'error': str(exc)}), 500


@app.route('/api/models/<model_name>/onnx', methods=['POST'])
def model_onnx_export(model_name):
    """把该模型的 Synthesizer 导出成同名 .onnx（异步）。"""
    try:
        try:
            model_path = model_path_for_name(model_name)
        except ValueError as exc:
            return jsonify({'success': False, 'error': str(exc)}), 400
        if not os.path.isfile(model_path):
            return jsonify({'success': False, 'error': '模型不存在'}), 404

        # 导出要同时驻留「权重 + net_g + ONNX protobuf」三份（v2 40k 约
        # 300~400MB），转换期 RSS 本来就在 2.4GB 上下，两者叠加必炸。
        with TASKS_LOCK:
            busy = [t for t in TASKS.values() if t.get('status') in ('pending', 'running')]
        if busy:
            return jsonify({
                'success': False,
                'error': '有任务正在运行，导出与转换不能同时进行，请等它结束'
            }), 409
        if _running_export(model_name) is not None:
            return jsonify({'success': False, 'error': '该模型正在导出'}), 409
        existing = _onnx_path_for(model_path)
        if os.path.isfile(existing):
            # 旧版图（图内 float32 相位累加或随机节点、会出电音）直接允许覆盖重导，
            # 否则用户得先手动删一次，多一步且容易困惑。
            if not _onnx_is_legacy(existing):
                return jsonify({
                    'success': False,
                    'error': '该模型已有 ONNX 文件；要重新导出请先删除'
                }), 409
            logger.info("检测到旧版 ONNX（图内 float32 相位累加或随机节点），将覆盖重新导出: %s", model_name)

        task = create_task(
            kind='onnx_export',
            model_name=model_name,
            model_path=model_path,
            stage='导出 ONNX',
            progress=0,
            message='排队中',
        )
        threading.Thread(
            target=_onnx_export_worker,
            args=(task['id'], model_name, model_path),
            daemon=True,
        ).start()
        return jsonify({'success': True, 'task_id': task['id']})
    except Exception as exc:
        logger.error(f"启动 ONNX 导出失败: {exc}")
        return jsonify({'success': False, 'error': str(exc)}), 500


@app.route('/api/models/<model_name>/onnx', methods=['DELETE'])
def model_onnx_delete(model_name):
    """删除该模型的 ONNX，下次转换退回 PyTorch。"""
    try:
        try:
            model_path = model_path_for_name(model_name)
        except ValueError as exc:
            return jsonify({'success': False, 'error': str(exc)}), 400
        onnx_path = _onnx_path_for(model_path)
        if not os.path.isfile(onnx_path):
            return jsonify({'success': False, 'error': '该模型没有 ONNX 文件'}), 404
        if _running_export(model_name) is not None:
            return jsonify({'success': False, 'error': '正在导出，请等待完成'}), 409
        size = os.path.getsize(onnx_path)
        os.remove(onnx_path)
        # net_g 可能还是这个文件的 ORT session，文件没了必须让下一次
        # load_model 重新走 PyTorch。
        if inference.current_model_path == model_path:
            inference.current_model_path = None
            inference.net_g = None
            inference.pipeline = None
            inference.cpt = None
        logger.info("已删除 ONNX: %s（释放 %.0f MB）", model_name, size / 1048576)
        return jsonify({'success': True, 'freed': size})
    except Exception as exc:
        logger.error(f"删除 ONNX 失败: {exc}")
        return jsonify({'success': False, 'error': str(exc)}), 500


def _onnx_export_worker(task_id, model_name, model_path):
    """后台导出线程。调用方已保证此刻没有转换任务在跑。"""
    onnx_path = _onnx_path_for(model_path)
    try:
        update_task(task_id, status='running', progress=1, message='准备中')
        # 先把推理器里已加载的模型卸掉，否则导出要在已有 1~2GB 常驻内存
        # 之上再叠 300~400MB。导出期间不会有转换进来，卸掉是安全的。
        try:
            inference.current_model_path = None
            inference.net_g = None
            inference.pipeline = None
            inference.hubert_model = None
            inference.cpt = None
            gc.collect()
        except Exception:
            pass

        os.makedirs(ONNX_TMP_DIR, exist_ok=True)
        from export_onnx import export_synthesizer

        def _report(pct, msg):
            update_task(task_id, progress=int(pct), message=msg)

        result = export_synthesizer(model_path, ONNX_TMP_DIR, progress=_report, verify=True)

        # 先写临时目录再 os.replace：load_model 只判断文件存不存在，
        # 半成品 .onnx 会被当成可用图去加载，下一次转换直接报 ORT 解析错误。
        os.replace(result['path'], onnx_path)
        rel = result.get('max_rel_error')
        update_task(
            task_id,
            status='done',
            stage=STAGE_DONE,
            progress=100,
            message='导出完成 %.0f MB（与 PyTorch 最大偏差 %.2f%%）' % (
                result['size'] / 1048576, (rel or 0.0) * 100),
            output_file=os.path.basename(onnx_path),
            finished_at=datetime.now().isoformat(timespec='seconds'),
        )
        logger.info("ONNX 导出完成: %s（%.0f MB）", model_name, result['size'] / 1048576)
    except Exception as exc:
        tb = traceback.format_exc()
        logger.error("ONNX 导出失败 %s: %s\n%s", model_name, exc, tb)
        _record_error(task_id, exc, tb)
        update_task(
            task_id,
            status='failed',
            stage=STAGE_FAILED,
            message='导出失败',
            error=_brief_error(exc),
            finished_at=datetime.now().isoformat(timespec='seconds'),
        )
        for leftover in Path(ONNX_TMP_DIR).glob('*.onnx'):
            try:
                os.remove(str(leftover))
            except OSError:
                pass
    finally:
        try:
            os.rmdir(ONNX_TMP_DIR)
        except OSError:
            pass
        gc.collect()


@app.route('/api/convert', methods=['POST'])
def convert_audio():
    """提交异步转换任务，立即返回 task_id。实际转换在后台线程执行。"""
    try:
        # 检查音频文件
        if 'audio' not in request.files:
            return jsonify({
                'success': False,
                'error': '没有上传音频文件'
            }), 400

        audio_file = request.files['audio']
        if audio_file.filename == '':
            return jsonify({
                'success': False,
                'error': '未选择音频文件'
            }), 400

        if not allowed_file(audio_file.filename):
            return jsonify({
                'success': False,
                'error': f'不支持的音频格式，支持: {", ".join(ALLOWED_EXTENSIONS)}'
            }), 400

        # 获取参数并验证范围
        model_name = request.form.get('model', '')

        try:
            f0_up_key = int(request.form.get('key', 0))
            if f0_up_key < -12 or f0_up_key > 12:
                return jsonify({'success': False, 'error': '变调参数必须在-12到12之间'}), 400
        except ValueError:
            return jsonify({'success': False, 'error': '无效的变调参数'}), 400

        f0_method = request.form.get('method', 'harvest')
        if f0_method not in ['harvest', 'pm', 'crepe', 'rmvpe']:
            return jsonify({'success': False, 'error': '无效的音高提取方法'}), 400

        try:
            index_rate = float(request.form.get('index_rate', 0.55))
            if index_rate < 0 or index_rate > 1:
                return jsonify({'success': False, 'error': '索引匹配率必须在0到1之间'}), 400
        except ValueError:
            return jsonify({'success': False, 'error': '无效的索引匹配率'}), 400

        try:
            filter_radius = int(request.form.get('filter_radius', 3))
            if filter_radius < 0 or filter_radius > 7:
                return jsonify({'success': False, 'error': '滤波半径必须在0到7之间'}), 400
        except ValueError:
            return jsonify({'success': False, 'error': '无效的滤波半径'}), 400

        try:
            rms_mix_rate = float(request.form.get('rms_mix_rate', 1.0))
            if rms_mix_rate < 0 or rms_mix_rate > 1:
                return jsonify({'success': False, 'error': 'RMS混合率必须在0到1之间'}), 400
        except ValueError:
            return jsonify({'success': False, 'error': '无效的RMS混合率'}), 400

        try:
            protect = float(request.form.get('protect', 0.33))
            if protect < 0 or protect > 0.5:
                return jsonify({'success': False, 'error': '保护参数必须在0到0.5之间'}), 400
        except ValueError:
            return jsonify({'success': False, 'error': '无效的保护参数'}), 400

        if not model_name:
            return jsonify({
                'success': False,
                'error': '未选择模型'
            }), 400

        # 查找模型文件（模型名允许中文，但不允许路径）
        try:
            model_path = model_path_for_name(model_name)
        except ValueError as exc:
            return jsonify({'success': False, 'error': str(exc)}), 400
        if not os.path.exists(model_path):
            return jsonify({
                'success': False,
                'error': f'模型不存在: {model_name}'
            }), 400

        # 原音频可能是中文名，不能使用会丢掉文件名的 secure_filename。
        original_name = os.path.basename(audio_file.filename.replace('\\', '/'))
        original_name = re.sub(r'[\x00-\x1f]', '', original_name).strip() or 'audio.wav'
        audio_filename = original_name

        # 落盘文件名必须同时满足两件事：
        #   1. 磁盘上安全（不能有空格/方括号等，否则下载接口的 ^[\w\-\.]+$ 会拒 400）；
        #   2. 用户能看出是哪首歌。
        # 做法：保留原名的字母/数字/中文，其它字符统一压成下划线。
        safe_stem = re.sub(r'[^\w\u4e00-\u9fff\-]+', '_', original_name.rsplit('.', 1)[0]).strip('_')
        if not safe_stem:
            safe_stem = 'audio'
        safe_ext = original_name.rsplit('.', 1)[-1].lower() if '.' in original_name else 'wav'

        unique_filename = f"{uuid.uuid4().hex[:8]}_{safe_stem}.{safe_ext}"
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        audio_file.save(input_path)

        # 输出文件名沿用同一套清洗规则，保证 /api/download/<name> 的校验能通过。
        output_filename = f"converted_{uuid.uuid4().hex[:8]}_{safe_stem}.wav"
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)

        # 查找索引文件
        index_path = ""
        index_files = list(Path(app.config['MODELS_FOLDER']).glob(f"{model_name}*.index"))
        if index_files:
            index_path = str(index_files[0])

        # 转换成功后是否顺手删掉输入副本：原声副本是纯中转文件，
        # 留着只会白占空间（用户反馈原声目录堆到 347MB 就是这么来的）。
        auto_delete_input = request.form.get('auto_delete_input', '0') in ('1', 'true', 'True')

        # 创建任务，后台线程执行
        task = create_task(
            auto_delete_input=auto_delete_input,
            input_path=input_path,
            model_path=model_path,
            index_path=index_path,
            output_path=output_path,
            output_filename=output_filename,
            params={
                'f0_up_key': f0_up_key,
                'f0_method': f0_method,
                'index_rate': index_rate,
                'filter_radius': filter_radius,
                'rms_mix_rate': rms_mix_rate,
                'protect': protect,
            },
        )

        worker = threading.Thread(
            target=_convert_worker,
            args=(task['id'], input_path, model_path, index_path, output_path, output_filename,
                  f0_up_key, f0_method, index_rate, filter_radius, rms_mix_rate, protect),
            daemon=True,
        )
        worker.start()

        logger.info(f"转换任务已提交: task_id={task['id']}, model={model_name}, audio={audio_filename}")
        return jsonify({
            'success': True,
            'task_id': task['id'],
            'message': '转换任务已提交，请轮询 /api/task/<task_id> 获取进度'
        })

    except Exception as e:
        logger.error(f"提交转换任务失败: {str(e)}")
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


def _convert_worker(task_id, input_path, model_path, index_path, output_path,
                    output_filename, f0_up_key, f0_method, index_rate,
                    filter_radius, rms_mix_rate, protect):
    """后台转换线程：加载模型 → 分片落盘转换 → 收尾合并。"""
    seg_counter = [0]
    seg_lock = threading.Lock()
    parts_dir = os.path.join(PARTS_DIR, task_id)
    os.makedirs(parts_dir, exist_ok=True)

    # 总时长：用来把「已处理秒数」换算成百分比。
    # 之前是按「每段约 30 秒」估算总段数，但 pipeline 的实际切点是
    # x_center（内存受限配置下 38 秒、充足配置下 60 秒）而不是 30 秒，
    # 估算值系统性地偏大，进度就会长期卡在很低的百分比上不动。
    # 直接累计每段真实采样数最准，也跟切点配置无关。
    total_sec = [0.0]
    try:
        import librosa
        total_sec[0] = float(librosa.get_duration(filename=input_path))
    except Exception:
        logger.warning("无法读取音频总时长，进度将按段数估算")
    processed_sec = [0.0]

    def segment_callback(seg):
        """每推理完一段立即落盘分片 WAV（崩溃不丢已完成部分）。"""
        with seg_lock:
            seg_counter[0] += 1
            idx = seg_counter[0]
        tgt_sr = getattr(inference, 'tgt_sr', None) or 16000
        part_path = os.path.join(parts_dir, f"seg_{idx}.wav")
        wavfile.write(part_path, tgt_sr, seg)

        processed_sec[0] += float(len(seg)) / float(tgt_sr)
        if total_sec[0] > 0.05:
            done_ratio = min(1.0, processed_sec[0] / total_sec[0])
            # 5% 是「模型已加载」，95% 留给收尾合并，中间线性推进
            pct = 5 + int(done_ratio * 90)
            msg = "已处理 %d 段 · %.1fs / %.1fs" % (idx, processed_sec[0], total_sec[0])
        else:
            pct = min(95, 5 + idx * 5)
            msg = "已处理 %d 段" % idx
        update_task(
            task_id,
            stage=STAGE_CONVERTING,
            progress=pct,
            message=msg,
        )

    try:
        update_task(task_id, status='running', stage=STAGE_LOADING, progress=2,
                    message='正在加载模型')

        # 加载模型（如果需要或切换了模型）
        if inference.current_model_path != model_path or inference.net_g is None:
            inference.load_model(model_path)

        update_task(task_id, stage=STAGE_CONVERTING, progress=5, message='模型加载完成，开始转换')

        logger.info(f"开始转换: task_id={task_id}, {input_path} -> {output_filename}")
        success = inference.convert(
            input_path=input_path,
            output_path=output_path,
            f0_up_key=f0_up_key,
            f0_method=f0_method,
            index_path=index_path,
            index_rate=index_rate,
            filter_radius=filter_radius,
            rms_mix_rate=rms_mix_rate,
            protect=protect,
            segment_callback=segment_callback,
        )

        if success:
            if os.path.exists(output_path):
                cleanup_parts(task_id)
                update_task(
                    task_id,
                    status='done',
                    stage=STAGE_DONE,
                    progress=100,
                    message='转换完成',
                    output_file=output_filename,
                    download_url=f'/api/download/{output_filename}',
                    finished_at=datetime.now().isoformat(timespec='seconds'),
                )
                logger.info(f"转换完成: task_id={task_id}, output={output_filename}")
                record_task_history(get_task(task_id))
            else:
                # convert 返回成功但最终文件缺失：尝试用分片合并兜底
                partial = recover_parts_for_task(task_id)
                if partial:
                    update_task(
                        task_id,
                        status='partial',
                        stage=STAGE_PARTIAL,
                        progress=90,
                        message='最终文件异常，已用分片合并出部分结果',
                        output_file=partial,
                        output_path=os.path.join(app.config['OUTPUT_FOLDER'], partial),
                        download_url=f'/api/download/{partial}',
                        finished_at=datetime.now().isoformat(timespec='seconds'),
                    )
                else:
                    raise RuntimeError("转换完成但输出文件缺失且无可用分片")
                record_task_history(get_task(task_id))
        else:
            # 转换失败：尝试抢救已落盘分片
            partial = recover_parts_for_task(task_id)
            if partial:
                update_task(
                    task_id,
                    status='partial',
                    stage=STAGE_PARTIAL,
                    progress=90,
                    message='转换失败，已保留已完成的部分音频',
                    error='转换过程出错，已抢救已完成部分',
                    output_file=partial,
                    output_path=os.path.join(app.config['OUTPUT_FOLDER'], partial),
                    download_url=f'/api/download/{partial}',
                    finished_at=datetime.now().isoformat(timespec='seconds'),
                )
            else:
                update_task(
                    task_id,
                    status='failed',
                    stage=STAGE_FAILED,
                    error='转换失败',
                    finished_at=datetime.now().isoformat(timespec='seconds'),
                )
    except Exception as e:
        logger.error(f"转换任务异常: task_id={task_id}, {str(e)}")
        traceback.print_exc()
        # 完整 traceback 存进任务，界面上「导出报告」能原样带出去。
        # 只给 str(e) 往往是一句 "CUDA out of memory" 或 KeyError 的裸键名，
        # 没有栈帧根本判断不出是哪一步炸的。
        tb = traceback.format_exc()
        _record_error(task_id, e, tb)
        partial = recover_parts_for_task(task_id)
        if partial:
            update_task(
                task_id,
                status='partial',
                stage=STAGE_PARTIAL,
                progress=90,
                message='转换异常，已保留已完成的部分音频',
                error=_brief_error(e),
                output_file=partial,
                output_path=os.path.join(app.config['OUTPUT_FOLDER'], partial),
                download_url=f'/api/download/{partial}',
                finished_at=datetime.now().isoformat(timespec='seconds'),
            )
        else:
            update_task(
                task_id,
                status='failed',
                stage=STAGE_FAILED,
                error=_brief_error(e),
                finished_at=datetime.now().isoformat(timespec='seconds'),
            )
    finally:
        final = get_task(task_id)
        if final and final.get('status') in ('done', 'partial', 'failed'):
            # 先写历史（历史里要留 input_name，用户才认得出用了哪段音频），
            # 再按开关删输入副本；历史里的 input_path 随即指向已删文件，
            # 后续 purge_file 找不到文件也不会误报残留。
            record_task_history(final)
            if final.get('status') in ('done', 'partial') and final.get('auto_delete_input'):
                ok, size, _left = purge_file(input_path, app.config['UPLOAD_FOLDER'])
                if ok:
                    logger.info(f"已自动删除输入副本 {os.path.basename(input_path)}，释放 {size} 字节")


@app.route('/api/task/<task_id>', methods=['GET'])
def get_task_status(task_id):
    """轮询任务状态：阶段、进度、结果、错误"""
    task = get_task(task_id)
    if task is None:
        return jsonify({
            'success': False,
            'error': '任务不存在'
        }), 404
    return jsonify({
        'success': True,
        'task': task
    })


@app.route('/api/history', methods=['GET'])
def history_list():
    items = read_history()
    # 仅向前端暴露公开文件名字段，内部路径不暴露。
    return jsonify({'success': True, 'history': items, 'limit': HISTORY_LIMIT})


@app.route('/api/history/<task_id>', methods=['DELETE'])
def history_delete(task_id):
    if not re.match(r'^[0-9a-f]{32}$', task_id):
        return jsonify({'success': False, 'error': '无效的历史记录'}), 400
    with TASKS_LOCK:
        running = any(t.get('id') == task_id and t.get('status') in ('pending', 'running')
                      for t in TASKS.values())
    if running:
        return jsonify({'success': False, 'error': '任务正在运行，不能删除'}), 409
    items = read_history()
    item = next((x for x in items if x.get('id') == task_id), None)
    if item is None:
        return jsonify({'success': False, 'error': '历史记录不存在'}), 404
    deleted, freed, stuck = [], 0, []
    for label, key, name_key, folder in (
            ('output', 'output_path', 'output_file', app.config['OUTPUT_FOLDER']),
            ('input', 'input_path', 'input_name', app.config['UPLOAD_FOLDER'])):
        ok, size, left = purge_file(item.get(key), folder, item.get(name_key))
        if ok:
            deleted.append(label)
            freed += size
        elif left:
            stuck.append(left)
    if stuck:
        # 文件仍在磁盘上，就不能把记录删掉 —— 否则用户再也找不到它，空间却一直占着
        return jsonify({'success': False,
                        'error': '文件删除失败，仍占用磁盘：' + '、'.join(os.path.basename(x) for x in stuck),
                        'freed': freed, 'stuck': stuck}), 500
    write_history([x for x in items if x.get('id') != task_id])
    return jsonify({'success': True, 'deleted': deleted, 'freed': freed})


@app.route('/api/storage/orphans', methods=['GET', 'DELETE'])
def storage_orphans():
    """列出/清理"孤儿"成品：不在历史记录里、也不属于运行中任务的输出文件。

    用户删光历史后仍看到"作品 N 个"，就是这些文件 —— 早期版本写历史时
    漏了 output_path，删记录时删不到真实文件，于是文件留在磁盘上无人认领。
    """
    items = read_history()
    keep = set()
    for it in items:
        for key in ('output_path', 'input_path'):
            v = it.get(key)
            if v:
                keep.add(os.path.abspath(v))
        # 老记录只有文件名，按名字保留
        for key in ('output_file', 'input_name'):
            v = it.get(key)
            if v:
                keep.add(os.path.basename(v))
    with TASKS_LOCK:
        for t in TASKS.values():
            if t.get('status') in ('pending', 'running'):
                for key in ('output_path', 'input_path'):
                    v = t.get(key)
                    if v:
                        keep.add(os.path.abspath(v))
                for key in ('output_file', 'output_filename'):
                    v = t.get(key)
                    if v:
                        keep.add(os.path.basename(v))

    def is_orphan(base, name):
        if name.startswith('.'):
            return False
        full = os.path.abspath(os.path.join(base, name))
        return full not in keep and name not in keep

    folder = app.config['OUTPUT_FOLDER']
    found = []
    try:
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            if not os.path.isfile(path):
                continue
            if not is_orphan(folder, name):
                continue
            found.append({'name': name, 'bytes': os.path.getsize(path)})
    except OSError:
        pass

    if request.method == 'GET':
        return jsonify({'success': True, 'orphans': found,
                        'bytes': sum(x['bytes'] for x in found)})

    deleted, freed, stuck = [], 0, []
    for entry in found:
        ok, size, left = purge_file(os.path.join(folder, entry['name']), folder)
        if ok:
            deleted.append(entry['name'])
            freed += size
        elif left:
            stuck.append(entry['name'])
    if stuck:
        return jsonify({'success': False,
                        'error': '部分文件删除失败：' + '、'.join(stuck),
                        'deleted': deleted, 'freed': freed, 'stuck': stuck}), 500
    logger.info(f"清理孤儿成品: {len(deleted)} 个, 释放 {freed} 字节")
    return jsonify({'success': True, 'deleted': deleted, 'freed': freed})


@app.route('/api/audio-files', methods=['GET', 'DELETE'])
def audio_files():
    """列出或清理原始音频；运行中任务的文件受保护。"""
    with TASKS_LOCK:
        busy = {t.get('input_path') for t in TASKS.values()
                if t.get('status') in ('pending', 'running')}
    if request.method == 'GET':
        files = []
        for name in os.listdir(app.config['UPLOAD_FOLDER']):
            path = os.path.join(app.config['UPLOAD_FOLDER'], name)
            if not os.path.isfile(path):
                continue
            # 只列真正的音频：模型/索引上传时会临时经过 uploads/ 目录，
            # 不过滤就会把 .pth/.index 也当成"已导入音频"显示出来。
            if not allowed_file(name):
                continue
            files.append({'name': name, 'size': os.path.getsize(path),
                          'modified': datetime.fromtimestamp(os.path.getmtime(path)).isoformat(timespec='seconds'),
                          'busy': path in busy})
        files.sort(key=lambda x: x['modified'], reverse=True)
        return jsonify({'success': True, 'files': files})
    if request.is_json:
        name = request.json.get('name')
    else:
        name = None
    targets = ([name] if name else os.listdir(app.config['UPLOAD_FOLDER']))
    deleted, skipped, stuck = [], [], []
    freed = 0
    for filename in targets:
        path = os.path.abspath(os.path.join(app.config['UPLOAD_FOLDER'], str(filename)))
        try:
            if os.path.commonpath([os.path.abspath(app.config['UPLOAD_FOLDER']), path]) != os.path.abspath(app.config['UPLOAD_FOLDER']):
                continue
        except ValueError:
            continue
        if path in busy:
            skipped.append(os.path.basename(path))
            continue
        if os.path.isfile(path) and allowed_file(os.path.basename(path)):
            ok, size, left = purge_file(path, app.config['UPLOAD_FOLDER'])
            if ok:
                deleted.append(os.path.basename(path))
                freed += size
            elif left:
                stuck.append(os.path.basename(path))
    if stuck:
        return jsonify({'success': False,
                        'error': '文件删除失败，仍占用磁盘：' + '、'.join(stuck),
                        'deleted': deleted, 'skipped': skipped,
                        'freed': freed, 'stuck': stuck}), 500
    return jsonify({'success': True, 'deleted': deleted, 'skipped': skipped, 'freed': freed})


def _dir_usage(folder):
    """递归统计目录占用，返回 (音频字节, 音频个数, 其它字节, 其它个数)。

    必须递归：outputs/.parts 下还留着未合并的分片，只扫一层会漏算，
    用户看到的"删完了还占空间"往往就出在这里。
    """
    audio_size = audio_count = other_size = other_count = 0
    try:
        for base, _dirs, files in os.walk(folder):
            for name in files:
                path = os.path.join(base, name)
                try:
                    size = os.path.getsize(path)
                except OSError:
                    continue
                if name.startswith('.') or name.endswith('.part'):
                    other_size += size
                    other_count += 1
                elif allowed_file(name):
                    audio_size += size
                    audio_count += 1
                else:
                    other_size += size
                    other_count += 1
    except OSError:
        pass
    return audio_size, audio_count, other_size, other_count


@app.route('/api/storage', methods=['GET'])
def storage_usage():
    """报告各目录的真实磁盘占用，供界面显示"到底占了多少"。"""
    out = {}
    total = 0
    for label, folder in (('uploads', app.config['UPLOAD_FOLDER']),
                          ('outputs', app.config['OUTPUT_FOLDER'])):
        audio_size, audio_count, other_size, other_count = _dir_usage(folder)
        out[label] = {
            'bytes': audio_size + other_size,
            'count': audio_count,
            'audio_bytes': audio_size,
            'audio_count': audio_count,
            'temp_bytes': other_size,
            'temp_count': other_count,
        }
        total += audio_size + other_size
    out['total'] = total
    # 作品数量以历史记录条数为准：outputs 里的文件数会把残留分片、孤儿成品也算进去
    out['history_count'] = len(read_history())
    return jsonify({'success': True, 'usage': out})


@app.route('/api/download/<filename>')
def download_file(filename):
    """下载转换后的音频"""
    try:
        # 防止路径遍历攻击
        if '..' in filename or '/' in filename or '\\' in filename:
            return jsonify({
                'success': False,
                'error': '无效的文件名'
            }), 400

        # 验证文件名格式（只允许字母数字、下划线、连字符和点）
        if not re.match(r'^[\w\-\.]+$', filename):
            return jsonify({
                'success': False,
                'error': '无效的文件名'
            }), 400

        filepath = os.path.join(app.config['OUTPUT_FOLDER'], filename)
        # 确保文件在输出目录内
        if not os.path.abspath(filepath).startswith(os.path.abspath(app.config['OUTPUT_FOLDER'])):
            return jsonify({
                'success': False,
                'error': '无效的文件路径'
            }), 400

        if not os.path.exists(filepath):
            return jsonify({
                'success': False,
                'error': '文件不存在'
            }), 404

        # 不用 send_file：它走 werkzeug 的 sendfile 系统调用，
        # 在 proot 里该调用会被半途截断，客户端收到 "unexpected end of stream"。
        # 改成手动分块读取并显式给出 Content-Length，行为在 proot 下稳定。
        size = os.path.getsize(filepath)

        def _iter_file(path, chunk=64 * 1024):
            with open(path, 'rb') as fh:
                while True:
                    block = fh.read(chunk)
                    if not block:
                        break
                    yield block

        resp = Response(_iter_file(filepath), mimetype='audio/wav')
        resp.headers['Content-Length'] = str(size)
        resp.headers['Content-Disposition'] = f'attachment; filename="{filename}"'
        resp.headers['Accept-Ranges'] = 'none'
        resp.headers['Cache-Control'] = 'no-store'
        return resp

    except Exception as e:
        logger.error(f"下载失败: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/status')
def get_status():
    """获取服务器状态"""
    return jsonify({
        'success': True,
        'status': 'running',
        'device': inference.device,
        'model_loaded': inference.net_g is not None,
        'models_count': len(inference.list_models()),
        'running_inputs': [os.path.basename(t['input_path']) for t in TASKS.values()
                           if t.get('status') in ('pending', 'running') and t.get('input_path')],
        'running_outputs': [os.path.basename(t['output_path']) for t in TASKS.values()
                            if t.get('status') in ('pending', 'running') and t.get('output_path')],
    })


def _torch_threads():
    """当前 PyTorch 实际使用的线程数（诊断用）。

    和 OMP_NUM_THREADS 可能不一致：pipeline 的降级重试会调
    torch.set_num_threads()，这里是真实生效值。
    """
    try:
        import torch
        return torch.get_num_threads()
    except Exception:
        return None


@app.route('/api/diagnostics', methods=['GET'])
def diagnostics():
    """给界面拼「诊断报告」用的原始素材。

    只返回结构化数据，拼接成文本由 App 侧做 —— 报告要带上 Android 版本、
    设备型号、安装阶段这些 App 才知道的东西，后端拼不进去。
    """
    # 最近一次失败任务，报告里最需要的就是它
    recent_error = None
    with TASKS_LOCK:
        failed = [t for t in TASKS.values() if t.get('status') in ('failed', 'partial')]
    if failed:
        latest = max(failed, key=lambda t: t.get('created_at') or '')
        recent_error = {
            'task_id': latest.get('id'),
            'status': latest.get('status'),
            'error': latest.get('error'),
            'error_type': latest.get('error_type'),
            'error_trace': latest.get('error_trace'),
            'params': latest.get('params'),
            'created_at': latest.get('created_at'),
        }
    elif os.path.isfile(HISTORY_FILE):
        # 内存里没有了（重启过），退到历史里找
        for item in read_history():
            if item.get('status') in ('failed', 'partial') and item.get('error_trace'):
                recent_error = {
                    'task_id': item.get('id'),
                    'status': item.get('status'),
                    'error': item.get('error'),
                    'error_type': item.get('error_type'),
                    'error_trace': item.get('error_trace'),
                    'params': item.get('params'),
                    'created_at': item.get('created_at'),
                }
                break

    env = {
        'python': sys.version.split()[0],
        'models': str(inference.models_dir),
        'device': str(inference.device),
        'model_loaded': inference.net_g is not None,
        'hubert_loaded': inference.hubert_model is not None,
        'onnx': bool(getattr(inference, 'use_onnx', False)),
        'models_count': len(inference.list_models()),
        'f0_methods': ['harvest', 'pm', 'crepe', 'rmvpe'],
        'threads': os.environ.get('OMP_NUM_THREADS', ''),
        'torch_threads': _torch_threads(),
    }

    # 依赖是否齐全：缺哪个模块是最常见的失败原因
    modules = {}
    for name in ('torch', 'torchaudio', 'numpy', 'scipy', 'librosa', 'soundfile',
                 'fairseq', 'faiss', 'pyworld', 'torchcrepe', 'onnxruntime', 'flask'):
        try:
            mod = __import__(name)
            modules[name] = getattr(mod, '__version__', 'ok')
        except Exception as exc:
            modules[name] = f'MISSING: {type(exc).__name__}'
    try:
        import parselmouth
        modules['parselmouth'] = getattr(parselmouth, '__version__', 'ok')
    except Exception:
        modules['parselmouth'] = 'not installed'

    return jsonify({
        'success': True,
        'env': env,
        'modules': modules,
        'recent_error': recent_error,
        'tasks': {
            'total': len(TASKS),
            'running': len([t for t in TASKS.values()
                            if t.get('status') in ('pending', 'running')]),
        },
    })


@app.errorhandler(413)
def too_large(e):
    """文件太大错误"""
    return jsonify({
        'success': False,
        'error': '文件太大，最大支持50MB'
    }), 413


@app.errorhandler(404)
def not_found(e):
    """404错误"""
    return jsonify({
        'success': False,
        'error': '资源不存在'
    }), 404


@app.errorhandler(500)
def internal_error(e):
    """500错误"""
    return jsonify({
        'success': False,
        'error': '服务器内部错误'
    }), 500


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="RVC Web服务器")
    parser.add_argument('--host', default='127.0.0.1', help='监听地址（默认仅本机，App 访问）')
    parser.add_argument('--port', type=int, default=18080, help='监听端口')
    parser.add_argument('--debug', action='store_true', help='调试模式')

    args = parser.parse_args()

    logger.info(f"启动RVC Web服务器: http://{args.host}:{args.port}")

    # 上次没跑完的任务先标成「后端中断」，前端轮询才不会一直拿到 404
    try:
        _recover_task_ledger()
    except Exception as exc:
        logger.error(f"任务账本恢复失败: {exc}")

    # 内存水位：proot 里 Python 被 OOM 杀掉时不会留任何 Python 层日志，
    # 先把进程可用的内存上限打出来，出问题时能立刻判断是不是撞了天花板。
    try:
        with open('/proc/meminfo', 'r', encoding='utf-8') as f:
            for line in f:
                if line.startswith(('MemTotal:', 'MemAvailable:', 'SwapTotal:')):
                    logger.info('内存 %s', line.strip())
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        logger.info('RLIMIT_AS soft=%s hard=%s', soft, hard)
    except Exception as exc:
        logger.warning('读取内存信息失败: %s', exc)

    # 不自动清理用户音频与作品：清理只能由用户在 App 内明确触发。
    # 原 24 小时清理与「历史 100 条」的产品语义冲突，取消。

    # 崩溃恢复：扫描上次遗留的孤儿分片目录，合并为可下载的部分结果
    try:
        for task_dir in os.listdir(PARTS_DIR):
            parts_dir = os.path.join(PARTS_DIR, task_dir)
            if not os.path.isdir(parts_dir):
                continue
            seg_files = [f for f in os.listdir(parts_dir) if re.match(r'^seg_\d+\.wav$', f)]
            if not seg_files:
                continue
            partial_name = f"partial_{task_dir}.wav"
            partial_path = os.path.join(app.config['OUTPUT_FOLDER'], partial_name)
            if merge_segments(parts_dir, partial_path):
                logger.warning(f"崩溃恢复: 已合并上次遗留分片 -> {partial_name}（task_id={task_dir}）")
                record_task_history({
                    'id': task_dir, 'created_at': datetime.now().isoformat(timespec='seconds'),
                    'finished_at': datetime.now().isoformat(timespec='seconds'),
                    'model_path': '', 'input_path': '', 'params': {}, 'status': 'partial',
                    'output_file': partial_name, 'output_path': partial_path,
                })
                for f in os.listdir(parts_dir):
                    try:
                        os.remove(os.path.join(parts_dir, f))
                    except OSError:
                        pass
                try:
                    os.rmdir(parts_dir)
                except OSError:
                    pass
    except Exception as e:
        logger.error(f"崩溃恢复扫描失败: {str(e)}")

    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
