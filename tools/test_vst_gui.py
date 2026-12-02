"""验证 VST3 管理、原生编辑器与已保存插件状态的音频渲染。"""
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QApplication, QFileDialog
from PySide6.QtTest import QTest
from shadowvox import config
from shadowvox.gui_bridge import Bridge
from shadowvox.jobs import DEFAULT_PARAMS
from shadowvox.vst_host import apply_effect, EffectError


def plugin_windows(pid):
    if not pid:
        return []
    found = []
    user32 = ctypes.windll.user32
    kernel = ctypes.windll.kernel32
    class ProcessEntry(ctypes.Structure):
        _fields_ = [("size",wintypes.DWORD),("usage",wintypes.DWORD),("pid",wintypes.DWORD),
                    ("heap",ctypes.c_size_t),("module",wintypes.DWORD),("threads",wintypes.DWORD),
                    ("parent",wintypes.DWORD),("priority",ctypes.c_long),("flags",wintypes.DWORD),
                    ("name",wintypes.WCHAR*260)]
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    snapshot = kernel.CreateToolhelp32Snapshot(2,0)
    entry = ProcessEntry(); entry.size = ctypes.sizeof(entry)
    parents = {}
    more = kernel.Process32FirstW(snapshot,ctypes.byref(entry))
    while more:
        parents[entry.pid] = entry.parent
        more = kernel.Process32NextW(snapshot,ctypes.byref(entry))
    kernel.CloseHandle(snapshot)
    descendants = {pid}
    while True:
        extended = descendants | {child for child,parent in parents.items() if parent in descendants}
        if extended == descendants:
            break
        descendants = extended
    callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool,ctypes.c_void_p,ctypes.c_void_p)
    @callback_type
    def callback(hwnd, _):
        owner = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(hwnd,ctypes.byref(owner))
        if owner.value in descendants and user32.IsWindowVisible(hwnd):
            title = ctypes.create_unicode_buffer(512)
            user32.GetWindowTextW(hwnd,title,len(title))
            cls = ctypes.create_unicode_buffer(256)
            user32.GetClassNameW(hwnd,cls,len(cls))
            rect = wintypes.RECT()
            user32.GetWindowRect(hwnd,ctypes.byref(rect))
            width, height = rect.right-rect.left, rect.bottom-rect.top
            if width > 100 and height > 100 and not cls.value.startswith("UAC"):
                found.append((hwnd,title.value,cls.value,width,height))
        return True
    user32.EnumWindows(callback,0)
    return found


def run():
    app = QApplication([])
    plugin = Path(r"C:\Program Files\Common Files\VST3\iZotope\RX 11 De-clip.vst3")
    with tempfile.TemporaryDirectory() as folder, patch.object(config,"DATA_ROOT",Path(folder)):
        bridge = Bridge(); status = []
        bridge.vstStatus.connect(lambda text: status.append(json.loads(text)))
        assert json.loads(bridge.vstList()) == []
        with patch.object(QFileDialog,"getExistingDirectory",return_value=str(plugin)):
            bridge.vstAdd("folder"); listed = json.loads(bridge.vstAdd("folder"))
        assert len(listed) == 1 and listed[0]["name"] == plugin.stem, listed
        with patch.object(QFileDialog,"getOpenFileName",return_value=(folder,"")):
            bridge.vstAdd("file")
        assert "VST3" in status[-1]["text"] and len(json.loads(bridge.vstList())) == 1
        if plugin.exists():
            assert bridge.vstAssign('declip', listed[0]['path'])
            assert bridge.render_options(DEFAULT_PARAMS).vst_effects is None
            assignments = bridge.plugin_index().with_name('assignments.json')
            assignments.write_text(json.dumps({'declip': listed[0]['path']}), encoding='utf-8')
            assert json.loads(bridge.vstAssignments())['declip']['enabled']
            initial_effect = bridge.render_options(DEFAULT_PARAMS).vst_effects['declip']
            key = hashlib.sha256(os.path.normcase(str(plugin.resolve())).encode("utf-8")).hexdigest()[:20]
            parameters = Path(folder)/"settings/vst3"/(key+".params.json")
            parameters.write_text(json.dumps({"clipping_threshold":.4}),encoding="utf-8")
            if len(sys.argv)>1:
                executable = str(Path(sys.argv[1]).resolve())
                with patch.object(sys,"frozen",True,create=True), patch.object(sys,"executable",executable):
                    bridge.vstOpen(0)
            else:
                bridge.vstOpen(0)
            process = bridge.plugin_process
            assert status[-1]["busy"]
            deadline = time.monotonic()+30
            handles = []
            while time.monotonic()<deadline and not handles:
                QTest.qWait(100)
                if process.state()==QProcess.NotRunning:
                    raise AssertionError(status[-1]["text"])
                handles = plugin_windows(process.processId())
            assert handles,"插件界面未显示"
            print("插件进程窗口：",[(x[1],x[2],x[3],x[4]) for x in handles],flush=True)
            assert "先关闭" in bridge.can_close()
            QTest.qWait(800)
            close = ctypes.windll.user32.PostMessageW
            close.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
            deadline = time.monotonic()+30
            while process.state()!=QProcess.NotRunning and time.monotonic()<deadline:
                for handle in plugin_windows(process.processId()):
                    close(handle[0], 0x0112, 0xF060, 0)  # WM_SYSCOMMAND, SC_CLOSE
                QTest.qWait(500)
            if process.state()!=QProcess.NotRunning:
                process.kill()
                process.waitForFinished(5000)
                raise AssertionError('插件进程未响应关闭命令')
            QTest.qWait(100)
            assert process.exitCode()==0,status[-1]["text"]
            assert "已保存" in status[-1]["text"],status[-1]["text"]
            state = next((Path(folder)/"settings/vst3").glob("*.state"))
            assert state.stat().st_size>0
            saved = json.loads(parameters.read_text(encoding="utf-8"))
            assert abs(saved['clipping_threshold']-.4)<.002,saved['clipping_threshold']
            print("VST3 窗口打开并关闭，状态与参数已恢复并保存：",state.stat().st_size,"bytes")
            effect = bridge.render_options(DEFAULT_PARAMS).vst_effects['declip']
            assert initial_effect['revision'] != effect['revision']
            if len(sys.argv) == 1:
                sr = 44100
                source = np.clip(1.3*np.sin(np.arange(sr)*2*np.pi*440/sr), -.85, .85).astype(np.float32)
                fixed, stats = apply_effect('declip', source, sr, effect)
                assert fixed.shape == source.shape and np.isfinite(fixed).all()
                assert np.max(np.abs(fixed-source)) > .01 and stats['name'] == 'RX 11 De-clip'
                try:
                    apply_effect('declip', source, sr, dict(effect, path=str(Path(folder)/'missing.vst3')))
                except EffectError as exc:
                    assert '削波修复 · missing' in str(exc), exc
                else:
                    raise AssertionError('缺失插件应明确报错')
                print('RX 11 De-clip 已按保存的阈值处理真实采样，缺失插件有明确错误。')
            assert bridge.vstToggle('declip', False) and bridge.render_options(DEFAULT_PARAMS).vst_effects is None
            assert json.loads(bridge.vstAssignments())['declip'] == {'path': listed[0]['path'], 'enabled': False}
            assert bridge.vstToggle('declip', True) and bridge.render_options(DEFAULT_PARAMS).vst_effects['declip'] == effect
        else:
            print("本机 RX 11 De-clip 不存在，跳过真实插件窗口检查")
        assert bridge.can_close() == ""
        bridge.shutdown()


if __name__=="__main__":
    run()
