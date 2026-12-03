"""桌面程序及同一 EXE 的离线验收入口。"""
import sys
from pathlib import Path

if not getattr(sys,"frozen",False):
    sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))


def _try_handle_shadow_manager_probe():
    """在导入 PySide6/Qt 前使用标准库处理 THE SHADOW Manager 无界面探针。"""
    args = sys.argv[1:]
    is_version = "--shadow-version" in args
    is_self_test = "--shadow-self-test" in args
    if not is_version and not is_self_test:
        return None

    import json
    import os
    import re

    def _read_version():
        try:
            import shadowvox
            v = getattr(shadowvox, "__version__", None)
            if v:
                return str(v)
        except Exception:
            pass
        candidates = [Path(__file__).resolve().parent / "src" / "shadowvox" / "__init__.py"]
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.insert(0, Path(meipass) / "shadowvox" / "__init__.py")
        for cand in candidates:
            if cand.is_file():
                m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', cand.read_text(encoding="utf-8"))
                if m:
                    return m.group(1)
        return "0.0.0"

    version = _read_version()
    checks = []
    frozen = bool(getattr(sys, "frozen", False))
    base_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))

    if is_self_test:
        checks.append({
            "id": "entry",
            "ok": True,
            "detail": f"ShadowVox {version} ({'frozen' if frozen else 'source'})",
        })
        if frozen:
            required = [
                ("models", base_dir / "models" / "fcpe.onnx"),
                ("ui", base_dir / "shadowvox" / "ui"),
                ("ffmpeg", base_dir / "bin" / "ffmpeg.exe"),
                ("signalsmith", base_dir / "bin" / "shadowvox-signalsmith.exe"),
                ("denoise", base_dir / "bin" / "shadowvox-denoise.exe"),
            ]
            for cid, target in required:
                ok = target.exists()
                checks.append({
                    "id": cid,
                    "ok": ok,
                    "detail": str(target.name) if ok else f"missing: {target.name}",
                })
        else:
            ui_dir = Path(__file__).resolve().parent / "src" / "shadowvox" / "ui"
            checks.append({
                "id": "ui",
                "ok": ui_dir.is_dir(),
                "detail": "source ui assets present" if ui_dir.is_dir() else "missing src/shadowvox/ui",
            })
    else:
        checks.append({"id": "version", "ok": True, "detail": version})

    all_ok = all(bool(c.get("ok")) for c in checks)
    payload = {
        "schemaVersion": 1,
        "productId": "shadowvox",
        "version": version,
        "ok": all_ok,
        "checks": checks,
    }
    text = json.dumps(payload, ensure_ascii=False)
    report_file = os.environ.get("SHADOW_PROBE_REPORT_FILE")
    if report_file:
        try:
            rf = Path(report_file)
            rf.parent.mkdir(parents=True, exist_ok=True)
            rf.write_text(text, encoding="utf-8")
        except Exception:
            pass
    try:
        sys.stdout.write(text + "\n")
        sys.stdout.flush()
    except Exception:
        pass
    return 0 if all_ok else 1


def main():
    if sys.argv[1:2] == ['--cli']:
        from shadowvox.cli import main as cli_main
        return cli_main(sys.argv[2:] or ['--help'])
    probe_rc = _try_handle_shadow_manager_probe()
    if probe_rc is not None:
        return probe_rc
    if len(sys.argv)==3 and sys.argv[1] in ('--density-worker','--master-worker','--effect-worker'):
        from shadowvox.vst_worker import serve
        if sys.argv[1] == '--density-worker':
            from shadowvox.density import densify as render
        elif sys.argv[1] == '--master-worker':
            from shadowvox.mastering import finalize as render
        else:
            from shadowvox.vst_host import render_effect as render
        return serve(Path(sys.argv[2]), render)
    # 冷启动离线验收：拒绝 Python 层外部连接；正常运行不启用该钩子。
    import os
    if os.environ.get('SHADOWVOX_OFFLINE_TEST') == '1':
        import socket
        original_connect = socket.socket.connect
        original_connect_ex = socket.socket.connect_ex
        def local_only(address):
            return isinstance(address, tuple) and (address[0] in ('localhost','::1') or str(address[0]).startswith('127.'))
        def connect(sock,address):
            if not local_only(address): raise RuntimeError('离线验收禁止外部连接')
            return original_connect(sock,address)
        def connect_ex(sock,address):
            if not local_only(address): raise RuntimeError('离线验收禁止外部连接')
            return original_connect_ex(sock,address)
        socket.socket.connect = connect
        socket.socket.connect_ex = connect_ex
    if len(sys.argv)==5 and sys.argv[1]=="--plugin-editor":
        try:
            from shadowvox.vst_host import open_editor
            open_editor(sys.argv[2],sys.argv[3])
        except Exception:
            import traceback
            Path(sys.argv[4]).write_text(traceback.format_exc(),encoding="utf-8")
            return 1
        return 0
    if len(sys.argv)>2 and sys.argv[1]=="--process":
        import json
        from shadowvox.jobs import DESKTOP_RENDERER
        from shadowvox.pipeline import run,Options
        request=json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
        log_path=Path(request['output']).with_suffix('.log')
        log_path.parent.mkdir(parents=True,exist_ok=True)
        with log_path.open('w',encoding='utf-8') as handle:
            def log(message):
                handle.write(message+'\n');handle.flush()
            try:
                run(request['dry'],request['song'],request['output'],work_dir=request.get('work'),
                    opts=Options(strength=request.get('strength',.75),pitch_mode='register',max_shift_cents=450,
                                 mix_effects=request.get('mix_effects',True),renderer=DESKTOP_RENDERER,rhythm_mode='full',
                                 master_density=request.get('master_density'),
                                 fixed_master=request.get('fixed_master',False),
                                 dry_has_backing=request.get('dry_has_backing',False),
                                 mute_reference_gaps=request.get('mute_reference_gaps',False),
                                 reuse_stems=request.get('reuse_stems',True)),log=log)
            except Exception:
                import traceback
                log(traceback.format_exc());return 1
        return 0
    from shadowvox.gui import main as gui_main
    return gui_main(sys.argv[2] if len(sys.argv)>2 and sys.argv[1]=='--gui-check' else None)


if __name__=='__main__':
    raise SystemExit(main())
