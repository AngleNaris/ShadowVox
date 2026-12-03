"""JSON Lines interface to the same workbench controller used by QWebChannel."""
import argparse
import json
import math
from queue import Queue, Empty
import sys
from threading import Thread
from time import monotonic, sleep

HELP = """Send one object per stdin line. Each request may carry id and uses op with args (array).
status; input(kind,path); process(params including output); wait(timeoutSeconds); cancel;
compare(beforeWav,afterWav); draft(params); live(bool); version(number); track(0|1|2);
seek(seconds); play; pause; volume(0..1); equal(bool); delta(bool);
vst-assign(stage,registeredPathOrEmpty); vst-toggle(stage,bool); cache-info.
wait pumps the desktop event loop while jobs settle. Read status for progress, reports and errors.
EOF closes this session and requests cancellation of outstanding work."""
def main(argv):
    argparse.ArgumentParser(prog='shadowvox workbench',description=HELP).parse_args(argv)
    from PySide6.QtWidgets import QApplication
    from .gui_bridge import Bridge
    from .jobs import DEFAULT_PARAMS
    from .preview import prepare
    app = QApplication.instance() or QApplication(['shadowvox-workbench'])
    bridge = Bridge()
    inbox = Queue(maxsize=16)
    end = object()
    def reader():
        try:
            for line in sys.stdin:
                if line.strip():
                    inbox.put(line)
        finally:
            inbox.put(end)
    Thread(target=reader, daemon=True).start()
    latest = {}
    for name in ('failed','finished','draftState','versionLoaded'):
        getattr(bridge,name).connect(lambda value, name=name: latest.update({name:json.loads(value)}))
    bridge.stage.connect(lambda index, fraction, title: latest.update(stage=dict(index=index, fraction=fraction, title=title)))
    def status():
        bridge.tick()
        return dict(busy=bridge.busy(), inputs=dict(bridge.inputs), current=bridge.current,
                    player=bridge.last_state, versions=list(bridge.versions), events=dict(latest))
    def wait(seconds):
        if not 0 <= seconds <= 86400:
            raise ValueError('Expected 0..86400 seconds')
        until = monotonic()+seconds
        while bridge.busy() or bridge.draft_timer.isActive() or any(job and job.isRunning() for job in (bridge.draft_worker,bridge.loader)):
            app.processEvents()
            if monotonic() >= until:
                raise ValueError('Timed out waiting for workbench')
            sleep(.01)
        app.processEvents()
        if 'failed' in latest:
            raise ValueError(latest['failed'].get('message','Processing failed'))
        return status()
    def compare(before, after):
        tracks, sr, stats = prepare(before,after)
        bridge.load_tracks(0, tracks, sr, stats['gains_db'], select=2)
        return status()
    def process(params):
        if 'output' not in params: raise ValueError('Set output directory')
        latest.pop('failed',None); latest.pop('finished',None)
        return bridge.process({**DEFAULT_PARAMS,**params})
    def playing(enabled):
        if enabled and not bridge.player.tracks: raise ValueError('Load a comparison or process audio first')
        if enabled != bridge.player.playing: bridge.toggle()
        if enabled != bridge.player.playing: raise ValueError('Playback unavailable')
        return status()
    commands = {
        'status':(status,()), 'input':(bridge.setInput,(str,str)), 'process':(process,(dict,)),
        'wait':(wait,(float,)), 'cancel':(bridge.cancel,()), 'compare':(compare,(str,str)),
        'draft':(lambda p: bridge.draft({**DEFAULT_PARAMS,**p}),(dict,)),
        'live':(bridge.setLivePreview,(bool,)), 'version':(bridge.selectVersion,(int,)),
        'track':(bridge.select,(int,)), 'seek':(bridge.seek,(float,)),
        'play':(lambda:playing(True),()), 'pause':(lambda:playing(False),()),
        'volume':(bridge.setVolume,(float,)), 'equal':(bridge.setEqualLoudness,(bool,)),
        'delta':(bridge.setDelta,(bool,)), 'vst-assign':(bridge.vstAssign,(str,str)),
        'vst-toggle':(bridge.vstToggle,(str,bool)), 'cache-info':(lambda:json.loads(bridge.cacheInfo()),()),
    }
    code = 0
    try:
        while True:
            app.processEvents()
            try: line = inbox.get(timeout=.015)
            except Empty: continue
            if line is end: break
            receipt = {'schemaVersion':1}
            try:
                request = json.loads(line)
                if not isinstance(request,dict): raise ValueError('Expected object')
                receipt['id'] = request.get('id')
                op = request.get('op')
                if op not in commands: raise ValueError('Unknown op')
                fn, types = commands[op]
                args = request.get('args',[])
                if not isinstance(args,list) or len(args)!=len(types): raise ValueError('Wrong argument count')
                for value, kind in zip(args,types):
                    if kind is float and type(value) in (int,float) and math.isfinite(value): continue
                    if kind is float or type(value) is not kind: raise ValueError('Invalid argument type')
                if op=='track' and args[0] not in (0,1,2): raise ValueError('Expected track 0..2')
                if op=='volume' and not 0<=args[0]<=1: raise ValueError('Expected volume 0..1')
                if op=='version' and args[0] not in bridge.versions: raise ValueError('Unknown version')
                value = fn(*args)
                if value is False or (op=='input' and args[1] and not value): raise ValueError('Workbench rejected the operation')
                receipt.update(ok=True,data=value)
            except Exception as exc:
                code=1; receipt.update(ok=False,error={'message':str(exc)})
            print(json.dumps(receipt,ensure_ascii=False,allow_nan=False),flush=True)
    finally:
        bridge.cancel()
        while bridge.busy() or bridge.can_close():
            app.processEvents(); sleep(.02)
        bridge.shutdown()
    return code
