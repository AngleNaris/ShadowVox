"""Nine workbench preset slots shared between the desktop and CLI."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

from .config import DATA_ROOT


def checked(snapshot):
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get('params'), dict):
        raise ValueError('Expected a preset snapshot with params')
    for field in ('legacy','fineTuning','vocalEq','switches'):
        if field in snapshot and not isinstance(snapshot[field], dict):
            raise ValueError('Invalid ' + field)
    return json.dumps(snapshot, ensure_ascii=False, allow_nan=False)


def slots(op, slot=None, snapshot=None, legacy=None):
    folder = DATA_ROOT / 'settings'
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(folder / 'preset-slots.sqlite')) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS slots(slot INTEGER PRIMARY KEY CHECK(slot BETWEEN 1 AND 9), data TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS migrations(id TEXT PRIMARY KEY)')
        if legacy is not None and db.execute("INSERT OR IGNORE INTO migrations VALUES ('webview')").rowcount:
            for key, value in legacy.items():
                if str(key) in tuple(map(str,range(1,10))) and isinstance(value,dict) and isinstance(value.get('params'),dict):
                    db.execute('INSERT OR IGNORE INTO slots VALUES (?,?)',(int(key),checked(value)))
        if op == 'save':
            db.execute('INSERT INTO slots VALUES (?,?) ON CONFLICT(slot) DO UPDATE SET data=excluded.data',(slot,checked(snapshot)))
        elif op == 'delete':
            if not db.execute('DELETE FROM slots WHERE slot=?',(slot,)).rowcount:
                raise ValueError('Empty slot')
        elif op == 'get':
            row = db.execute('SELECT data FROM slots WHERE slot=?',(slot,)).fetchone()
            if row is None:
                raise ValueError('Empty slot')
            return json.loads(row[0])
        elif op != 'list':
            raise ValueError('Unknown preset operation')
        return {str(key):json.loads(text) for key,text in db.execute('SELECT slot,data FROM slots ORDER BY slot')}


def main(argv):
    parser = argparse.ArgumentParser(prog='shadowvox preset')
    commands = parser.add_subparsers(dest='op',required=True)
    commands.add_parser('list',help='Read the nine workbench slots')
    for op in ('get','save','delete'):
        action = commands.add_parser(op)
        action.add_argument('slot',type=int,choices=range(1,10))
        if op == 'save':
            action.add_argument('file',help='Preset JSON file, or - for stdin')
    args = parser.parse_args(argv)
    try:
        snapshot = None
        if args.op == 'save':
            text = sys.stdin.read() if args.file == '-' else Path(args.file).read_text(encoding='utf-8-sig')
            snapshot = json.loads(text)
        print(json.dumps({'ok':True,'schemaVersion':1,'data':slots(args.op,getattr(args,'slot',None),snapshot)},ensure_ascii=False))
        return 0
    except (TypeError,ValueError,OSError,sqlite3.Error) as exc:
        print(json.dumps({'ok':False,'schemaVersion':1,'error':str(exc)}),file=sys.stderr)
        return 1
