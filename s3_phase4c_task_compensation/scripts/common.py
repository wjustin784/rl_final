from pathlib import Path
import gzip
import json
import orjson

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results'
CFG = json.loads((ROOT/'configs/study.json').read_text())
H = CFG['horizon']
D = CFG['deadline']


def seeds(stage):
    first, n = CFG['seeds'][stage]
    return range(first,first+n)


def save(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(orjson.dumps(data, option=orjson.OPT_SERIALIZE_NUMPY), 2, mtime=0))
    tmp.replace(file)


def read(file):
    return orjson.loads(gzip.decompress(file.read_bytes()))


def conditions(stage):
    durations = {a: CFG['durations'] for a in 'AB'}
    if stage == 'validation':
        durations = {a:[d] for a,d in json.loads((OUT/'selection.json').read_text()).items()}
    yield 'C0', '', 0, 0
    for a in 'AB':
        yield a+'step', a, 0, CFG['step'][a]
        for d in durations[a]:
            yield a+str(d), a, d, 0
