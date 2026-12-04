"""Pack captured frames into Parquet files for the Hugging Face dataset.

    python scripts/hf_export.py --out <folder> [--sets tps-demo,godot-scene,hexgl,edelweiss]

Each row is one broken copy of a frame: the clean frame, the broken frame, a mask of the pixels that changed, the
glitch type and the draw call that was broken. Files land in <folder>/<set>/<split>-NNNNN.parquet. The images are
stored as the PNG files the capture wrote (masks are re-saved as 8-bit greyscale), so nothing is re-encoded lossily.
"""
import argparse
import io
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Which captures make up each set, and how their splits are named here.
# Vulkan sets: "test" is the last fifth of the play, which the model never saw.
# WebGL games: "validation" is the last fifth of the first play-through, "test" a second play-through.
SETS = {
    'tps-demo': {
        'engine': 'vulkan',
        'frames': 'models/tps-demo/frames/frames.jsonl',
        'parts': [('models/tps-demo/split/manifest.jsonl', {'train': 'train', 'val': 'test'})],
    },
    'godot-scene': {
        'engine': 'vulkan',
        'frames': 'models/godot-scene/frames/frames.jsonl',
        'parts': [('models/godot-scene/split/manifest.jsonl', {'train': 'train', 'val': 'test'})],
    },
    'hexgl': {
        'engine': 'webgl',
        'app': 'hexgl',
        'parts': [
            ('data/games-v2-split/manifest.jsonl', {'train': 'train', 'val': 'validation'}),
            ('data/games-test/manifest.jsonl', {'train': 'test', 'val': 'test'}),
        ],
    },
    'edelweiss': {
        'engine': 'webgl',
        'app': 'edelweiss',
        'parts': [
            ('data/games-v2-split/manifest.jsonl', {'train': 'train', 'val': 'validation'}),
            ('data/games-test/manifest.jsonl', {'train': 'test', 'val': 'test'}),
        ],
    },
}

IMAGE = {'_type': 'Image'}
FEATURES = {
    'id': {'dtype': 'string', '_type': 'Value'},
    'app': {'dtype': 'string', '_type': 'Value'},
    'engine': {'dtype': 'string', '_type': 'Value'},
    'moment': {'dtype': 'int32', '_type': 'Value'},
    'frame': {'dtype': 'int32', '_type': 'Value'},
    'glitch': {'dtype': 'string', '_type': 'Value'},
    'details': {'dtype': 'string', '_type': 'Value'},
    'changed_fraction': {'dtype': 'float32', '_type': 'Value'},
    'strong_fraction': {'dtype': 'float32', '_type': 'Value'},
    'mean_change': {'dtype': 'float32', '_type': 'Value'},
    'draw_index': {'dtype': 'int32', '_type': 'Value'},
    'draw_call': {'dtype': 'string', '_type': 'Value'},
    'draw_count': {'dtype': 'int64', '_type': 'Value'},
    'clean': IMAGE,
    'glitched': IMAGE,
    'mask': IMAGE,
}
IMAGE_TYPE = pa.struct([('bytes', pa.binary()), ('path', pa.string())])
SCHEMA = pa.schema([
    ('id', pa.string()), ('app', pa.string()), ('engine', pa.string()),
    ('moment', pa.int32()), ('frame', pa.int32()), ('glitch', pa.string()), ('details', pa.string()),
    ('changed_fraction', pa.float32()), ('strong_fraction', pa.float32()), ('mean_change', pa.float32()),
    ('draw_index', pa.int32()), ('draw_call', pa.string()), ('draw_count', pa.int64()),
    ('clean', IMAGE_TYPE), ('glitched', IMAGE_TYPE), ('mask', IMAGE_TYPE),
]).with_metadata({b'huggingface': json.dumps({'info': {'features': FEATURES}}).encode()})


def png(path):
    with open(path, 'rb') as f:
        return {'bytes': f.read(), 'path': os.path.basename(path)}


def mask_png(path):
    im = Image.open(path).convert('L')
    buf = io.BytesIO()
    im.save(buf, format='PNG', optimize=True)
    return {'bytes': buf.getvalue(), 'path': os.path.basename(path)}


def rows(name, spec):
    frames = {}
    if 'frames' in spec:
        for line in open(os.path.join(ROOT, spec['frames'])):
            f = json.loads(line)
            frames[f['moment']] = f['frame']
    for manifest, splits in spec['parts']:
        base = os.path.dirname(os.path.join(ROOT, manifest))
        for line in open(os.path.join(ROOT, manifest)):
            r = json.loads(line)
            if spec.get('app') and r['app'] != spec['app']:
                continue
            split = splits[r['split']]
            files = {k: os.path.normpath(os.path.join(base, v)) for k, v in r['files'].items()}
            draw = r.get('draw') or {}
            yield split, {
                'id': f"{name}-{split}-{r['seed']}",
                'app': r['app'],
                'engine': spec['engine'],
                'moment': r['moment'],
                'frame': frames.get(r['moment']),
                'glitch': r['glitch'],
                'details': json.dumps(r.get('info') or {}, sort_keys=True),
                'changed_fraction': r['fraction'],
                'strong_fraction': r['strong'],
                'mean_change': r['mean_change'],
                'draw_index': draw.get('index'),
                'draw_call': draw.get('call'),
                'draw_count': draw.get('count'),
                'clean': png(files['clean']),
                'glitched': png(files['glitched']),
                'mask': mask_png(files['mask']),
            }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--sets', default=','.join(SETS))
    ap.add_argument('--shard-mb', type=float, default=400)
    args = ap.parse_args()
    summary = {}
    for name in args.sets.split(','):
        by_split = {}
        for split, row in rows(name, SETS[name]):
            by_split.setdefault(split, []).append(row)
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
        for split, rs in by_split.items():
            rs.sort(key=lambda r: (r['moment'], r['id']))
            shard, size, n = [], 0, 0
            for i, r in enumerate(rs + [None]):
                if r is not None:
                    shard.append(r)
                    size += sum(len(r[k]['bytes']) for k in ('clean', 'glitched', 'mask'))
                if shard and (r is None or size > args.shard_mb * 1e6):
                    path = os.path.join(args.out, name, f'{split}-{n:05d}.parquet')
                    pq.write_table(pa.Table.from_pylist(shard, schema=SCHEMA), path, row_group_size=64)
                    shard, size, n = [], 0, n + 1
            summary.setdefault(name, {})[split] = len(rs)
        print(name, summary[name], flush=True)
    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)


if __name__ == '__main__':
    main()
