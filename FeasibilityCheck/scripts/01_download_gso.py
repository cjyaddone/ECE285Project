"""Download GSO objects from Gazebo Fuel (GoogleResearch) into data/gso/<name>/."""
import argparse
import io
import os
import sys
import zipfile

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pilot.common import GSO_DIR, load_objects

URL = 'https://fuel.gazebosim.org/1.0/GoogleResearch/models/{name}/1/{name}.zip'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--objects', nargs='*', help='subset by short name')
    ap.add_argument('--config', default=None, help='objects json (default configs/objects.json)')
    args = ap.parse_args()
    for o in load_objects(args.config, only=args.objects):
        dst = os.path.join(GSO_DIR, o['name'])
        if os.path.exists(os.path.join(dst, 'meshes', 'model.obj')):
            print('exists', o['short']); continue
        r = requests.get(URL.format(name=o['name']), timeout=300)
        r.raise_for_status()
        os.makedirs(dst, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            for m in z.namelist():  # guard against path traversal in downloaded archive
                p = os.path.abspath(os.path.join(dst, m))
                assert p.startswith(os.path.abspath(dst)), m
            z.extractall(dst)
        print('downloaded', o['short'], len(r.content) // 1024, 'KB')


if __name__ == '__main__':
    main()
