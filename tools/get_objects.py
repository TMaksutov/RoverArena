"""Download the household objects used in the long house (Poly Haven, CC0, 1k glTF, ~45 MB) to assets/objects/.

    python tools/get_objects.py          (then: python tools/convert_all.py)
"""
import json
import os
import posixpath
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from world_to_mjcf import OBJECTS, ROOT  # noqa: E402

for oid, *_ in OBJECTS:
    with urllib.request.urlopen(f"https://api.polyhaven.com/files/{oid}", timeout=30) as r:
        g = json.load(r)["gltf"]["1k"]["gltf"]
    d = os.path.join(ROOT, "assets", "objects", oid)
    for rel, v in [(oid + ".gltf", g)] + list(g.get("include", {}).items()):
        rel, url = posixpath.normpath(rel), v["url"]
        assert not rel.startswith("..") and not posixpath.isabs(rel) and url.startswith("https://dl.polyhaven.org/"), url
        p = os.path.join(d, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p):
            urllib.request.urlretrieve(url, p)
    print(oid)
