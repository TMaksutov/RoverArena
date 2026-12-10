"""Move a scene package so that (0, 0) is the bottom-left corner of its map and all x, y are positive.

    python tools/rezero.py build/scenes/office [more scenes...]      (convert_all.py does it after converting)
"""
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np


def rezero(scene: str) -> None:
    yaml_path = os.path.join(scene, "map", "map.yaml")
    text = open(yaml_path, encoding="utf-8").read()
    ox, oy = json.loads(re.search(r"^origin: (.*)$", text, re.M)[1])[:2]
    if not (ox or oy):
        return                                                      # already done
    move = lambda x, y: [round(x - ox, 4), round(y - oy, 4)]

    tree = ET.parse(os.path.join(scene, "scene.xml"))
    for item in tree.getroot().find("worldbody"):
        if item.get("name") == "rover":                             # its joints hold the world position
            continue
        if item.get("fromto"):
            v = [float(n) for n in item.get("fromto").split()]
            v[0:2], v[3:5] = move(*v[0:2]), move(*v[3:5])
            item.set("fromto", " ".join(f"{n:.7g}" for n in v))
        else:
            x, y, z = (float(n) for n in item.get("pos", "0 0 0").split())
            item.set("pos", " ".join(f"{n:.7g}" for n in [*move(x, y), z]))
    tree.write(os.path.join(scene, "scene.xml"), encoding="utf-8")

    path = os.path.join(scene, "scene.json")
    meta = json.load(open(path, encoding="utf-8"))
    rect = lambda r: [rect(i) for i in r] if isinstance(r[0], list) else [*move(*r[:2]), *move(*r[2:4])]
    meta["bounds"] = rect(meta["bounds"])
    meta["rooms"] = {name: rect(r) for name, r in meta.get("rooms", {}).items()}
    for point in list(meta["spawn_points"].values()) + meta.get("objects", []):
        point["x"], point["y"] = move(point["x"], point["y"])
    if meta.get("overview_camera"):
        target = meta["overview_camera"][3]
        target[0], target[1] = move(*target[:2])
    json.dump(meta, open(path, "w", encoding="utf-8"), indent=1)

    npy = os.path.join(scene, "map", "map_points.npy")
    points = np.load(npy)
    points = (points - [ox, oy]).astype(points.dtype)
    np.save(npy, points)
    np.savetxt(os.path.join(scene, "map", "map_points.csv"), points, delimiter=",", header="x,y", comments="", fmt="%.3f")
    open(yaml_path, "w", encoding="utf-8").write(re.sub(r"^origin: .*$", "origin: [0.0, 0.0, 0.0]", text, flags=re.M))


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        rezero(folder)
        print("zero at the bottom-left corner:", folder)
