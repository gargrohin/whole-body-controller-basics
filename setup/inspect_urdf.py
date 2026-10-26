"""Print a URDF's movable joints with limits, plus mesh/collision counts."""

import collections
import sys
import xml.etree.ElementTree as ET

r = ET.parse(sys.argv[1]).getroot()
joints = r.findall("joint")
print("robot:", r.get("name"), "| links:", len(r.findall("link")), "| joints:", len(joints))
print(dict(collections.Counter(j.get("type") for j in joints)))
for j in joints:
    if j.get("type") == "fixed":
        continue
    lim, ax = j.find("limit"), j.find("axis")
    keys = ("lower", "upper", "effort", "velocity")
    limits = {k: lim.get(k) for k in keys} if lim is not None else {}
    parent, child = j.find("parent").get("link"), j.find("child").get("link")
    axis = ax.get("xyz") if ax is not None else "-"
    print(f"{j.get('name'):32s} {j.get('type'):10s} {parent:28s} -> {child:28s} "
          f"axis={axis} {limits}")
meshes = {m.get("filename") for m in r.iter("mesh")}
print("mesh refs:", len(meshes))
geoms = [list(c.find("geometry")) for c in r.iter("collision")]
print("collision geoms:", collections.Counter(g[0].tag for g in geoms if g))
