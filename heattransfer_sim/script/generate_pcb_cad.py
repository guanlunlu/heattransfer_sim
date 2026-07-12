"""Generate a simple parametric PCB CAD model (square thin plate + chip blocks).

Outputs an ASCII STL mesh and a layout JSON that downstream simulation /
inference scripts can consume, so the CAD and the thermal model always share
the same geometry definition.

Usage (inside the physicsnemo container, from /workspace):
    python heattransfer_sim/script/generate_pcb_cad.py \
        --lx 0.15 --ly 0.15 --thickness 0.0016 \
        --chips "0.5,0.5,0.03,0.03,5.0" "0.25,0.7,0.02,0.02,2.0" \
        --outdir heattransfer_sim/cad

Each --chips entry is "cx,cy,w,h,power":
    cx, cy : chip center in normalized board coordinates [0, 1]
    w, h   : chip footprint size in meters
    power  : chip heat dissipation in watts
"""

import argparse
import json
from pathlib import Path

import numpy as np

CHIP_HEIGHT = 0.002  # chip body height above the board [m]


def box_triangles(xmin, ymin, zmin, xmax, ymax, zmax):
    """Return the 12 triangles (as (12, 3, 3) array) of an axis-aligned box."""
    v = np.array(
        [
            [xmin, ymin, zmin], [xmax, ymin, zmin],
            [xmax, ymax, zmin], [xmin, ymax, zmin],
            [xmin, ymin, zmax], [xmax, ymin, zmax],
            [xmax, ymax, zmax], [xmin, ymax, zmax],
        ]
    )
    faces = [
        (0, 2, 1), (0, 3, 2),  # bottom (z = zmin)
        (4, 5, 6), (4, 6, 7),  # top (z = zmax)
        (0, 1, 5), (0, 5, 4),  # y = ymin
        (2, 3, 7), (2, 7, 6),  # y = ymax
        (1, 2, 6), (1, 6, 5),  # x = xmax
        (3, 0, 4), (3, 4, 7),  # x = xmin
    ]
    return np.array([[v[i], v[j], v[k]] for i, j, k in faces])


def write_ascii_stl(path, triangles, name="pcb"):
    with open(path, "w") as f:
        f.write(f"solid {name}\n")
        for tri in triangles:
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            norm = np.linalg.norm(n)
            n = n / norm if norm > 0 else n
            f.write(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n")
            f.write("    outer loop\n")
            for p in tri:
                f.write(f"      vertex {p[0]:.6e} {p[1]:.6e} {p[2]:.6e}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write(f"endsolid {name}\n")


def parse_chip(spec):
    cx, cy, w, h, power = (float(s) for s in spec.split(","))
    return {"cx": cx, "cy": cy, "w": w, "h": h, "power": power}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lx", type=float, default=0.15, help="board size x [m]")
    parser.add_argument("--ly", type=float, default=0.15, help="board size y [m]")
    parser.add_argument("--thickness", type=float, default=0.0016, help="board thickness [m]")
    parser.add_argument(
        "--chips",
        nargs="+",
        default=["0.5,0.5,0.03,0.03,5.0", "0.25,0.7,0.02,0.02,2.0"],
        help='chip specs "cx,cy,w,h,power" (normalized center, size [m], power [W])',
    )
    parser.add_argument("--outdir", type=str, default="heattransfer_sim/cad")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    chips = [parse_chip(s) for s in args.chips]

    tris = [box_triangles(0.0, 0.0, 0.0, args.lx, args.ly, args.thickness)]
    for c in chips:
        x0 = c["cx"] * args.lx - c["w"] / 2
        y0 = c["cy"] * args.ly - c["h"] / 2
        tris.append(
            box_triangles(
                x0, y0, args.thickness,
                x0 + c["w"], y0 + c["h"], args.thickness + CHIP_HEIGHT,
            )
        )
    write_ascii_stl(outdir / "pcb.stl", np.concatenate(tris))

    layout = {
        "board": {"lx": args.lx, "ly": args.ly, "thickness": args.thickness},
        "chips": chips,
    }
    with open(outdir / "pcb_layout.json", "w") as f:
        json.dump(layout, f, indent=2)

    print(f"Wrote {outdir / 'pcb.stl'} ({sum(len(t) for t in tris)} triangles)")
    print(f"Wrote {outdir / 'pcb_layout.json'}")


if __name__ == "__main__":
    main()
