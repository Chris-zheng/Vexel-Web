"""``vexel fluo ...``: the fluorescence module on the command line.

- ``vexel fluo info IMAGE``: channels, colours, pixel size, saturation and channel QC;
- ``vexel fluo analyze IMAGE``: a workflow (or chosen settings), a per-cell CSV and a summary;
- ``vexel fluo mixing --control CHANNEL=IMAGE ...``: the bleed-through mixing matrix from
  single-stain controls, for ``analyze --mixing``;
- ``vexel fluo models``: segmentation models, their licences and whether they can run;
  accepting CellSAM's non-commercial terms and storing the DeepCell token.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _channel(img, text: str | None) -> int | None:
    if text is None:
        return -1  # guess
    if text.lower() in ("none", "-"):
        return None
    return img.index(text)


def _value(text: str) -> Any:
    try:
        return float(text)
    except ValueError:
        return text


def cmd_info(args: argparse.Namespace) -> int:
    from vexel.packs.fluo.io import read
    from vexel.packs.fluo.prep import channel_qc

    img = read(args.file, projection=args.projection, pixel_size=args.pixel_size)
    qc = channel_qc(img.channels, img.saturation)
    d = {
        "file": img.source, "shape": list(img.shape), "channels": img.n_channels, "pixel_size_um": img.pixel_size,
        "saturation": img.saturation, "z_planes": img.z_planes, "projection": img.projection,
        "channel_info": [{"name": n, "colour": img.colours[i], "emission_nm": img.emission[i] if img.emission else None,
                          "saturated_fraction": qc[i].saturated_fraction, "snr": round(qc[i].snr, 1)}
                         for i, n in enumerate(img.names)],
    }  # fmt: skip
    if args.json:
        print(json.dumps(d, ensure_ascii=False, indent=2))
        return 0
    print(f"{img.source}: {img.shape[1]} x {img.shape[0]} px, {img.n_channels} channels" +
          (f", {img.pixel_size:.4g} µm/px" if img.pixel_size else ", pixel size unknown") +
          (f", {img.z_planes} z planes ({img.projection} projection)" if img.z_planes > 1 else ""))  # fmt: skip
    for c in d["channel_info"]:
        warn = "  SATURATED" if c["saturated_fraction"] > 1e-3 else ""
        print(f"  {c['name']:<16} {c['colour']}  SNR {c['snr']:>6}  saturated {c['saturated_fraction']:.2%}{warn}")
    return 0


def cmd_mixing(args: argparse.Namespace) -> int:
    """The mixing matrix from single-stain controls (one image per dye, same settings as the samples)."""
    from vexel.packs.fluo.io import read
    from vexel.packs.fluo.prep import mixing_from_controls

    controls: dict[int, Any] = {}
    names: list[str] | None = None
    for item in args.control:
        if "=" not in item:
            raise SystemExit(f"--control wants CHANNEL=IMAGE, got {item!r}")
        ch, path = item.split("=", 1)
        img = read(path, projection=args.projection)
        if names is None:
            names = img.names
        elif img.n_channels != len(names):
            raise SystemExit(f"{path}: {img.n_channels} channels, the first control has {len(names)}")
        try:
            k = img.index(ch)
        except (KeyError, ValueError, IndexError):
            raise SystemExit(f"{path}: no channel {ch!r} (channels: {', '.join(img.names)})") from None
        controls[k] = img.channels
    assert names is not None
    try:
        m, fits = mixing_from_controls(controls, len(names), background_radius=args.background_radius)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    out = {"channels": names, "mixing": [[round(float(v), 5) for v in row] for row in m],
           "controls": [{**f.to_dict(), "channel": names[f.dye]} for f in fits]}  # fmt: skip
    if args.out:
        Path(args.out).write_text(json.dumps(out["mixing"]), encoding="utf-8")
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    print("mixing matrix (row: channel, column: dye; observed = M @ true):")
    w = max(len(n) for n in names)
    print(" " * (w + 2) + "  ".join(f"{n:>8}" for n in names))
    for n, row in zip(names, m):
        print(f"{n:<{w}}  " + "  ".join(f"{v:8.4f}" for v in row))
    for f in fits:
        worst = f.worst_spread()
        note = "" if worst is None or worst <= 0.25 else "  ! not consistent: is the control stained with this dye only?"
        print(f"  {names[f.dye]}: {f.pixels} pixels" + (f", spread {worst:.0%}" if worst is not None else "") + note)
    if args.out:
        print(f"written {args.out}  (use: vexel fluo analyze IMAGE --mixing {args.out})")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    from vexel.packs.fluo import analysis as an
    from vexel.packs.fluo.io import read

    img = read(args.file, projection=args.projection, pixel_size=args.pixel_size)
    s = an.workflow_settings(args.workflow, img, nuclear=_channel(img, args.nuclear), cytoplasm=_channel(img, args.cytoplasm))
    s.method = args.method
    if args.diameter:
        s.diameter = args.diameter
    if args.background_radius:
        s.background_radius = args.background_radius
    for g in args.gate or []:
        name, _, val = g.partition("=")
        s.gates[img.names[img.index(name)]] = _value(val) if val else "otsu"
    for c in args.coloc or []:
        a, _, b = c.partition(",")
        s.coloc.append((img.names[img.index(a)], img.names[img.index(b)]))
    for sp in args.spots or []:
        name, _, sig = sp.partition("=")
        s.spots[img.names[img.index(name)]] = float(sig) if sig else 1.5
    if s.viability is not None:
        for role in ("live", "dead"):
            ch = getattr(args, role, None)
            if ch:
                s.viability[role] = img.names[img.index(ch)]
    elif args.live or args.dead:
        raise SystemExit("--live and --dead are for the viability workflow (-w viability)")
    if args.mixing:
        s.mixing = json.loads(Path(args.mixing).read_text(encoding="utf-8")) if Path(args.mixing).is_file() else json.loads(args.mixing)
    if args.randomisations is not None:
        s.coloc_random = args.randomisations
    res = an.run(img, s, adapt_to_image=not args.no_adapt, progress=None if args.json else (lambda t: print(f"… {t}")))
    from vexel.packs.fluo import record

    out = Path(args.out) if args.out else Path(args.file).with_suffix(".cells.csv")
    rec_path = record.save(res, out, image_path=args.file, workflow=args.workflow)
    summary = {"file": img.source, "workflow": args.workflow, "csv": str(out), "record": str(rec_path), **res.summary,
               "settings": res.settings.to_dict(), "adjusted": [c.text() for c in res.changes], "corrections": res.prep_log}  # fmt: skip
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=float))
        return 0
    print(f"{res.summary['cells']} cells ({res.segmentation.used}) -> {out}")
    via = res.summary.get("viability")
    if via:
        print(f"  viability {via['viability']:.1%}: {via['live']:.0f} live, {via['dead']:.0f} dead, "
              f"{via['double']:.0f} with both stains (dying, counted dead), {via['unstained']:.0f} with neither")  # fmt: skip
    if res.segmentation.note:
        print(f"  note: {res.segmentation.note}")
    for c in res.changes:
        print(f"  adjusted: {c.text()}")
    for k, v in res.summary.items():
        if k == "models":
            for m in v:
                print(f"  model: {m.get('name', m['id'])} {m.get('version', '')} ({m.get('license', '')}), {len(m.get('weights', []))} weight files")
        elif k not in ("cells", "segmentation", "segmentation_note", "viability"):
            print(f"  {k}: {json.dumps(v, ensure_ascii=False, default=float) if isinstance(v, dict) else v}")
    return 0


def cmd_rerun(args: argparse.Namespace) -> int:
    """Run a saved result (its ``.summary.json`` run record) again and compare the table."""
    from vexel.packs.fluo import record

    rp = record.replay(args.record, image=args.image, flat=args.flat, psf=args.psf)
    if args.out:
        rp.result.cells.to_csv(args.out, index=False)
    report = {"record": str(args.record), "image_matches": rp.image_matches, "differs": rp.differs,
              "reproduced": rp.reproduced, "cells": rp.result.summary.get("cells")}  # fmt: skip
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=float))
    else:
        if not rp.image_matches:
            print("the image file's contents differ from the record (a different or changed file)")
        for name in rp.differs:
            print(f"{name}: differs from the record")
        print(f"{'reproduced' if rp.reproduced else 'NOT reproduced'}: {report['cells']} cells")
    return 0 if rp.reproduced else 1


def cmd_models(args: argparse.Namespace) -> int:
    from vexel.packs.fluo import models

    if args.accept_cellsam_terms:
        print("CellSAM's weights are licensed for NON-COMMERCIAL ACADEMIC USE ONLY (DeepCell terms, users.deepcell.org).")
        if input("Type 'accept' to confirm you use it only for non-commercial academic work: ").strip().lower() != "accept":
            print("not accepted")
            return 1
        models.accept_terms(True)
    if args.revoke_cellsam_terms:
        models.accept_terms(False)
    if args.set_deepcell_token:
        import getpass

        token = getpass.getpass("DeepCell access token (from users.deepcell.org): ").strip()
        print(f"token stored: {models.set_token(token or None)}")
    if getattr(args, "set_python", None):
        spec = args.set_python
        if "=" not in spec:
            raise SystemExit("--set-python expects MODEL=PATH (e.g. instanseg=/path/to/python)")
        mid, py_path = spec.split("=", 1)
        models.set_model_python(mid.strip(), py_path.strip() or None)
        print(f"configured python for {mid.strip()}: {py_path.strip() or '(cleared)'}")
    if getattr(args, "install", None):
        py = models.install_env(args.install, progress=print)
        print(f"installed {args.install} in isolated environment: {py}")
    rows = models.status()
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    for r in rows:
        state = "ready" if r["available"] else f"not available: {r['why']}"
        py_note = f"  [{r['python']}]" if r.get("python") else ""
        print(f"{r['id']:<10} {r['name']:<10} {r['task']:<7} commercial use: {'yes' if r['commercial'] else 'NO'}  ({r['licence']})  {state}{py_note}")
    return 0


def add_parser(sub: Any) -> None:
    p = sub.add_parser("fluo", help="fluorescence cells: multichannel images, segmentation, intensity, positivity, live/dead, spots, colocalisation")
    fsub = p.add_subparsers(dest="fluo_command", required=True)

    c = fsub.add_parser("info", help="channels, colours, pixel size and channel quality of a fluorescence image")
    c.add_argument("file")
    c.add_argument("--projection", default="max", help="z-stacks: max, mean or a plane number (default max)")
    c.add_argument("--pixel-size", type=float, help="micrometres per pixel (overrides the file)")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_info)

    from vexel.packs.fluo.analysis import WORKFLOWS

    c = fsub.add_parser("analyze", help="segment cells and measure them; writes one row per cell (CSV)")
    c.add_argument("file")
    c.add_argument("--workflow", "-w", default="cells", choices=list(WORKFLOWS), help="ready-made analysis (default: cells)")
    c.add_argument("--nuclear", help="nuclear channel (name or number; 'none'); default: guessed (DAPI, Hoechst ...)")
    c.add_argument("--cytoplasm", help="cytoplasm or membrane channel (name or number; 'none'); default: guessed")
    c.add_argument("--method", default="auto", choices=["auto", "classical", "cellsam", "stardist", "instanseg"])
    c.add_argument("--diameter", type=float, help="nucleus diameter in pixels (default: measured)")
    c.add_argument("--background-radius", type=float, help="rolling-ball radius in pixels (default: 3 nucleus diameters)")
    c.add_argument("--gate", action="append", metavar="CHANNEL[=VALUE]", help="positive/negative per cell (Otsu, or a threshold); repeatable")
    c.add_argument("--coloc", action="append", metavar="A,B", help="colocalisation of two channels; repeatable")
    c.add_argument("--spots", action="append", metavar="CHANNEL[=SIGMA]", help="count spots per cell; repeatable")
    c.add_argument("--live", help="viability: live-cell stain channel (Calcein-AM, FDA ...); default: guessed")
    c.add_argument("--dead", help="viability: dead-cell stain channel (PI, EthD-1, 7-AAD, SYTOX ...); default: guessed")
    c.add_argument("--mixing", help="bleed-through mixing matrix: JSON text or a JSON file")
    c.add_argument("--randomisations", type=int, help="Costes randomisations for colocalisation (default 100; 0 skips)")
    c.add_argument("--no-adapt", action="store_true", help="do not fit sizes to the image")
    c.add_argument("--projection", default="max")
    c.add_argument("--pixel-size", type=float)
    c.add_argument("--out", "-o", help="CSV file (default: <image>.cells.csv)")
    c.add_argument("--json", action="store_true", help="print the summary as JSON")
    c.set_defaults(func=cmd_analyze)

    c = fsub.add_parser("rerun", help="run a saved result again from its run record (<name>.cells.summary.json); exit 1 if it differs")
    c.add_argument("record", help="the .summary.json written next to the CSV")
    c.add_argument("--image", help="the image file, if it has moved since")
    c.add_argument("--flat", help="the flat-field image, if it has moved since")
    c.add_argument("--psf", help="the PSF file, if it has moved since")
    c.add_argument("--out", "-o", help="write the replayed table here (CSV)")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_rerun)

    c = fsub.add_parser("mixing", help="bleed-through mixing matrix from single-stain controls (for analyze --mixing)")
    c.add_argument("--control", action="append", required=True, metavar="CHANNEL=IMAGE",
                   help="an image of cells stained with the dye of CHANNEL only (name or number); repeatable")
    c.add_argument("--background-radius", type=float, default=40.0, help="rolling-ball radius in pixels (default 40)")
    c.add_argument("--projection", default="max")
    c.add_argument("--out", "-o", help="write the matrix as JSON (for analyze --mixing)")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_mixing)

    c = fsub.add_parser("models", help="segmentation models: licences, isolated envs, CellSAM terms and token")
    c.add_argument("--install", choices=["instanseg", "stardist", "cellsam"],
                   help="install a model into an isolated venv under $VEXEL_HOME/fluo/envs/<model> (pins torch<2.12 for InstanSeg)")
    c.add_argument("--set-python", metavar="MODEL=PATH",
                   help="point a model (instanseg/stardist/cellsam/default) to an existing Python interpreter (empty PATH clears)")
    c.add_argument("--accept-cellsam-terms", action="store_true", help="accept CellSAM's non-commercial academic-use terms")
    c.add_argument("--revoke-cellsam-terms", action="store_true")
    c.add_argument("--set-deepcell-token", action="store_true", help="store the DeepCell access token (keychain or a private file)")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_models)


__all__ = ["add_parser"]
