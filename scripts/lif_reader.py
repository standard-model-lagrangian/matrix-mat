"""Minimal reader for Leica LAS X .lif files (and their .lifext sidecars). No external dependencies beyond numpy.

A .lif is a container: a UTF-16 XML header describing every image, followed by binary memory blocks
(one per image). A .lifext ("LMSDataContainerEnhancedHeader") holds only viewer helpers LAS X builds
for the 3D viewer: per-stack intensity histograms and 2x/4x/8x downsampled image pyramids, all flagged
PreventLIFSave. It holds no raw data, so analysis reads only the .lif.

Usage:
    python scripts/lif_reader.py FILE.lif                 # list images with dims, voxel size, channels
    python scripts/lif_reader.py FILE.lif --channels      # also print laser / detector / emission per channel
    python scripts/lif_reader.py FILE.lif --export DIR    # write each z-stack as an ImageJ hyperstack TIFF
"""

from __future__ import annotations

import argparse
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def read_header(path: str | Path) -> Tuple[str, int]:
    """Return (xml_text, byte offset of the first memory block)."""
    with open(path, "rb") as f:
        magic, _ = struct.unpack("<ii", f.read(8))
        if magic != 0x70:
            raise ValueError(f"{path}: not a Leica LIF container (magic {magic:#x})")
        if f.read(1) != b"\x2a":
            raise ValueError(f"{path}: corrupt header")
        (nchar,) = struct.unpack("<i", f.read(4))
        xml = f.read(nchar * 2).decode("utf-16-le")
        return xml, f.tell()


def scan_blocks(path: str | Path, start: int) -> Dict[str, Tuple[int, int]]:
    """Map memory-block id -> (data offset, size in bytes)."""
    out: Dict[str, Tuple[int, int]] = {}
    with open(path, "rb") as f:
        f.seek(0, 2)
        end = f.tell()
        f.seek(start)
        while f.tell() < end:
            hdr = f.read(9)
            if len(hdr) < 9:
                break
            magic, _ = struct.unpack("<ii", hdr[:8])
            if magic != 0x70 or hdr[8:9] != b"\x2a":
                raise ValueError(f"{path}: bad memory block header at byte {f.tell() - 9}")
            (size,) = struct.unpack("<q", f.read(8))
            if f.read(1) != b"\x2a":
                raise ValueError(f"{path}: bad memory block header")
            (nchar,) = struct.unpack("<i", f.read(4))
            bid = f.read(nchar * 2).decode("utf-16-le")
            out[bid] = (f.tell(), size)
            f.seek(f.tell() + size)
    return out


def _channel_acquisition(img: ET.Element) -> List[dict]:
    """Per acquired channel: excitation line(s), active detector and its emission band, from the sequential list."""
    hs = next((a for a in img.findall("./Attachment") if a.get("Name") == "HardwareSetting"), None)
    if hs is None:
        return []
    seq_list = hs.find(".//LDM_Block_Sequential_List")
    settings = seq_list.findall("ATLConfocalSettingDefinition") if seq_list is not None else []
    master = hs.find("./ATLConfocalSettingDefinition")
    bands = {}
    if master is not None:
        for m in master.iter("MultiBand"):
            bands[m.get("Channel")] = (m.get("TargetWaveLengthBegin"), m.get("TargetWaveLengthEnd"), m.get("DyeName"))
    out = []
    for s in settings or ([master] if master is not None else []):
        lines = [
            (ln.get("LaserLine"), round(float(ln.get("IntensityDev", "0")), 2))
            for ln in s.iter("LaserLineSetting")
            if ln.get("IsLineChecked") == "1" and float(ln.get("IntensityDev", "0") or 0) > 0
        ]
        dets = [d for d in s.iter("Detector") if d.get("IsActive") == "1"]
        for d in dets:
            ch = d.get("Channel")
            lut = next((x.get("LutName") for x in s.iter("LUT") if x.get("Channel") == ch), None)
            out.append(
                dict(
                    sequence=s.get("UserSettingName"),
                    excitation_nm=[x[0] for x in lines],
                    laser_pct=[x[1] for x in lines],
                    detector=d.get("Name"),
                    emission_nm=bands.get(ch, (None, None, None))[:2],
                    lut=lut,
                )
            )
    return out


def list_images(lif_path: str | Path) -> List[dict]:
    """Describe every image element with data (z-stacks, single planes, RGB snapshots)."""
    xml, pos = read_header(lif_path)
    blocks = scan_blocks(lif_path, pos)
    root = ET.fromstring(xml)
    out = []
    for el in root.iter("Element"):
        img = el.find("./Data/Image")
        mem = el.find("./Memory")
        if img is None or mem is None or int(mem.get("Size", "0")) == 0:
            continue
        dims = {int(d.get("DimID")): d for d in img.findall("./ImageDescription/Dimensions/DimensionDescription")}
        chans = img.findall("./ImageDescription/Channels/ChannelDescription")
        is_snapshot = any(d.get("Unit") != "m" for d in dims.values())
        nx = int(dims[1].get("NumberOfElements"))
        ny = int(dims[2].get("NumberOfElements"))
        nz = int(dims[3].get("NumberOfElements")) if 3 in dims else 1
        info = dict(
            name=el.get("Name"),
            nx=nx,
            ny=ny,
            nz=nz,
            nc=len(chans),
            bits=[int(c.get("Resolution")) for c in chans],
            luts=[c.get("LUTName") for c in chans],
            chan_inc=[int(c.get("BytesInc")) for c in chans],
            z_inc=int(dims[3].get("BytesInc")) if 3 in dims else None,
            snapshot=is_snapshot,
            path=str(lif_path),
        )
        if not is_snapshot:
            # Leica 'Length' spans first..last sample centre, so the step is Length / (N - 1).
            info["dx_um"] = float(dims[1].get("Length")) / max(nx - 1, 1) * 1e6
            info["dy_um"] = float(dims[2].get("Length")) / max(ny - 1, 1) * 1e6
            info["dz_um"] = abs(float(dims[3].get("Length"))) / max(nz - 1, 1) * 1e6 if nz > 1 else None
            # A negative z Length means the stack was acquired top-down: plane 0 is the HIGHEST focal position.
            # The pixel data are kept in acquisition order; consumers that need a physical "height above the
            # lowest focal plane" must use z_reversed (see segment_lif_3d.measure).
            if 3 in dims:
                info["z_reversed"] = float(dims[3].get("Length")) < 0
                info["z_origin_um"] = float(dims[3].get("Origin", "0")) * 1e6
            else:
                info["z_reversed"] = False
                info["z_origin_um"] = None
        hs = next((a for a in img.findall("./Attachment") if a.get("Name") == "HardwareSetting"), None)
        if hs is not None:
            m = hs.find("./ATLConfocalSettingDefinition")
            info["system"] = hs.get("SystemTypeName")
            info["software"] = hs.get("Software")
            if m is not None:
                info["objective"] = " ".join((m.get("ObjectiveName") or "").split())
                info["zoom"] = m.get("Zoom")
                info["pinhole_airy"] = m.get("PinholeAiry")
                info["inverted_stand"] = m.get("IsInverseMicroscopeModel") == "1"
                # stage position of the field (metres in the XML): fields of one well/gel share a neighbourhood
                for ax in ("X", "Y"):
                    v = m.get(f"StagePos{ax}")
                    info[f"stage_{ax.lower()}_mm"] = float(v) * 1e3 if v not in (None, "") else None
                # Detector gain is stored only on the master setting in LAS X sequential mode (the per-sequence
                # copies carry no Gain attribute), so it is recorded as 'master' and is not per-channel reliable.
                info["detector_gain_master"] = {
                    d.get("Name"): float(d.get("Gain"))
                    for d in m.findall("./DetectorList/Detector")
                    if d.get("IsActive") == "1" and d.get("Gain") not in (None, "")
                }
        info["acquisition"] = _channel_acquisition(img)
        info["laser_pct_by_line"] = {
            str(nm): pct for a in info["acquisition"] for nm, pct in zip(a["excitation_nm"], a["laser_pct"], strict=True)
        }
        off, size = blocks[mem.get("MemoryBlockID")]
        info["offset"], info["size"] = off, size
        out.append(info)
    return out


def load_stack(info: dict) -> np.ndarray:
    """Return a (Z, C, Y, X) uint8 array. Leica layout: x fastest, then y, then channel, then z."""
    if info["snapshot"]:
        raise ValueError(f"{info['name']} is an RGB snapshot, not a measurement stack")
    if any(b != 8 for b in info["bits"]):
        raise NotImplementedError("only 8-bit stacks are handled")
    nz, nc, ny, nx = info["nz"], info["nc"], info["ny"], info["nx"]
    if info["chan_inc"] != [i * nx * ny for i in range(nc)]:
        raise NotImplementedError(f"unexpected channel interleave {info['chan_inc']}")
    if info["z_inc"] is not None and info["z_inc"] != nc * nx * ny:
        raise NotImplementedError(f"unexpected z stride {info['z_inc']}")
    mm = np.memmap(info["path"], dtype=np.uint8, mode="r", offset=info["offset"], shape=(nz * nc * ny * nx,))
    return np.asarray(mm).reshape(nz, nc, ny, nx)


def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lif")
    ap.add_argument("--channels", action="store_true", help="print acquisition settings per channel")
    ap.add_argument("--export", metavar="DIR", help="write every z-stack as an ImageJ ZCYX TIFF")
    args = ap.parse_args()
    for im in list_images(args.lif):
        kind = "snapshot" if im["snapshot"] else ("z-stack" if im["nz"] > 1 else "plane")
        vox = "" if im["snapshot"] else f" vox={im['dx_um']:.3f}x{im['dy_um']:.3f}" + (
            f"x{im['dz_um']:.3f}um" if im["dz_um"] else "um"
        )
        print(f"{im['name']:16s} {kind:8s} Z={im['nz']:3d} C={im['nc']} {im['nx']}x{im['ny']}{vox} luts={im['luts']}")
        if args.channels and not im["snapshot"]:
            sx, sy = im.get("stage_x_mm"), im.get("stage_y_mm")
            stage = f"({sx:.2f}, {sy:.2f}) mm" if sx is not None and sy is not None else "n/a"
            print(f"    stage {stage}; z {'reversed (top-down)' if im.get('z_reversed') else 'bottom-up'}; "
                  f"master detector gain {im.get('detector_gain_master')}")
        if args.channels:
            for a in im["acquisition"]:
                print(f"    {a['sequence']}: ex {a['excitation_nm']} nm @ {a['laser_pct']}% -> {a['detector']} "
                      f"em {a['emission_nm'][0]}-{a['emission_nm'][1]} nm (LUT {a['lut']})")
    if args.export:
        import tifffile

        out = Path(args.export)
        out.mkdir(parents=True, exist_ok=True)
        for im in list_images(args.lif):
            if im["snapshot"] or im["nz"] < 2:
                continue
            arr = load_stack(im)
            tifffile.imwrite(
                out / f"{im['name']}.tif",
                arr,
                imagej=True,
                resolution=(1 / im["dx_um"], 1 / im["dy_um"]),
                metadata={"axes": "ZCYX", "spacing": im["dz_um"], "unit": "um"},
            )
            print("wrote", out / f"{im['name']}.tif")


if __name__ == "__main__":
    _main()
