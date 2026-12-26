# Editing helpers for materials.cfg (the extensible material table).
#
# The game reads materials.cfg at startup and merges each [Section] over the
# built-in MaterialDef table.  This module gives agents the same view and a
# safe, comment-preserving way to add or change material definitions without
# editing the C++ sources.  Optical and physical properties are both stored
# as ordinary key = value rows.

import os
import re

from . import constants as C

SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")
_NAME_RE = re.compile(r"^[^\[\]\r\n]{1,23}$")

ALLOWED_KEYS = (
    "id", "kind", "color", "icon_color", "tint", "ior", "frost",
    "emission", "solid", "liquid", "plant", "natural",
    "friction", "drag", "restitution", "density",
)

KIND_VALUES = ("diffuse", "metal", "dielectric", "emissive", "cloud")
VEC_KEYS = ("color", "icon_color", "tint")
FLOAT_KEYS = ("ior", "frost", "emission", "friction", "drag",
              "restitution", "density")
BOOL_KEYS = ("solid", "liquid", "plant", "natural")

KEY_ORDER = (
    "id", "kind", "color", "icon_color", "tint", "ior", "frost",
    "emission", "solid", "liquid", "plant", "natural",
    "friction", "drag", "restitution", "density",
)


def _is_reserved_id(mid):
    return mid <= 0 or mid == C.MAT_SUBDIV or (
        C.MAT_TEX_BASE <= mid <= C.MAT_TEX_MAX)


def _parse_vec(text, default):
    if text is None:
        return list(default)
    if isinstance(text, (list, tuple)):
        vals = [float(v) for v in text]
    else:
        vals = [float(v) for v in str(text).replace(",", " ").split()]
    if len(vals) != 3:
        raise ValueError("expected three colour components, got %r" % (text,))
    return vals


def _parse_bool(text, default=False):
    if text is None:
        return default
    if isinstance(text, bool):
        return text
    if isinstance(text, (int, float)):
        return text != 0
    s = str(text).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ValueError("expected 0/1 or true/false, got %r" % (text,))


def _fmt_vec(v):
    vals = _parse_vec(v, [0.9, 0.9, 0.9])
    return "%.3f %.3f %.3f" % tuple(vals)


def _fmt_value(key, value):
    if key in VEC_KEYS:
        return _fmt_vec(value)
    if key in BOOL_KEYS:
        return "1" if _parse_bool(value) else "0"
    if key == "kind":
        s = str(value).strip().lower()
        if s not in KIND_VALUES:
            raise ValueError("kind must be one of %s" % (KIND_VALUES,))
        return s
    if key in FLOAT_KEYS or key == "id":
        if key == "id":
            return str(int(value))
        return "%.3f" % float(value)
    raise ValueError("unknown material key: %s" % key)


def _read_text(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def _parse_blocks(text):
    lines = text.splitlines(keepends=True) if text else []
    preamble = []
    blocks = []
    cur = None
    for line in lines:
        m = SECTION_RE.match(line.rstrip("\r\n"))
        if m:
            if cur is not None:
                blocks.append(cur)
            cur = {"name": m.group(1).strip(), "lines": [line]}
        elif cur is None:
            preamble.append(line)
        else:
            cur["lines"].append(line)
    if cur is not None:
        blocks.append(cur)
    for block in blocks:
        block["kv"] = _block_kv(block)
    return preamble, blocks


def _block_kv(block):
    kv = {}
    for line in block["lines"][1:]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        if key:
            kv[key] = value.strip()
    return kv


def _format_block(name, kv):
    ordered = []
    for key in KEY_ORDER:
        if key in kv:
            ordered.append((key, kv[key]))
    for key, value in kv.items():
        if key not in KEY_ORDER:
            ordered.append((key, value))
    lines = ["[%s]\n" % name]
    for key, value in ordered:
        lines.append("%s = %s\n" % (key, value))
    lines.append("\n")
    return lines


def _material_from_block(block):
    kv = block["kv"]
    if "id" not in kv:
        return None
    try:
        mid = int(kv["id"], 0)
    except ValueError:
        return None
    kind = kv.get("kind", "diffuse").strip().lower()
    if kind not in KIND_VALUES:
        kind = "diffuse"
    color = _parse_vec(kv.get("color"), [0.9, 0.9, 0.9])
    icon = _parse_vec(kv.get("icon_color"), color)
    default_tint = color if kind in ("metal", "emissive") else [1.0, 1.0, 1.0]
    tint = _parse_vec(kv.get("tint"), default_tint)
    solid = _parse_bool(kv.get("solid"), True)
    liquid = _parse_bool(kv.get("liquid"), False)
    plant = _parse_bool(kv.get("plant"), False)
    natural = _parse_bool(kv.get("natural"), False)
    out = {
        "name": block["name"],
        "id": mid,
        "kind": kind,
        "color": color,
        "icon_color": icon,
        "tint": tint,
        "ior": float(kv.get("ior", 0.0)),
        "frost": float(kv.get("frost", 0.0)),
        "emission": float(kv.get("emission", 0.0)),
        "solid": solid,
        "liquid": liquid,
        "plant": plant,
        "natural": natural,
        "friction": float(kv.get("friction", 0.5)),
        "drag": float(kv.get("drag", 0.08)),
        "restitution": float(
            kv["restitution"]) if "restitution" in kv else (
                0.0 if liquid else (0.04 if plant else 0.12)),
        "density": float(kv["density"]) if "density" in kv else (
            1.0 if liquid else 2.0),
    }
    return out


def _builtin_entries(path):
    out = []
    for mid, name in sorted(C._BASE_MATERIAL_NAMES.items()):
        if mid in (C.MAT_EMPTY, C.MAT_SUBDIV):
            continue
        out.append({
            "name": name, "id": mid, "kind": "diffuse",
            "color": [0.9, 0.9, 0.9], "icon_color": [0.9, 0.9, 0.9],
            "tint": [1.0, 1.0, 1.0], "ior": 0.0, "frost": 0.0,
            "emission": 0.0, "solid": True, "liquid": False,
            "plant": False, "natural": False, "friction": 0.5,
            "drag": 0.08, "restitution": 0.12, "density": 2.0,
            "source": "builtin",
        })
    return out


def load_materials(path):
    """Return the effective material list from materials.cfg.

    If the file does not exist yet, the built-in names are returned with
    default placeholders; the game will generate the full default file on
    its next launch.
    """
    text = _read_text(path)
    if text is None:
        return _builtin_entries(path)
    _pre, blocks = _parse_blocks(text)
    out = []
    seen = set()
    for block in blocks:
        mat = _material_from_block(block)
        if mat is None:
            continue
        mat["source"] = "config"
        out.append(mat)
        seen.add(mat["id"])
    # Keep the effective view complete when the config is partial: built-ins
    # not mentioned still exist in the game's table.
    for builtin in _builtin_entries(path):
        if builtin["id"] not in seen:
            out.append(builtin)
    out.sort(key=lambda m: (m["id"], m["name"]))
    return out


def free_ids(path):
    used = set()
    for mid in C._BASE_MATERIAL_NAMES:
        if mid not in (C.MAT_EMPTY, C.MAT_SUBDIV):
            used.add(mid)
    text = _read_text(path)
    if text:
        _pre, blocks = _parse_blocks(text)
        for block in blocks:
            kv = block["kv"]
            if "id" in kv:
                try:
                    used.add(int(kv["id"], 0))
                except ValueError:
                    pass
    return [mid for mid in range(1, 256)
            if not _is_reserved_id(mid) and mid not in used]


def _write_text(path, text):
    folder = os.path.dirname(os.path.abspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _normalize_props(props):
    out = {}
    for key, value in props.items():
        if value is None:
            continue
        if key not in ALLOWED_KEYS:
            raise ValueError("unknown material property: %s" % key)
        out[key] = _fmt_value(key, value)
    return out


def define_material(path, name, **props):
    """Create or update a material section in materials.cfg.

    Unspecified properties keep their existing/built-in values.  The file is
    written atomically and all sections not touched are preserved byte for
    byte (including their comments).
    """
    name = str(name).strip()
    if not _NAME_RE.match(name):
        raise ValueError("invalid material name: %r" % (name,))
    props = {k: v for k, v in props.items() if v is not None}
    fmt_props = _normalize_props(props)

    text = _read_text(path)
    preamble, blocks = _parse_blocks(text or "")
    existing_idx = None
    existing_kv = None
    used_by = {}
    for i, block in enumerate(blocks):
        kv = block["kv"]
        if "id" in kv:
            try:
                used_by[int(kv["id"], 0)] = block["name"]
            except ValueError:
                pass
        if block["name"] == name:
            existing_idx = i
            existing_kv = dict(kv)

    builtin_id = None
    for mid, bname in C._BASE_MATERIAL_NAMES.items():
        if bname == name and mid not in (C.MAT_EMPTY, C.MAT_SUBDIV):
            builtin_id = mid
            break
    builtin_used = {mid: bname for mid, bname in C._BASE_MATERIAL_NAMES.items()
                    if mid not in (C.MAT_EMPTY, C.MAT_SUBDIV)}

    requested_id = props.get("id")
    if existing_idx is not None:
        old_id = int(existing_kv.get("id", "0"), 0)
        if requested_id is not None and int(requested_id) != old_id:
            raise ValueError("material id is immutable (existing id %d)" % old_id)
        mid = old_id
    elif builtin_id is not None and existing_idx is None:
        mid = builtin_id
        if requested_id is not None and int(requested_id) != builtin_id:
            raise ValueError("%s is built-in at id %d" % (name, builtin_id))
    else:
        if requested_id is not None:
            mid = int(requested_id)
            if not (1 <= mid <= 255):
                raise ValueError("material id must be 1..255")
            if _is_reserved_id(mid):
                raise ValueError("material id %d is reserved" % mid)
            if mid in used_by:
                raise ValueError("material id %d is already used by %s"
                                 % (mid, used_by[mid]))
            if mid in builtin_used:
                raise ValueError("material id %d belongs to built-in %s"
                                 % (mid, builtin_used[mid]))
        else:
            free = free_ids(path)
            if not free:
                raise ValueError("no free material ids (free ids: none); "
                                 "reuse an existing material or delete one")
            mid = free[0]

    if existing_kv is not None:
        kv = {k: str(v) for k, v in existing_kv.items()}
        kv["id"] = str(mid)
        for key, value in fmt_props.items():
            if key != "id":
                kv[key] = value
    elif builtin_id is not None:
        # Override a built-in without an existing section: write only what
        # the caller supplied so the C++ parser keeps the built-in defaults
        # for every omitted optical/physical key.
        kv = {"id": str(mid)}
        for key, value in fmt_props.items():
            if key != "id":
                kv[key] = value
    else:
        kv = {"id": str(mid)}
        kind = fmt_props.get("kind", "diffuse")
        color = fmt_props.get("color", "0.900 0.900 0.900")
        kv["kind"] = kind
        kv["color"] = color
        for key, value in fmt_props.items():
            if key not in ("id", "kind", "color"):
                kv[key] = value
        liquid = _parse_bool(kv.get("liquid"), False)
        plant = _parse_bool(kv.get("plant"), False)
        for key, default in (
                ("friction", "0.500"),
                ("drag", "0.080"),
                ("restitution", "%.3f" % (0.0 if liquid else (0.04 if plant else 0.12))),
                ("density", "%.3f" % (1.0 if liquid else 2.0))):
            if key not in kv:
                kv[key] = default

    new_block = {"name": name, "kv": kv,
                 "lines": _format_block(name, kv)}
    if existing_idx is not None:
        blocks[existing_idx] = new_block
    else:
        blocks.append(new_block)
    out_text = "".join(preamble + [line for b in blocks for line in b["lines"]])
    if out_text and not out_text.endswith("\n"):
        out_text += "\n"
    _write_text(path, out_text)
    return {
        "path": os.path.abspath(path),
        "created": existing_idx is None and builtin_id is None,
        "updated": existing_idx is not None or builtin_id is not None,
        "material": _material_from_block(new_block),
        "free_ids": free_ids(path),
    }


def delete_material(path, name):
    text = _read_text(path)
    if text is None:
        raise ValueError("materials config does not exist: %s" % path)
    preamble, blocks = _parse_blocks(text)
    removed = []
    kept = []
    ident = str(name).strip()
    for block in blocks:
        if block["name"] == ident or str(block["kv"].get("id", "")) == ident:
            mat = _material_from_block(block)
            removed.append(mat["name"] if mat else block["name"])
        else:
            kept.append(block)
    if not removed:
        raise ValueError("material not found: %r" % (name,))
    out_text = "".join(preamble + [line for b in kept for line in b["lines"]])
    _write_text(path, out_text)
    return {"path": os.path.abspath(path), "removed": removed,
            "free_ids": free_ids(path)}


def load_into_constants(path):
    """Sync %-name resolution in v2sl.constants with materials.cfg."""
    text = _read_text(path)
    entries = []
    if text:
        _pre, blocks = _parse_blocks(text)
        for block in blocks:
            mat = _material_from_block(block)
            if mat is not None:
                entries.append((mat["id"], mat["name"]))
    C.set_configured_materials(entries)
    return entries


def find_materials_path():
    from . import discovery
    return discovery.find_materials_path()
