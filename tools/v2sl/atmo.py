# Revelation atmospheric / volumetric entity helpers shared by the CLI and
# the MCP server.  Mirrors src/vol_entities.h and src/main.cpp's cmdAtmo.

import math

from . import constants as C

_KIND_ALIASES = {
    "cloud": "cloud", "clouds": "cloud", "cumulus": "cloud",
    "volume_cloud": "cloud", "volumetric_cloud": "cloud",
    "fog": "fog", "mist": "fog", "haze": "fog",
    "volumetric_fog": "fog",
    "light": "light", "godray": "light", "god_ray": "light",
    "shaft": "light", "lightshaft": "light", "light_shaft": "light",
    "volumetric_light": "light",
    "atmosphere": "atmosphere", "atmo": "atmosphere",
    "scatter": "atmosphere", "volumetric_atmosphere": "atmosphere",
}

_SUBTYPE_ALIASES = {
    "cumulus": "cumulus", "cumulo": "cumulus", "cumulus_cloud": "cumulus",
    "cirrus": "cirrus", "cirrocumulus": "cirrus", "wisp": "cirrus",
    "storm": "storm", "cumulonimbus": "storm", "anvil": "storm",
}

_KIND_DEFAULTS = {
    "cloud": {
        "radius": 40.0, "height": 40.0, "density": 1.0,
        "coverage": 0.6, "intensity": 1.0, "color": [1.0, 1.0, 1.0],
        "dir": [0.0, 1.0, 0.0], "noiseScale": 1.0, "anisotropy": 0.65,
        "subtype": "cumulus",
    },
    "fog": {
        "radius": 32.0, "height": 24.0, "density": 1.0,
        "coverage": 0.5, "intensity": 1.0, "color": [0.85, 0.9, 1.0],
        "dir": [0.0, 1.0, 0.0], "noiseScale": 1.0, "anisotropy": 0.65,
        "subtype": "cumulus",
    },
    "light": {
        "radius": 8.0, "height": 64.0, "density": 1.0,
        "coverage": 0.5, "intensity": 1.0, "color": [1.0, 0.92, 0.75],
        "dir": [0.25, 0.9, 0.2], "noiseScale": 1.0, "anisotropy": 0.7,
        "subtype": "cumulus",
    },
    "atmosphere": {
        "radius": 48.0, "height": 48.0, "density": 1.0,
        "coverage": 0.5, "intensity": 1.0, "color": [1.0, 1.0, 1.0],
        "dir": [0.0, 1.0, 0.0], "noiseScale": 1.0, "anisotropy": 0.65,
        "subtype": "cumulus",
    },
}

_BOUNDS = {
    "radius": (0.5, 512.0),
    "height": (0.5, 1024.0),
    "density": (0.0, 20.0),
    "coverage": (0.0, 2.0),
    "intensity": (0.0, 50.0),
    "noiseScale": (0.02, 20.0),
    "anisotropy": (-1.0, 1.0),
}


def normalize_kind(value):
    if isinstance(value, bool):
        raise ValueError("kind must be a string")
    key = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if key in _KIND_ALIASES:
        return _KIND_ALIASES[key]
    numeric = {"1": "cloud", "2": "fog", "3": "light", "4": "atmosphere"}
    if key in numeric:
        return numeric[key]
    raise ValueError("unknown atmo entity kind %r (use cloud, fog, light or "
                     "atmosphere)" % (value,))


def normalize_subtype(value):
    if value is None:
        return "cumulus"
    if isinstance(value, bool):
        raise ValueError("subtype must be a string")
    key = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if key in _SUBTYPE_ALIASES:
        return _SUBTYPE_ALIASES[key]
    numeric = {"0": "cumulus", "1": "cirrus", "2": "storm"}
    if key in numeric:
        return numeric[key]
    raise ValueError("unknown cloud subtype %r (use cumulus, cirrus or storm)"
                     % (value,))


def _number(value, name):
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a number, got %r" % (name, value))
    if not math.isfinite(out):
        raise ValueError("%s must be finite" % name)
    return out


def _vector3(value, name):
    if isinstance(value, str):
        parts = value.replace(";", ",").replace(" ", ",").split(",")
        parts = [p for p in parts if p != ""]
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        raise ValueError("%s must be [x, y, z] or 'x,y,z'" % name)
    if len(parts) != 3:
        raise ValueError("%s must have three numbers" % name)
    return [_number(p, name) for p in parts]


def make_entity(kind, x, y, z, **params):
    """Build a canonical entity dict from user arguments."""
    k = normalize_kind(kind)
    defaults = _KIND_DEFAULTS[k]
    ent = {
        "kind": k,
        "kind_id": C.VOL_KINDS.index(k) + 1,
        "x": _number(x, "x"),
        "y": _number(y, "y"),
        "z": _number(z, "z"),
        "seed": 0,
        "flags": 0,
    }
    for key, value in defaults.items():
        ent[key] = list(value) if isinstance(value, list) else value
    aliases = {
        "r": "radius", "h": "height", "d": "density",
        "cov": "coverage", "int": "intensity",
        "noise": "noiseScale", "noise_scale": "noiseScale",
        "noisescale": "noiseScale",
        "phase": "anisotropy",
        "colorR": "color", "colour": "color", "rgb": "color",
        "direction": "dir",
        "type": "subtype",
    }
    for key, value in params.items():
        if value is None:
            continue
        canonical = aliases.get(key, key)
        if canonical in ("x", "y", "z", "kind", "kind_id", "id"):
            continue
        if canonical == "color":
            vec = _vector3(value, "color")
            ent["color"] = [min(max(v, 0.0), 10.0) for v in vec]
        elif canonical == "dir":
            ent["dir"] = _vector3(value, "dir")
        elif canonical == "subtype":
            if k != "cloud":
                raise ValueError("subtype only applies to cloud entities")
            st = normalize_subtype(value)
            ent["subtype"] = st
            ent["subtype_id"] = C.VOL_CLOUD_TYPES.index(st)
        elif canonical == "seed":
            ent["seed"] = int(_number(value, "seed")) & 255
        elif canonical in _BOUNDS:
            lo, hi = _BOUNDS[canonical]
            ent[canonical] = min(max(_number(value, canonical), lo), hi)
        else:
            raise ValueError("unknown atmo entity parameter %r" % key)
    if "subtype_id" not in ent:
        ent["subtype_id"] = C.VOL_CLOUD_TYPES.index(ent["subtype"])
    if "id" in params and params["id"] is not None:
        ent["id"] = int(_number(params["id"], "id"))
    return ent


def with_default_id(entity, next_id):
    ent = dict(entity)
    if not ent.get("id"):
        ent["id"] = int(next_id)
    return ent
