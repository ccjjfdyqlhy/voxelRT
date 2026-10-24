# A dependency-free MCP (Model Context Protocol) server over stdio.
#
# The protocol is JSON-RPC 2.0 with newline-delimited messages, which is
# what MCP uses on a stdio transport.  No third-party packages are needed,
# so this runs anywhere python3 does.
#
#   python3 -m v2sl mcp            # or: v2sl mcp
#
# Example client configuration:
#
#   {
#     "mcpServers": {
#       "v2sl": {
#         "command": "python3",
#         "args": ["-m", "v2sl", "mcp"],
#         "cwd": "/path/to/voxelRT2"
#       }
#     }
#   }

import json
import os
import sys

from . import constants as C
from . import edit
from . import measure
from . import render
from .scene import Scene, list_scenes, last_scene, EditRefused

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "v2sl"
SERVER_VERSION = "1.0.0"


class MCPServer:
    def __init__(self, root):
        self.root = root
        self.client_info = None

    # -- helpers -------------------------------------------------------
    def scene(self, name=None):
        if not name:
            name = last_scene(self.root)
        if not name:
            raise ValueError("no scene given and no last scene found in %s" % self.root)
        scene = Scene(self.root, name)
        if not scene.exists():
            raise ValueError("scene %r not found in %s" % (name, self.root))
        return scene

    def scene_list(self):
        out = []
        for meta in list_scenes(self.root):
            out.append({
                "name": meta["name"],
                "directory": meta.get("directory"),
                "created": meta.get("created"),
                "lastOpened": meta.get("lastOpened"),
                "playSeconds": meta.get("playSeconds"),
            })
        return out

    # -- tool schemas --------------------------------------------------
    def tool_defs(self):
        scene_prop = {"type": "string",
                      "description": "scene name (default: the last opened one)"}
        scale_large = {"type": "string", "enum": ["large", "small"], "default": "large",
                       "description": "coordinate scale"}
        return [
            {"name": "list_scenes",
             "description": "List the saved scenes of this voxelRT2 install.",
             "inputSchema": {"type": "object", "properties": {}}},
            {"name": "scene_info",
             "description": "Summary of a scene: metadata, player state, material "
                            "histogram, chunk bounds and journal status.",
             "inputSchema": {"type": "object",
                              "properties": {"scene": scene_prop}}},
            {"name": "get_voxel",
             "description": "Read one voxel. 'large' coordinates are whole blocks, "
                            "'small' coordinates are 1/8 of a block.",
             "inputSchema": {"type": "object",
                              "required": ["x", "y", "z"],
                              "properties": {"x": {"type": "integer"}, "y": {"type": "integer"},
                                             "z": {"type": "integer"}, "scale": scale_large,
                                             "scene": scene_prop}}},
            {"name": "get_region",
             "description": "Read a cubic region of voxels. Returns the material "
                            "id and its source (save / journal / unsaved) per cell.",
             "inputSchema": {"type": "object",
                              "required": ["x", "y", "z"],
                              "properties": {"x": {"type": "integer"}, "y": {"type": "integer"},
                                             "z": {"type": "integer"},
                                             "size": {"type": "integer", "default": 8,
                                                      "maximum": 64},
                                             "scale": scale_large, "scene": scene_prop}}},
            {"name": "find_material",
             "description": "Find stored voxels of a material (Quartz, Stone, "
                            "Gold, Water, ...).",
             "inputSchema": {"type": "object",
                              "properties": {"material": {"type": "string"},
                                             "limit": {"type": "integer", "default": 50},
                                             "scale": scale_large, "scene": scene_prop}}},
            {"name": "set_voxel",
             "description": "Write one voxel by appending to the game's journal. "
                            "The game applies the change on its next load. "
                            "Use dry_run to preview.",
             "inputSchema": {"type": "object",
                              "required": ["x", "y", "z", "material"],
                              "properties": {"x": {"type": "integer"}, "y": {"type": "integer"},
                                             "z": {"type": "integer"},
                                             "material": {"type": "string"},
                                             "scale": {"type": "string",
                                                       "enum": ["large", "small", "medium"],
                                                       "default": "large"},
                                             "dry_run": {"type": "boolean", "default": False},
                                             "scene": scene_prop}}},
            {"name": "fill_voxels",
             "description": "Write a cubic block of voxels (one journal record per block).",
             "inputSchema": {"type": "object",
                              "required": ["x", "y", "z", "size", "material"],
                              "properties": {"x": {"type": "integer"}, "y": {"type": "integer"},
                                             "z": {"type": "integer"},
                                             "size": {"type": "integer", "minimum": 1,
                                                      "maximum": 64},
                                             "material": {"type": "string"},
                                             "scale": scale_large,
                                             "dry_run": {"type": "boolean", "default": False},
                                             "scene": scene_prop}}},
            {"name": "list_journal",
             "description": "List the journal records of a scene (the raw edits "
                            "that are replayed over the saved chunks).",
             "inputSchema": {"type": "object",
                              "properties": {"limit": {"type": "integer", "default": 100},
                                             "scene": scene_prop}}},
            {"name": "place_sphere",
             "description": "Add or remove a sphere object.",
             "inputSchema": {"type": "object",
                              "required": ["x", "y", "z", "radius", "material"],
                              "properties": {"x": {"type": "number"}, "y": {"type": "number"},
                                             "z": {"type": "number"},
                                             "radius": {"type": "number"},
                                             "material": {"type": "string"},
                                             "remove": {"type": "boolean", "default": False},
                                             "dry_run": {"type": "boolean", "default": False},
                                             "scene": scene_prop}}},
            {"name": "set_water_source",
             "description": "Add or remove a water source (feeds the fluid simulation).",
             "inputSchema": {"type": "object",
                              "required": ["x", "y", "z"],
                              "properties": {"x": {"type": "integer"}, "y": {"type": "integer"},
                                             "z": {"type": "integer"},
                                             "remove": {"type": "boolean", "default": False},
                                             "dry_run": {"type": "boolean", "default": False},
                                             "scene": scene_prop}}},
            {"name": "get_state",
             "description": "Read the world state (player position, window origin, "
                            "hotbar, world clock).",
             "inputSchema": {"type": "object", "properties": {"scene": scene_prop}}},
            {"name": "select_voxels",
             "description": "Describe a selection of voxels (box, sphere, cylinder "
                            "or frame) and report its bounds and material counts.",
             "inputSchema": {"type": "object",
                              "properties": {
                                  "shape": {"type": "string",
                                            "enum": ["box", "sphere", "cylinder", "frame"],
                                            "default": "box"},
                                  "x": {"type": "integer"}, "y": {"type": "integer"},
                                  "z": {"type": "integer"},
                                  "size": {"type": "array", "items": {"type": "integer"}},
                                  "radius": {"type": "number"},
                                  "height": {"type": "number"},
                                  "thickness": {"type": "integer", "default": 1},
                                  "scale": {"type": "string", "enum": ["large", "small"],
                                            "default": "large"},
                                  "scene": scene_prop}}},
            {"name": "transform_voxels",
             "description": "Transform a whole selection of voxels: translate, "
                            "rotate, mirror, scale, stamp, replace or swap. "
                            "The source is cleared and the result written, unless "
                            "copy is true.",
             "inputSchema": {"type": "object",
                              "required": ["op"],
                              "properties": {
                                  "op": {"type": "string",
                                         "enum": ["translate", "rotate", "mirror", "scale",
                                                  "stamp", "replace", "swap"]},
                                  "shape": {"type": "string",
                                            "enum": ["box", "sphere", "cylinder", "frame"],
                                            "default": "box"},
                                  "x": {"type": "integer"}, "y": {"type": "integer"},
                                  "z": {"type": "integer"},
                                  "size": {"type": "array", "items": {"type": "integer"}},
                                  "radius": {"type": "number"},
                                  "height": {"type": "number"},
                                  "axis": {"type": "string", "enum": ["x", "y", "z"]},
                                  "turns": {"type": "integer", "default": 1},
                                  "dx": {"type": "integer"}, "dy": {"type": "integer"},
                                  "dz": {"type": "integer"},
                                  "factor": {"type": "integer"},
                                  "anchor": {"type": "string", "enum": ["center", "low"],
                                             "default": "center"},
                                  "target": {"type": "array", "items": {"type": "number"}},
                                  "material": {"type": "string"},
                                  "with_material": {"type": "string"},
                                  "copy": {"type": "boolean", "default": False},
                                  "dry_run": {"type": "boolean", "default": False},
                                  "scale": {"type": "string", "enum": ["large", "small"],
                                            "default": "large"},
                                  "scene": scene_prop}}},
            {"name": "measure_points",
             "description": "Ruler between two points: distance, direction, the "
                            "chunks and sets they sit in, and how well they line "
                            "up with the world grids.",
             "inputSchema": {"type": "object",
                              "required": ["from", "to"],
                              "properties": {
                                  "from": {"type": "array", "items": {"type": "number"}},
                                  "to": {"type": "array", "items": {"type": "number"}},
                                  "scale": {"type": "string", "enum": ["large", "small"],
                                            "default": "large"},
                                  "scene": scene_prop}}},
            {"name": "check_alignment",
             "description": "Check a box against the world grids and against its "
                            "own content: grid alignment, the real content bounds, "
                            "whether the content is centred and whether it is "
                            "symmetric.",
             "inputSchema": {"type": "object",
                              "required": ["x", "y", "z"],
                              "properties": {
                                  "x": {"type": "integer"}, "y": {"type": "integer"},
                                  "z": {"type": "integer"},
                                  "size": {"type": "array", "items": {"type": "integer"}},
                                  "scale": {"type": "string", "enum": ["large", "small"],
                                            "default": "large"},
                                  "scene": scene_prop}}},
            {"name": "render_view",
             "description": "Render the scene from a camera and return the image "
                            "path. Coordinates are absolute block coordinates. "
                            "Needs the voxelshot binary (build it with "
                            "tools/build.sh).",
             "inputSchema": {"type": "object",
                              "properties": {
                                  "pos": {"type": "array", "items": {"type": "number"}},
                                  "target": {"type": "array", "items": {"type": "number"}},
                                  "yaw": {"type": "number"},
                                  "pitch": {"type": "number"},
                                  "player": {"type": "boolean", "default": False},
                                  "shot": {"type": "array", "items": {"type": "string"}},
                                  "out": {"type": "string"},
                                  "width": {"type": "integer", "default": 960},
                                  "height": {"type": "integer", "default": 540},
                                  "frames": {"type": "integer", "default": 64},
                                  "fov": {"type": "number", "default": 70},
                                  "daytime": {"type": "number"},
                                  "scene": scene_prop}}},
        ]

    # -- tool implementations -----------------------------------------
    def call_tool(self, name, args):
        args = args or {}
        scene_name = args.get("scene")
        if name == "list_scenes":
            return {"scenes": self.scene_list(), "saves_root": self.root}
        if name == "scene_info":
            return self.scene(scene_name).info()
        if name == "get_voxel":
            scene = self.scene(scene_name)
            x, y, z = int(args["x"]), int(args["y"]), int(args["z"])
            if args.get("scale", "large") == "small":
                return scene.voxel_small(x, y, z)
            return scene.voxel_large(x, y, z)
        if name == "get_region":
            scene = self.scene(scene_name)
            size = max(1, min(64, int(args.get("size", 8))))
            x, y, z = int(args["x"]), int(args["y"]), int(args["z"])
            grid = scene.region_grid(x, y, z, size, size, size,
                                     args.get("scale", "large"))
            return {
                "origin": [x, y, z], "size": size,
                "scale": args.get("scale", "large"),
                "material_names": [C.mat_name(m) for m, _ in grid[0][0][0]] if grid else [],
                "planes": [{"z": z + zi,
                            "rows": [[[m, s] for (m, s) in row] for row in plane]}
                           for zi, plane in enumerate(grid)],
            }
        if name == "find_material":
            scene = self.scene(scene_name)
            material = args.get("material")
            hits = scene.find(material, limit=int(args.get("limit", 50)),
                              scale=args.get("scale", "large"))
            return {"material": material, "count": len(hits), "hits": hits}
        if name == "set_voxel":
            scene = self.scene(scene_name)
            mat = C.mat_id(args.get("material"))
            if mat is None:
                raise ValueError("unknown material: %r" % args.get("material"))
            x, y, z = int(args["x"]), int(args["y"]), int(args["z"])
            scale = args.get("scale", "large")
            if scale == "medium":
                records, applied, skipped = scene.plan_set_medium(x, y, z, mat)
            elif scale == "small":
                records, applied, skipped = scene.plan_set_small(x, y, z, mat)
            else:
                records, applied, skipped = scene.plan_set_large(x, y, z, mat)
            result = {"applied": applied, "skipped": skipped,
                      "material": mat, "material_name": C.mat_name(mat)}
            if args.get("dry_run"):
                result["dry_run"] = True
                return result
            result.update(scene.append_records(records))
            return result
        if name == "fill_voxels":
            scene = self.scene(scene_name)
            mat = C.mat_id(args.get("material"))
            if mat is None:
                raise ValueError("unknown material: %r" % args.get("material"))
            x, y, z = int(args["x"]), int(args["y"]), int(args["z"])
            size = max(1, min(64, int(args.get("size", 8))))
            if args.get("scale", "large") == "small":
                records, applied, skipped = scene.plan_fill_small(x, y, z, size, size, size, mat)
            else:
                records, applied, skipped = scene.plan_fill_large(x, y, z, size, size, size, mat)
            result = {"applied": applied, "skipped": skipped,
                      "material": mat, "material_name": C.mat_name(mat)}
            if args.get("dry_run"):
                result["dry_run"] = True
                return result
            result.update(scene.append_records(records))
            return result
        if name == "list_journal":
            scene = self.scene(scene_name)
            limit = int(args.get("limit", 100))
            records = scene._records
            return {"records": len(records), "bytes": scene._journal_size or 0,
                    "corrupt_tail_offset": scene._journal_corrupt,
                    "entries": [r.to_dict() for r in records[:limit]]}
        if name == "place_sphere":
            scene = self.scene(scene_name)
            mat = C.mat_id(args.get("material"))
            if mat is None:
                raise ValueError("unknown material: %r" % args.get("material"))
            x, y, z = float(args["x"]), float(args["y"]), float(args["z"])
            radius = float(args["radius"])
            if args.get("remove"):
                records, applied, skipped = scene.plan_sphere_remove(x, y, z, radius, mat)
            else:
                records, applied, skipped = scene.plan_sphere_add(x, y, z, radius, mat)
            result = {"applied": applied, "skipped": skipped}
            if args.get("dry_run"):
                result["dry_run"] = True
                return result
            result.update(scene.append_records(records))
            return result
        if name == "set_water_source":
            scene = self.scene(scene_name)
            records, applied, skipped = scene.plan_water_source(
                int(args["x"]), int(args["y"]), int(args["z"]), not args.get("remove"))
            result = {"applied": applied, "skipped": skipped}
            if args.get("dry_run"):
                result["dry_run"] = True
                return result
            result.update(scene.append_records(records))
            return result
        if name == "get_state":
            scene = self.scene(scene_name)
            return {"state": scene.state, "path": scene.state_path}
        if name == "select_voxels":
            scene = self.scene(scene_name)
            sel = self._selection(args)
            payload = edit.collect(scene, sel)
            counts = {}
            source = payload.small if sel.scale == "small" else payload.cells
            for mat in source.values():
                key = C.mat_name(mat)
                counts[key] = counts.get(key, 0) + 1
            out = sel.to_dict()
            out["materials"] = counts
            out["filled_voxels"] = payload.count()
            return out
        if name == "transform_voxels":
            scene = self.scene(scene_name)
            sel = self._selection(args)
            op = args.get("op")
            params = {}
            if op == "translate":
                params = {"dx": int(args.get("dx", 0)), "dy": int(args.get("dy", 0)),
                          "dz": int(args.get("dz", 0))}
            elif op == "rotate":
                params = {"axis": args.get("axis", "y"),
                          "turns": int(args.get("turns", 1))}
            elif op == "mirror":
                params = {"axis": args.get("axis", "x")}
            elif op == "scale":
                params = {"factor": int(args.get("factor", 2)),
                          "anchor": args.get("anchor", "center")}
            elif op == "stamp":
                target = args.get("target")
                if not target:
                    raise ValueError("stamp needs a target")
                params = {"target": tuple(target)}
            elif op == "replace":
                mat = C.mat_id(args.get("material"))
                if mat is None:
                    raise ValueError("replace needs a known material")
                params = {"material": mat}
            elif op == "swap":
                a = C.mat_id(args.get("material"))
                b = C.mat_id(args.get("with_material"))
                if a is None or b is None:
                    raise ValueError("swap needs two known materials")
                params = {"from": a, "to": b}
            else:
                raise ValueError("unknown op: %r" % op)
            dry = bool(args.get("dry_run"))
            if op in ("replace", "swap"):
                report, _ = edit.apply_material_op(scene, sel, op, params, dry_run=dry)
            else:
                report, _ = edit.apply_transform(scene, sel, op, params,
                                                 copy=bool(args.get("copy")),
                                                 dry_run=dry)
            report["selection"] = sel.to_dict()
            return report
        if name == "measure_points":
            scene = self.scene(scene_name)
            return measure.measure(scene, tuple(args["from"]), tuple(args["to"]),
                                   scale=args.get("scale", "large"))
        if name == "check_alignment":
            scene = self.scene(scene_name)
            size = args.get("size") or [1, 1, 1]
            if isinstance(size, int):
                size = [size, size, size]
            x, y, z = int(args["x"]), int(args["y"]), int(args["z"])
            lo = (x, y, z)
            hi = (x + int(size[0]) - 1, y + int(size[1]) - 1, z + int(size[2]) - 1)
            return {"alignment": measure.align((lo, hi), args.get("scale", "large")),
                    "content": measure.check(scene, (lo, hi), args.get("scale", "large"))}
        if name == "render_view":
            scene = self.scene(scene_name)
            camera = {}
            for key in ("pos", "target"):
                if args.get(key):
                    camera[key] = list(args[key])
            if args.get("yaw") is not None:
                camera["yaw"] = args["yaw"]
            if args.get("pitch") is not None:
                camera["pitch"] = args["pitch"]
            if args.get("player"):
                camera["player"] = True
            if args.get("shot"):
                camera["shots"] = args["shot"]
            if not camera:
                raise ValueError("render needs a position, a target or --player")
            return render.render(self.root, scene.name, camera,
                                 out=args.get("out"), width=int(args.get("width", 960)),
                                 height=int(args.get("height", 540)),
                                 frames=int(args.get("frames", 64)),
                                 fov=float(args.get("fov", 70)),
                                 daytime=args.get("daytime"))
        raise ValueError("unknown tool: %s" % name)

    def _selection(self, args):
        size = args.get("size")
        if isinstance(size, int):
            size = (size, size, size)
        elif size is not None:
            size = tuple(size)
        return edit.make_selection(
            args.get("shape", "box"),
            x=args.get("x"), y=args.get("y"), z=args.get("z"),
            size=size, radius=args.get("radius"),
            height=args.get("height"), thickness=args.get("thickness", 1),
            scale=args.get("scale", "large"))

    # -- resources -----------------------------------------------------
    def resource_list(self):
        out = []
        for meta in list_scenes(self.root):
            name = meta["name"]
            out.append({
                "uri": "v2sl://scene/%s/info" % name,
                "name": "scene %s" % name,
                "description": "Summary of the scene %r" % name,
                "mimeType": "application/json",
            })
        return out

    def resource_read(self, uri):
        prefix = "v2sl://scene/"
        if not uri.startswith(prefix):
            raise ValueError("unknown resource: %s" % uri)
        rest = uri[len(prefix):]
        if rest.endswith("/info"):
            name = rest[:-len("/info")]
            return self.scene(name).info()
        raise ValueError("unknown resource: %s" % uri)

    # -- JSON-RPC ------------------------------------------------------
    def handle(self, msg):
        method = msg.get("method")
        params = msg.get("params") or {}
        mid = msg.get("id")
        if method == "initialize":
            self.client_info = params.get("clientInfo")
            return {
                "protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False},
                                  "resources": {"subscribe": False, "listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "instructions": ("Read and edit voxelRT2 saves. Coordinates are "
                                 "integers: 'large' = whole blocks, 'small' = 1/8 block. "
                                 "Edits are appended to the game's journal and applied "
                                 "by the game on its next load."),
            }
        if method in ("notifications/initialized", "initialized"):
            return None
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": self.tool_defs()}
        if method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            try:
                payload = self.call_tool(name, args)
                text = json.dumps(payload, indent=1, default=str)
                return {"content": [{"type": "text", "text": text}],
                        "structuredContent": payload,
                        "isError": False}
            except EditRefused as exc:
                text = json.dumps({"error": "refused", "problems": exc.problems},
                                  indent=1, default=str)
                return {"content": [{"type": "text", "text": text}],
                        "isError": True}
            except Exception as exc:
                text = json.dumps({"error": "%s: %s" % (type(exc).__name__, exc)},
                                  indent=1, default=str)
                return {"content": [{"type": "text", "text": text}],
                        "isError": True}
        if method == "resources/list":
            return {"resources": self.resource_list()}
        if method == "resources/read":
            payload = self.resource_read(params.get("uri", ""))
            return {"contents": [{"uri": params.get("uri", ""),
                                  "mimeType": "application/json",
                                  "text": json.dumps(payload, indent=1, default=str)}]}
        if method == "prompts/list":
            return {"prompts": []}
        if method == "completion/complete":
            return {"completion": {"values": [], "hasMore": False}}
        if mid is None:
            return None
        return {"error": {"code": -32601, "message": "method not found: %s" % method}}


def serve(root):
    server = MCPServer(root)
    stdin = sys.stdin.buffer
    stdout = sys.stdout
    while True:
        line = stdin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line.decode("utf-8"))
        except ValueError:
            _write(stdout, {"jsonrpc": "2.0", "id": None,
                            "error": {"code": -32700, "message": "parse error"}})
            continue
        if isinstance(msg, list):
            responses = []
            for item in msg:
                result = server.handle(item)
                if result is not None:
                    responses.append({"jsonrpc": "2.0", "id": item.get("id"), "result": result})
            for response in responses:
                _write(stdout, response)
            continue
        try:
            result = server.handle(msg)
        except Exception as exc:                       # pragma: no cover
            result = {"error": {"code": -32603, "message": "%s: %s" % (type(exc).__name__, exc)}}
        if msg.get("id") is None:
            continue                                  # a notification: no reply
        if result is None:
            _write(stdout, {"jsonrpc": "2.0", "id": msg.get("id"),
                            "result": {}})
            continue
        if "error" in result and isinstance(result.get("error"), dict) and "result" not in result:
            _write(stdout, {"jsonrpc": "2.0", "id": msg.get("id"), "error": result["error"]})
        else:
            _write(stdout, {"jsonrpc": "2.0", "id": msg.get("id"), "result": result})
    return 0


def _write(stream, payload):
    stream.write(json.dumps(payload, default=str) + chr(10))
    stream.flush()
