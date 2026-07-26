"""Persistent ADMM frame cache and guarded Blender playback handlers."""
from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from bpy.app.handlers import persistent

from . import blender_io
from .diagnostics import settings_snapshot, stable_hash


CACHE_SCHEMA = 1
NATIVE_ABI = "0.1.0"
HEADER_PROPERTY = "admm_cache_header"
ID_PROPERTY = "admm_cache_id"
_REGISTRY: dict[str, "CacheRecord"] = {}
_MUTE_DEPTH = 0
_HANDLER_BUSY = False


def cache_directory() -> Path:
    if bpy.data.filepath:
        path = Path(bpy.path.abspath("//admm_cache"))
    else:
        path = Path(tempfile.gettempdir()) / f"admm_cache_{os.getpid()}"
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def _blend_path() -> str:
    return os.path.abspath(bpy.data.filepath) if bpy.data.filepath else ""


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_array(path: Path, values: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.ascontiguousarray(values, dtype=np.float32).tofile(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


@dataclass
class CacheRecord:
    header_path: Path
    header: dict[str, Any]
    values: np.memmap
    restore_values: np.ndarray

    @property
    def cache_id(self) -> str:
        return str(self.header["cache_id"])

    @property
    def frames(self) -> list[int]:
        return [int(frame) for frame in self.header["frames"]]

    @property
    def valid(self) -> list[bool]:
        return [bool(value) for value in self.header["valid"]]

    @property
    def point_count(self) -> int:
        return int(self.header["point_count"])

    def has_frame(self, frame: int) -> bool:
        start = int(self.header["start_frame"])
        index = int(frame) - start
        return 0 <= index < len(self.valid) and self.valid[index]

    def frame_values(self, frame: int) -> np.ndarray:
        if not self.has_frame(frame):
            raise KeyError(frame)
        index = int(frame) - int(self.header["start_frame"])
        return np.asarray(self.values[index], dtype=np.float32)


def _record_from_header(path: Path) -> CacheRecord:
    with path.open("r", encoding="utf-8") as stream:
        header = json.load(stream)
    if int(header.get("schema", -1)) != CACHE_SCHEMA:
        raise ValueError("Unsupported ADMM cache schema")
    frame_count = int(header["end_frame"]) - int(header["start_frame"]) + 1
    point_count = int(header["point_count"])
    if frame_count <= 0 or point_count <= 0:
        raise ValueError("Invalid ADMM cache dimensions")
    if len(header.get("valid", ())) != frame_count:
        raise ValueError("Invalid ADMM cache validity map")
    binary = Path(header["binary_path"])
    restore = Path(header["restore_path"])
    expected = frame_count * point_count * 3 * np.dtype(np.float32).itemsize
    if not binary.is_file() or binary.stat().st_size != expected:
        raise ValueError("ADMM cache binary is missing or truncated")
    if not restore.is_file() or restore.stat().st_size != point_count * 3 * 4:
        raise ValueError("ADMM restore binary is missing or truncated")
    values = np.memmap(binary, dtype=np.float32, mode="r", shape=(frame_count, point_count, 3))
    restore_values = np.fromfile(restore, dtype=np.float32).reshape(point_count, 3)
    return CacheRecord(path.resolve(), header, values, np.ascontiguousarray(restore_values))


def _compatible(record: CacheRecord, hair, settings=None) -> tuple[bool, str]:
    header = record.header
    if header.get("native_abi") != NATIVE_ABI:
        return False, "Native solver ABI changed"
    if header.get("blend_path", "") != _blend_path():
        return False, "Blend file changed"
    if header.get("hair_object") != hair.name or header.get("hair_data") != hair.data.name:
        return False, "Hair identity changed"
    try:
        spans = blender_io.curve_spans(hair).tolist()
    except Exception as exc:
        return False, str(exc)
    position = hair.data.attributes.get("position")
    if position is None:
        return False, "Hair position attribute is missing"
    if int(header.get("point_count", -1)) != len(position.data):
        return False, "Hair point count changed"
    if header.get("curve_spans") != spans:
        return False, "Hair strand topology changed"
    if settings is not None:
        if getattr(settings, "hair", None) != hair:
            return False, "A different Hair object is selected"
        body = getattr(settings, "body", None)
        clothes = getattr(settings, "clothes", None)
        if header.get("body_object") != (body.name if body else ""):
            return False, "Body selection changed"
        if header.get("body_data") != (body.data.name if body else ""):
            return False, "Body mesh identity changed"
        body_counts = [len(body.data.vertices), len(body.data.polygons)] if body else [0, 0]
        if header.get("body_source_counts") != body_counts:
            return False, "Body source topology changed"
        if header.get("clothes_object") != (clothes.name if clothes else ""):
            return False, "Clothes selection changed"
        if header.get("clothes_data") != (clothes.data.name if clothes else ""):
            return False, "Clothes mesh identity changed"
        clothes_counts = [len(clothes.data.vertices), len(clothes.data.polygons)] if clothes else [0, 0]
        if header.get("clothes_source_counts") != clothes_counts:
            return False, "Clothes source topology changed"
        current_hash = stable_hash(settings_snapshot(settings))
        if header.get("parameter_hash") != current_hash:
            return False, "Simulation parameters changed"
        scene = getattr(bpy.context, "scene", None)
        if scene is not None:
            current_fps = float(scene.render.fps) / max(float(scene.render.fps_base), 1.0e-8)
            if abs(float(header.get("fps", -1.0)) - current_fps) > 1.0e-8:
                return False, "Scene frame rate changed"
    return True, ""


def get_cache(hair, settings=None, *, allow_stale: bool = False) -> CacheRecord | None:
    if hair is None or hair.type != "CURVES":
        return None
    key = hair.name
    record = _REGISTRY.get(key)
    if record is None:
        raw_path = str(hair.data.get(HEADER_PROPERTY, "")).strip()
        if not raw_path:
            return None
        try:
            record = _record_from_header(Path(raw_path))
        except Exception:
            return None
        _REGISTRY[key] = record
    compatible, _reason = _compatible(record, hair, settings)
    if compatible or allow_stale:
        return record
    return None


def cache_status(hair, settings) -> tuple[str, str, int, int]:
    if hair is None or hair.type != "CURVES":
        return "MISSING", "Select Hair", 0, 0
    raw_path = str(hair.data.get(HEADER_PROPERTY, "")).strip()
    if not raw_path:
        return "MISSING", "No cache", 0, 0
    try:
        record = _REGISTRY.get(hair.name) or _record_from_header(Path(raw_path))
        _REGISTRY[hair.name] = record
    except Exception as exc:
        return "ERROR", f"Cache error: {exc}", 0, 0
    compatible, reason = _compatible(record, hair, settings)
    count = sum(record.valid)
    total = len(record.valid)
    if not compatible:
        return "STALE", f"Stale: {reason}", count, total
    if count == total:
        return "VALID", f"Valid: {count}/{total} frames", count, total
    return "PARTIAL", f"Partial: {count}/{total} frames", count, total


class CacheWriter:
    def __init__(self, hair, identity: dict[str, Any], restore_values: np.ndarray):
        self.identity = identity
        self.cache_id = stable_hash(identity)[:24]
        directory = cache_directory()
        self.header_path = directory / f"{self.cache_id}.json"
        self.binary_path = directory / f"{self.cache_id}.bin"
        self.restore_path = directory / f"{self.cache_id}.restore.bin"
        start = int(identity["start_frame"])
        end = int(identity["end_frame"])
        point_count = int(identity["point_count"])
        frame_count = end - start + 1
        if frame_count <= 0:
            raise ValueError("Start Frame must not exceed End Frame")
        with self.binary_path.open("wb") as stream:
            stream.truncate(frame_count * point_count * 3 * 4)
        _atomic_array(self.restore_path, restore_values)
        self.values = np.memmap(
            self.binary_path, dtype=np.float32, mode="r+",
            shape=(frame_count, point_count, 3),
        )
        self.header: dict[str, Any] = {
            "schema": CACHE_SCHEMA,
            "native_abi": NATIVE_ABI,
            "cache_id": self.cache_id,
            **identity,
            "binary_path": str(self.binary_path),
            "restore_path": str(self.restore_path),
            "frames": list(range(start, end + 1)),
            "valid": [False] * frame_count,
            "diagnostics": {},
            "status": "partial",
        }
        _atomic_json(self.header_path, self.header)
        hair.data[HEADER_PROPERTY] = str(self.header_path)
        hair.data[ID_PROPERTY] = self.cache_id
        _REGISTRY.pop(hair.name, None)

    def write_frame(self, frame: int, values: np.ndarray, diagnostics: dict[str, Any]) -> None:
        index = int(frame) - int(self.header["start_frame"])
        array = np.ascontiguousarray(values, dtype=np.float32)
        if not 0 <= index < len(self.header["valid"]):
            raise ValueError(f"Frame {frame} lies outside this cache")
        if array.shape != (int(self.header["point_count"]), 3):
            raise ValueError("Cache frame has an unexpected point shape")
        if not np.isfinite(array).all():
            raise ValueError("Refusing to cache NaN or Inf")
        self.values[index] = array
        self.values.flush()
        self.header["diagnostics"][str(int(frame))] = diagnostics
        self.header["valid"][index] = True
        _atomic_json(self.header_path, self.header)

    def close(self, *, complete: bool) -> CacheRecord:
        self.values.flush()
        self.header["status"] = "valid" if complete and all(self.header["valid"]) else "partial"
        _atomic_json(self.header_path, self.header)
        record = _record_from_header(self.header_path)
        _REGISTRY[self.header["hair_object"]] = record
        return record


def build_identity(hair, body, clothes, settings, topology_signature: str,
                   rest_world_checksum: str, fps: float) -> dict[str, Any]:
    snapshot = settings_snapshot(settings)
    return {
        "schema": CACHE_SCHEMA,
        "native_abi": NATIVE_ABI,
        "blend_path": _blend_path(),
        "hair_object": hair.name,
        "hair_data": hair.data.name,
        "body_object": body.name,
        "body_data": body.data.name,
        "body_source_counts": [len(body.data.vertices), len(body.data.polygons)],
        "clothes_object": clothes.name if clothes else "",
        "clothes_data": clothes.data.name if clothes else "",
        "clothes_source_counts": (
            [len(clothes.data.vertices), len(clothes.data.polygons)] if clothes else [0, 0]
        ),
        "start_frame": int(settings.start_frame),
        "end_frame": int(settings.end_frame),
        "fps": float(fps),
        "point_count": len(hair.data.attributes["position"].data),
        "curve_spans": blender_io.curve_spans(hair).tolist(),
        "topology_signature": topology_signature,
        "rest_world_checksum": rest_world_checksum,
        "parameter_snapshot": snapshot,
        "parameter_hash": stable_hash(snapshot),
    }


def clear_cache(hair) -> bool:
    if hair is None or hair.type != "CURVES":
        return False
    record = get_cache(hair, allow_stale=True)
    if record is not None:
        try:
            blender_io.write_local_points(hair, record.restore_values)
        except Exception:
            pass
        targets = [record.header_path, Path(record.header["binary_path"]), Path(record.header["restore_path"])]
        del record.values
        for target in targets:
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pass
    _REGISTRY.pop(hair.name, None)
    for key in (HEADER_PROPERTY, ID_PROPERTY):
        try:
            del hair.data[key]
        except Exception:
            pass
    blender_io.force_viewport_refresh()
    return record is not None


def apply_frame(record: CacheRecord, hair, frame: int) -> bool:
    if not record.has_frame(frame):
        return False
    blender_io.write_local_points(hair, record.frame_values(frame))
    return True


@contextmanager
def muted_handlers():
    global _MUTE_DEPTH
    _MUTE_DEPTH += 1
    try:
        yield
    finally:
        _MUTE_DEPTH = max(0, _MUTE_DEPTH - 1)


@persistent
def _frame_change_pre(_scene, _depsgraph=None):
    global _HANDLER_BUSY
    if _MUTE_DEPTH or _HANDLER_BUSY:
        return
    _HANDLER_BUSY = True
    try:
        for key, record in tuple(_REGISTRY.items()):
            hair = bpy.data.objects.get(key)
            if hair is None:
                _REGISTRY.pop(key, None)
                continue
            try:
                compatible, _reason = _compatible(record, hair, None)
                if compatible:
                    blender_io.write_local_points(hair, record.restore_values)
            except Exception:
                continue
    finally:
        _HANDLER_BUSY = False


@persistent
def _frame_change_post(scene, _depsgraph=None):
    global _HANDLER_BUSY
    if _MUTE_DEPTH or _HANDLER_BUSY:
        return
    _HANDLER_BUSY = True
    try:
        for key, record in tuple(_REGISTRY.items()):
            hair = bpy.data.objects.get(key)
            if hair is None:
                _REGISTRY.pop(key, None)
                continue
            try:
                compatible, _reason = _compatible(record, hair, getattr(scene, "admm_settings", None))
                if compatible:
                    apply_frame(record, hair, int(scene.frame_current))
            except Exception:
                continue
        blender_io.force_viewport_refresh()
    finally:
        _HANDLER_BUSY = False


@persistent
def _load_pre(_dummy):
    _REGISTRY.clear()


@persistent
def _load_post(_dummy):
    _REGISTRY.clear()
    for hair in bpy.data.objects:
        if hair.type == "CURVES" and str(hair.data.get(HEADER_PROPERTY, "")).strip():
            get_cache(hair, getattr(bpy.context.scene, "admm_settings", None))


def _deferred_load_post():
    """Scan the open file after add-on registration releases restricted data."""
    _load_post(None)
    return None


def register_handlers() -> None:
    for handlers, function in (
        (bpy.app.handlers.frame_change_pre, _frame_change_pre),
        (bpy.app.handlers.frame_change_post, _frame_change_post),
        (bpy.app.handlers.load_pre, _load_pre),
        (bpy.app.handlers.load_post, _load_post),
    ):
        if function not in handlers:
            handlers.append(function)
    if not bpy.app.timers.is_registered(_deferred_load_post):
        bpy.app.timers.register(_deferred_load_post, first_interval=0.0)


def unregister_handlers() -> None:
    if bpy.app.timers.is_registered(_deferred_load_post):
        bpy.app.timers.unregister(_deferred_load_post)
    for handlers, function in (
        (bpy.app.handlers.frame_change_pre, _frame_change_pre),
        (bpy.app.handlers.frame_change_post, _frame_change_post),
        (bpy.app.handlers.load_pre, _load_pre),
        (bpy.app.handlers.load_post, _load_post),
    ):
        while function in handlers:
            handlers.remove(function)
    for key, record in tuple(_REGISTRY.items()):
        hair = bpy.data.objects.get(key)
        if hair is not None:
            try:
                blender_io.write_local_points(hair, record.restore_values)
            except Exception:
                pass
    _REGISTRY.clear()
    blender_io.force_viewport_refresh()
