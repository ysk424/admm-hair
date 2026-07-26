"""ADMM-Hair simulation recipe load / save / apply."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    from .diagnostics import PARAMETER_NAMES
except ImportError:  # standalone tests: repo root on sys.path
    from diagnostics import PARAMETER_NAMES


RECIPE_SCHEMA = "admm_hair_recipe"
RECIPE_SCHEMA_VERSION = 1
RECIPE_PARAMETER_NAMES = PARAMETER_NAMES

# Frame range and object pointers are scene state, not a recipe.
_SKIP_ON_EXPORT = frozenset({
    "start_frame", "end_frame", "hair", "body", "clothes",
    "is_baking", "runtime_status", "last_device", "last_native_version",
    "last_metrics", "verbose_diagnostics",
})


def _package_root() -> Path:
    return Path(__file__).resolve().parent


def bundled_recipes_dir() -> Path:
    return _package_root() / "recipes"


def recipe_parameters_from_settings(settings: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in RECIPE_PARAMETER_NAMES:
        value = getattr(settings, name)
        if name == "gravity":
            value = [float(component) for component in value]
        elif isinstance(value, bool):
            value = bool(value)
        elif isinstance(value, int) and not isinstance(value, bool):
            value = int(value)
        elif isinstance(value, float):
            value = float(value)
        else:
            value = str(value)
        result[name] = value
    return result


def build_recipe(
    settings: Any,
    *,
    name: str = "custom",
    description: str = "",
    addon_version: str = "",
) -> dict[str, Any]:
    clean_name = str(name or "custom").strip() or "custom"
    return {
        "schema": RECIPE_SCHEMA,
        "schema_version": RECIPE_SCHEMA_VERSION,
        "name": clean_name,
        "description": str(description or "").strip(),
        "addon_version": str(addon_version or "").strip(),
        "parameters": recipe_parameters_from_settings(settings),
    }


def validate_recipe(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("Recipe root must be a JSON object")
    schema = data.get("schema")
    if schema != RECIPE_SCHEMA:
        raise ValueError(
            f"Unsupported recipe schema {schema!r}; expected {RECIPE_SCHEMA!r}"
        )
    version = data.get("schema_version")
    if version is None:
        raise ValueError("Recipe is missing schema_version")
    try:
        version_int = int(version)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid schema_version: {version!r}") from exc
    if version_int < 1 or version_int > RECIPE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported recipe schema_version {version_int}; "
            f"this build supports 1..{RECIPE_SCHEMA_VERSION}"
        )
    parameters = data.get("parameters")
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("Recipe parameters must be a non-empty object")
    unknown = sorted(set(parameters) - set(RECIPE_PARAMETER_NAMES))
    # Allow unknown keys for forward compatibility, but require at least one known key.
    known = [key for key in RECIPE_PARAMETER_NAMES if key in parameters]
    if not known:
        raise ValueError("Recipe parameters contain no recognized ADMM settings")
    name = str(data.get("name") or "unnamed").strip() or "unnamed"
    description = str(data.get("description") or "").strip()
    addon_version = str(data.get("addon_version") or "").strip()
    return {
        "schema": RECIPE_SCHEMA,
        "schema_version": version_int,
        "name": name,
        "description": description,
        "addon_version": addon_version,
        "parameters": dict(parameters),
        "unknown_parameter_keys": unknown,
        "known_parameter_keys": known,
    }


def _coerce_property_value(settings: Any, name: str, value: Any) -> Any:
    current = getattr(settings, name)
    if name == "gravity":
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ValueError("gravity must be a length-3 array")
        return (float(value[0]), float(value[1]), float(value[2]))
    if isinstance(current, bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
            return value.strip().lower() == "true"
        raise ValueError(f"{name} must be a boolean")
    if isinstance(current, int) and not isinstance(current, bool):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return str(value)


def apply_recipe(settings: Any, recipe: dict[str, Any]) -> dict[str, Any]:
    validated = validate_recipe(recipe)
    applied: list[str] = []
    skipped: list[str] = []
    for name in RECIPE_PARAMETER_NAMES:
        if name not in validated["parameters"]:
            continue
        try:
            coerced = _coerce_property_value(settings, name, validated["parameters"][name])
            setattr(settings, name, coerced)
            applied.append(name)
        except Exception:
            skipped.append(name)
    return {
        "name": validated["name"],
        "description": validated["description"],
        "applied": applied,
        "skipped": skipped,
        "unknown": list(validated["unknown_parameter_keys"]),
    }


def save_recipe_file(path: str | Path, recipe: dict[str, Any]) -> Path:
    validated = validate_recipe(recipe)
    out = {
        "schema": validated["schema"],
        "schema_version": validated["schema_version"],
        "name": validated["name"],
        "description": validated["description"],
        "addon_version": validated["addon_version"],
        "parameters": {
            key: validated["parameters"][key]
            for key in RECIPE_PARAMETER_NAMES
            if key in validated["parameters"]
        },
    }
    # Preserve any extra known-order-independent parameters already validated as unknown
    # only if the caller intentionally included them — export strips unknowns for stability.
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(out, indent=2, sort_keys=False, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return destination


def load_recipe_file(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Recipe file not found: {source}")
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid recipe JSON: {exc}") from exc
    return validate_recipe(data)


def list_bundled_recipes() -> list[dict[str, str]]:
    directory = bundled_recipes_dir()
    if not directory.is_dir():
        return []
    recipes: list[dict[str, str]] = []
    for path in sorted(directory.glob("*.json")):
        try:
            data = load_recipe_file(path)
        except Exception:
            continue
        recipes.append({
            "id": path.stem,
            "name": str(data.get("name") or path.stem),
            "description": str(data.get("description") or ""),
            "path": str(path),
        })
    return recipes


def load_bundled_recipe(recipe_id: str) -> dict[str, Any]:
    clean = str(recipe_id or "").strip()
    if not clean or any(sep in clean for sep in ("/", "\\", "..")):
        raise ValueError(f"Invalid bundled recipe id: {recipe_id!r}")
    path = bundled_recipes_dir() / f"{clean}.json"
    return load_recipe_file(path)


def bundled_recipe_enum_items() -> list[tuple[str, str, str]]:
    items = [
        (entry["id"], entry["name"], entry["description"] or entry["name"])
        for entry in list_bundled_recipes()
    ]
    if not items:
        items = [("default", "Default", "Built-in default recipe missing from package")]
    return items
