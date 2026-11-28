from datetime import datetime, timezone
import json
from pathlib import Path

from .calibration import Calibration, diagnostics
from .images import save_image


def save_profile(path, chapter, minimap, candidates=(), fit=None, previous=None):
    path = Path(path)
    if not chapter.strip():
        raise ValueError("Enter a chapter name")
    old = previous or {}
    if old and old["chapter"] != chapter.strip():
        raise ValueError("Use a new profile for a different chapter")
    data = {
        "version": 1,
        "chapter": chapter.strip(),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "geometry": minimap.geometry() if minimap is not None else old.get("geometry"),
        "minimap_image": path.with_suffix(".png").name if minimap is not None else old.get("minimap_image"),
        "candidate_regions": [vars(item) for item in candidates] if minimap is not None
                             else old.get("candidate_regions", []),
        "calibrations": old.get("calibrations", {}).copy(),
        "validated_positions": old.get("validated_positions", []),
        "placement_failures": old.get("placement_failures", []),
        "strategy": old.get("strategy", {}),
    }
    if fit is not None:
        data["calibrations"][fit.camera] = diagnostics(fit)
    if minimap is not None:
        save_image(path.with_suffix(".png"), minimap.image)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)
    return data


def load_profile(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != 1 or not isinstance(data.get("chapter"), str):
        raise ValueError("Unsupported chapter profile")
    return data


def get_calibration(profile, camera):
    row = profile["calibrations"].get(camera)
    return Calibration(**row) if row else None
