"""GUI-independent input parsing and presentation helpers."""
import math

FIELDS = ("initial", "lower", "upper", "fixed")


def parse_settings(raw, selected):
    result = {}
    for model_id in selected:
        controls = {}
        for name, fields in raw.get(model_id, {}).items():
            values = {}
            for field in FIELDS:
                value = fields.get(field)
                if value is None or not str(value).strip():
                    continue
                try:
                    number = float(value)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"{model_id}: {name} / {field} 必须为数字") from exc
                if not math.isfinite(number):
                    raise ValueError(f"{model_id}: {name} / {field} 必须为有限数字")
                values[field] = number
            if values:
                controls[name] = values
        if controls:
            result[model_id] = controls
    return result


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "成功" if value else "失败"
    if isinstance(value, float):
        return f"{value:.8g}" if math.isfinite(value) else "—"
    return str(value)
