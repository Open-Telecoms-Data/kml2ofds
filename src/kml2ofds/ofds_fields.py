"""Helpers for OFDS-shaped GeoJSON properties."""

from __future__ import annotations


def ofds_reference_object(object_id: str | None, name: str | None) -> dict:
    """
    Build an id/name reference dict for GeoJSON features.

    OFDS JSON Schema rejects empty strings: omit ``id`` / ``name`` entirely when
    there is no non-blank value.
    """
    out: dict = {}
    sid = (object_id or "").strip()
    sname = (name or "").strip()
    if sid:
        out["id"] = sid
    if sname:
        out["name"] = sname
    return out


def strip_empty_strings(value):
    """
    Recursively remove keys whose values are empty strings, and drop ``""``
    entries from lists. OFDS JSON Schema disallows empty strings anywhere.
    """
    if isinstance(value, dict):
        return {
            k: strip_empty_strings(v)
            for k, v in value.items()
            if not (isinstance(v, str) and v == "")
        }
    if isinstance(value, list):
        return [
            strip_empty_strings(x)
            for x in value
            if not (isinstance(x, str) and x == "")
        ]
    return value
