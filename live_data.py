"""Small server-side clients for current weather and traffic conditions.

Weather is supplied by Open-Meteo. Traffic is optional and uses the TomTom
Flow Segment Data API when ``TOMTOM_API_KEY`` is set. Results are cached for
one minute per segment to avoid repeated provider calls from the form.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from math import asin, cos, radians, sin, sqrt
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


CACHE_TTL_SECONDS = 60
HTTP_TIMEOUT_SECONDS = 8
_cache: dict[str, tuple[float, dict]] = {}
_cache_lock = threading.Lock()


class ProviderError(RuntimeError):
    """A live data provider did not return usable data."""


def _get_json(url: str) -> dict:
    request = Request(url, headers={"User-Agent": "TrafficIntelligence/1.0"})
    try:
        with urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise ProviderError("The data provider could not be reached.") from exc
    if not isinstance(payload, dict):
        raise ProviderError("The data provider returned an unexpected response.")
    return payload


def _weather(lat: float, lon: float) -> dict:
    params = urlencode(
        {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,rain",
            "temperature_unit": "celsius",
            "precipitation_unit": "mm",
            "timezone": "Asia/Kolkata",
        }
    )
    payload = _get_json(f"https://api.open-meteo.com/v1/forecast?{params}")
    current = payload.get("current") or {}
    temperature = current.get("temperature_2m")
    rain = current.get("rain")
    valid_time = current.get("time")
    if temperature is None or rain is None or not valid_time:
        raise ProviderError("Weather data is missing required fields.")
    return {
        "available": True,
        "provider": "Open-Meteo",
        "valid_at": valid_time,
        "temperature_c": float(temperature),
        "rain_mm": float(rain),
        "note": "Current weather model values; rainfall covers the provider's current interval.",
    }


def _haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    earth_radius_m = 6_371_000
    d_lat = radians(lat2 - lat1)
    d_lon = radians(lon2 - lon1)
    value = (
        sin(d_lat / 2) ** 2
        + cos(radians(lat1)) * cos(radians(lat2)) * sin(d_lon / 2) ** 2
    )
    return earth_radius_m * 2 * asin(sqrt(value))


def _traffic(lat: float, lon: float) -> dict:
    api_key = os.environ.get("TOMTOM_API_KEY", "").strip()
    if not api_key:
        return {
            "available": False,
            "provider": "TomTom",
            "message": "Add TOMTOM_API_KEY to enable live traffic speed.",
        }

    params = urlencode({"key": api_key, "point": f"{lat},{lon}", "unit": "kmph"})
    url = (
        "https://api.tomtom.com/traffic/services/4/flowSegmentData/"
        f"absolute/10/json?{params}"
    )
    payload = _get_json(url)
    flow = payload.get("flowSegmentData") or {}
    current_speed = flow.get("currentSpeed")
    if current_speed is None:
        raise ProviderError("Traffic data is missing current speed.")

    coordinates = (flow.get("coordinates") or {}).get("coordinate") or []
    if isinstance(coordinates, dict):
        coordinates = [coordinates]
    valid_coordinates = [
        point
        for point in coordinates
        if isinstance(point, dict)
        and point.get("latitude") is not None
        and point.get("longitude") is not None
    ]
    matched_distance = (
        min(
            _haversine_meters(
                lat,
                lon,
                float(point["latitude"]),
                float(point["longitude"]),
            )
            for point in valid_coordinates
        )
        if valid_coordinates
        else None
    )
    return {
        "available": True,
        "provider": "TomTom Traffic Flow",
        "speed_kmh": float(current_speed),
        "free_flow_speed_kmh": float(flow["freeFlowSpeed"])
        if flow.get("freeFlowSpeed") is not None
        else None,
        "confidence": float(flow["confidence"])
        if flow.get("confidence") is not None
        else None,
        "road_closure": bool(flow["roadClosure"])
        if flow.get("roadClosure") is not None
        else None,
        "matched_distance_m": round(matched_distance, 1)
        if matched_distance is not None
        else None,
        "note": "Speed is for the nearest road fragment; the segment-to-road mapping is not verified.",
    }


def get_current_conditions(segment_id: str, lat: float, lon: float) -> dict:
    """Get cached current conditions for a segment, allowing partial results."""
    now = time.monotonic()
    with _cache_lock:
        cached = _cache.get(segment_id)
        if cached and now - cached[0] < CACHE_TTL_SECONDS:
            return {**cached[1], "cached": True}

    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        weather = _weather(lat, lon)
    except ProviderError as exc:
        weather = {"available": False, "provider": "Open-Meteo", "message": str(exc)}
    try:
        traffic = _traffic(lat, lon)
    except ProviderError as exc:
        traffic = {"available": False, "provider": "TomTom", "message": str(exc)}

    result = {
        "segment_id": segment_id,
        "fetched_at": fetched_at,
        "cached": False,
        "weather": weather,
        "traffic": traffic,
    }
    with _cache_lock:
        _cache[segment_id] = (now, result)
    return result
