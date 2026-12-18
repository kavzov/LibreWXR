# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
from typing import Any, Literal

from pydantic import BaseModel, Field


class AlertProperties(BaseModel):
    title: str
    severity: str
    time: int | None
    expires: int | None
    description: str
    regions: list[str]
    uri: str


class GeoJSONFeature(BaseModel):
    type: str = "Feature"
    properties: AlertProperties
    geometry: dict[str, Any] | None


class AlertsResponse(BaseModel):
    type: str = "FeatureCollection"
    features: list[GeoJSONFeature]


class StormCellProperties(BaseModel):
    area_km2: float
    max_dbz: float
    motion_speed_kmh: float | None
    motion_heading_deg: float | None
    region: str


class StormCellFeature(BaseModel):
    type: Literal["Feature"] = "Feature"
    properties: StormCellProperties
    geometry: dict


class StormCellsResponse(BaseModel):
    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[StormCellFeature]
    generated_at: int | None = None
    detected_at: int | None = None


class StormCellsData(BaseModel):
    generated_at: int | None
    detected_at: int | None = None
    cells: list[dict]


class LightningProperties(BaseModel):
    utc: str
    energy: float
    satellite: str


class LightningFeature(BaseModel):
    type: Literal["Feature"] = "Feature"
    properties: LightningProperties
    geometry: dict


class LightningResponse(BaseModel):
    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[LightningFeature]


class RadarTimestamp(BaseModel):
    time: int
    path: str
    version: str


class ColorScheme(BaseModel):
    id: int
    name: str


class RadarAnimationData(BaseModel):
    substeps: int
    past: list[RadarTimestamp]
    nowcast: list[RadarTimestamp]


class RadarMotionData(BaseModel):
    path_template: str
    encoding: str
    vector_scale: float
    vector_offset: int
    max_interval_seconds: int


class RadarDataValue(BaseModel):
    """How a radar data tile's R byte maps to reflectivity."""

    # dBZ = R * dbz_scale + dbz_offset; R = 0 is dry (below the noise floor).
    encoding: Literal["uint8-n0q"] = "uint8-n0q"
    dbz_scale: float
    dbz_offset: float
    noise_floor_dbz: float


class RadarDataFrame(BaseModel):
    time: int
    frame: str
    period: Literal["past", "nowcast"]


class RadarDataMotion(BaseModel):
    """Motion tiles between neighbouring data frames (stage R3).

    R and G: displacement from ``frame0`` to ``frame1`` in pixels of a
    ``unit_tile_size`` data tile of the same zoom (+x east, +y south),
    ``(byte - bias) * scale``; A = 0 where the motion is unknown.
    """

    url_template: str
    tile_size: int
    unit_tile_size: int
    encoding: Literal["int8-rg"] = "int8-rg"
    scale: float
    bias: int
    minimum: float
    maximum: float
    nodata: Literal["alpha-zero"] = "alpha-zero"
    components: list[str] = Field(default_factory=lambda: ["dx", "dy"])


class RadarDataTiles(BaseModel):
    """Numeric radar tiles (additive; see docs/radar-data-tiles.md)."""

    format_version: int
    url_template: str
    palette_url_template: str
    tile_size: int
    min_zoom: int
    max_zoom: int
    value: RadarDataValue
    flags: dict[str, int]
    # 1: satellite/model flags on every valid pixel (radar coverage mask).
    content_revision: int = 0
    nodata: Literal["alpha-zero"] = "alpha-zero"
    # Display calibration already applied to satellite (RRQPE) pixels.
    rrqpe_dbz_offset: float
    frames: list[RadarDataFrame]
    motion: RadarDataMotion | None = None


class RadarData(BaseModel):
    past: list[RadarTimestamp]
    nowcast: list[RadarTimestamp]
    animation: RadarAnimationData | None = None
    motion: RadarMotionData | None = None
    data: RadarDataTiles | None = None
    colorSchemes: list[ColorScheme]


class SatelliteData(BaseModel):
    infrared: list[RadarTimestamp]
    lw_exact: str | None = None


class WeatherMapsResponse(BaseModel):
    version: str
    generated: int
    host: str
    radar: RadarData
    satellite: SatelliteData


class WeatherPaletteStop(BaseModel):
    value: float
    color: str


class WeatherPaletteInfo(BaseModel):
    id: str
    display_name: str
    unit: str
    minimum: float
    maximum: float
    below_color: str
    above_color: str
    nodata_color: str
    opacity: float
    stops: list[WeatherPaletteStop]


class WeatherFieldInfo(BaseModel):
    id: str
    display_name: str
    unit: str
    palette_ids: list[str]


class WeatherDataFieldEncoding(BaseModel):
    """How to turn one numeric data tile's RGBA bytes into physical values."""

    id: str
    unit: str
    kind: Literal["scalar", "vector"]
    # "uint16-rg": physical = (R * 256 + G - bias) * scale + offset
    # "int8-rg":   u = (R - bias) * scale, v = (G - bias) * scale
    encoding: Literal["uint16-rg", "int8-rg"]
    scale: float
    offset: float
    bias: int
    minimum: float
    maximum: float
    nodata: Literal["alpha-zero"] = "alpha-zero"
    components: list[str] = Field(default_factory=list)


class WeatherDataGlobalTexture(BaseModel):
    """One equirectangular image per field and valid time for low zooms."""

    url_template: str
    projection: Literal["equirectangular"] = "equirectangular"
    width: int
    height: int
    pixel_size: float
    west: float
    north: float
    east: float
    south: float
    # Texel centres sit at cell centres: lon = west + (col + 0.5) * pixel_size.
    pixel_registration: Literal["area"] = "area"
    max_zoom: int


class WeatherMetadataResponse(BaseModel):
    active_model_run: str | None
    model_version: str
    generated: int
    stale: bool
    attribution: str
    fields: list[WeatherFieldInfo]
    available_timestamps: list[int]
    default_timestamp: int | None
    palette_ids: list[str]
    palettes: list[WeatherPaletteInfo]
    tile_url_template: str
    point_url_template: str
    sizes: list[int]
    formats: list[str]
    min_zoom: int
    max_zoom: int
    # Numeric data tiles (additive; see docs/global-weather-fields.md).
    data_format_version: int | None = None
    data_run: str | None = None
    data_url_template: str | None = None
    data_tile_size: int | None = None
    data_min_zoom: int | None = None
    data_max_zoom: int | None = None
    data_timestamps: list[int] = Field(default_factory=list)
    data_fields: list[WeatherDataFieldEncoding] = Field(default_factory=list)
    data_global: WeatherDataGlobalTexture | None = None


class WeatherPointResponse(BaseModel):
    field: str
    timestamp: int
    latitude: float
    longitude: float
    value: float | None
    unit: str
    active_model_run: str | None
    stale: bool


class RadarPointNowcastFrame(BaseModel):
    # Actual source time for observations; time remains the animation slot.
    observation_time: int | None = None
    time: int
    minutes_offset: int
    period: Literal["observed", "forecast"]
    coverage: Literal["in_range", "out_of_range"]
    region: str | None
    sample_count: int
    wet_pixel_count: int
    wet_fraction: float | None
    max_dbz: float | None
    max_rate_mmh: float | None
    sample_cell_distance_km: float | None = None
    blend_weight: float


class RadarPointNowcastSource(BaseModel):
    """The region that answers a point-nowcast request and what it observes."""

    region: str
    type: Literal["radar", "satellite"]
    # Coarser axis of the region's native cell at the requested latitude.
    grid_spacing_km: float
    # Fixed offset between source data time and frame time (RRQPE: 1800).
    nominal_lag_seconds: int | None = None
    attribution: str | None = None


class RadarPointNowcastResponse(BaseModel):
    generated: int
    latitude: float
    longitude: float
    radius_km: float
    noise_floor_dbz: float
    latest_observation_time: int | None
    latest_age_seconds: int | None
    stale: bool
    history_minutes_available: int
    forecast_minutes_available: int
    # None unless at least one frame carries in-range data for the point.
    source: RadarPointNowcastSource | None = None
    frames: list[RadarPointNowcastFrame]
