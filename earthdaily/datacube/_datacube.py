from __future__ import annotations

from typing import Any, Callable

import geopandas as gpd
import numpy as np
import xarray as xr
from matplotlib.figure import Figure

from earthdaily.datacube._indices import add_indices
from earthdaily.datacube._masking import apply_cloud_mask
from earthdaily.datacube._operations import (
    clip_datacube,
    merge_datacubes,
    rechunk_datacube,
    select_time_range,
)
from earthdaily.datacube._temporal import temporal_aggregate, whittaker_smooth
from earthdaily.datacube._visualization import plot_band, plot_rgb, thumbnail
from earthdaily.datacube._zonal import compute_zonal_stats
from earthdaily.datacube.constants import (
    DEFAULT_AGGREGATION,
    DEFAULT_COL_WRAP,
    DEFAULT_COLORMAP,
    DEFAULT_RGB_BLUE,
    DEFAULT_RGB_GREEN,
    DEFAULT_RGB_RED,
    DEFAULT_TEMPORAL_FREQ,
    DEFAULT_TIME_INDEX,
    DEFAULT_WHITTAKER_BETA,
    DEFAULT_ZONAL_REDUCERS,
    DIM_TIME,
)
from earthdaily.datacube.models import AggregationMethod, CompatType, GroupByOption, TimeSelection


class Datacube:
    """A geospatial time series of raster bands, wrapping an ``xr.Dataset``.

    Usually created with ``client.datacube.create(...)``. The dataset has
    dimensions ``(time, y, x)``, one data variable per band, and is dask-backed:
    operations build a lazy computation, and pixels are read when the result is
    computed, plotted or written.

    A Datacube is never modified in place. Every operation (`apply_mask`,
    `clip`, `select_time`, `add_indices`, ...) returns a new Datacube, so calls
    can be chained. `zonal_stats` is the exception: it returns an
    ``xr.Dataset`` of statistics. Use `data` to reach the underlying
    ``xr.Dataset`` and `with_dataset` to wrap a dataset you changed with xarray.

    Args:
        dataset: Dataset with ``x``/``y`` spatial dimensions and, for temporal
            operations, a ``time`` dimension. Spatial operations (`clip`,
            `zonal_stats`, `crs`) need rioxarray CRS metadata.
        metadata: Free-form information carried along by every operation.
            `DatacubeService.create` stores ``items_count`` and ``engine``.

    Examples:
        >>> cube = client.datacube.create(items, assets=["red", "green", "blue", "nir", "scl"], resolution=10)
        >>> masked = cube.apply_mask(mask_band="scl", exclude_values=[3, 8, 9, 10])
        >>> ndvi = masked.add_indices(["NDVI"], R=masked.data["red"], N=masked.data["nir"])
        >>> ndvi.select_time("2024-07-01", "2024-07-31").data["NDVI"].mean("time").compute()
    """

    def __init__(self, dataset: xr.Dataset, metadata: dict[str, Any] | None = None):
        self._dataset = dataset
        self._metadata = metadata or {}

    @property
    def data(self) -> xr.Dataset:
        """The underlying ``xr.Dataset``.

        Use it for anything the Datacube methods don't cover: xarray
        operations, ``.compute()``, or ``.rio.to_raster()`` to write a GeoTIFF.
        Changes made to it in place also change this Datacube.
        """
        return self._dataset

    def _create_new(self, dataset: xr.Dataset, **metadata_updates) -> Datacube:
        new_metadata = {**self._metadata, **metadata_updates}
        return Datacube(dataset, new_metadata)

    def with_dataset(self, dataset: xr.Dataset, **metadata_updates) -> Datacube:
        """Wrap a new dataset in a Datacube that keeps this one's metadata.

        Use it to continue chaining Datacube methods after editing `data` with
        plain xarray.

        Args:
            dataset: Dataset for the new Datacube.
            **metadata_updates: Metadata entries to add or overwrite.

        Returns:
            A new Datacube holding ``dataset``.

        Examples:
            >>> scaled = cube.with_dataset(cube.data / 10000)
        """
        return self._create_new(dataset, **metadata_updates)

    def apply_mask(
        self,
        mask_band: str,
        mask_dataset: xr.Dataset | None = None,
        custom_mask_function: Callable[[xr.Dataset], xr.DataArray] | None = None,
        include_mask_band: bool = False,
        mask_statistics: bool = True,
        intersects: str | dict[str, Any] | gpd.GeoDataFrame | None = None,
        bbox: list | tuple | None = None,
        fill_value=np.nan,
        round_time: bool = False,
        clear_cover: float | None = None,
        clear_values: list[int] | None = None,
        exclude_values: list[int] | None = None,
    ) -> Datacube:
        """Mask clouds or other unwanted pixels using a mask band.

        Every data variable except the mask band gets ``fill_value`` where the
        mask rejects a pixel. Choose how the mask is built with exactly one of
        ``clear_values``, ``exclude_values`` or ``custom_mask_function``.
        Optionally adds per-time-step clear pixel statistics and drops time
        steps that are too cloudy.

        Args:
            mask_band: Name of the mask variable, e.g. ``"scl"`` for the
                Sentinel-2 scene classification. Must be in this Datacube or in
                ``mask_dataset``.
            mask_dataset: Separate dataset holding ``mask_band``, merged into
                this one before masking (on overlap, this Datacube's values win).
                Use it when the mask comes from another collection.
            custom_mask_function: Function that receives the merged dataset and
                returns a boolean ``xr.DataArray``, True for pixels to keep.
            include_mask_band: If True, keep ``mask_band`` in the result.
            mask_statistics: If True, add ``clear_pixels`` (int) and
                ``clear_percent`` (0-100) coordinates along ``time``.
            intersects: Area used to compute the statistics, as GeoJSON (dict or
                string), WKT or GeoDataFrame. Without a CRS, EPSG:4326 is
                assumed. Does not clip the data; use `clip` for that.
            bbox: Area used to compute the statistics as
                ``[min_x, min_y, max_x, max_y]`` in EPSG:4326. Takes precedence
                over ``intersects``. Does not clip the data.
            fill_value: Value written into masked pixels.
            round_time: If True, round the ``time`` coordinate to the second
                first. Useful when the mask comes from another collection whose
                timestamps differ by fractions of a second.
            clear_cover: Minimum clear percentage (0-100). Time steps below it
                are dropped. ``None`` keeps all time steps.
            clear_values: Mask values that mark clear pixels; all other values
                are masked.
            exclude_values: Mask values to mask out; all other values are kept.

        Returns:
            A new, masked Datacube.

        Raises:
            DatacubeMaskingError: If ``mask_band`` is missing, no masking mode
                is given, ``custom_mask_function`` does not return a
                DataArray, the mask has dimensions a variable lacks,
                ``round_time`` is set on a non-datetime ``time``, or
                ``clear_cover`` is set without ``mask_statistics``.

        Constraints:
            - Give one of ``clear_values``, ``exclude_values`` or
              ``custom_mask_function``. If several are given,
              ``custom_mask_function`` wins, then ``clear_values``.
            - ``clear_cover`` requires ``mask_statistics=True``.
            - ``intersects`` and ``bbox`` only affect the statistics.

        Examples:
            Sentinel-2 SCL: mask cloud shadows (3), clouds (8, 9) and cirrus
            (10), then keep acquisitions that are at least 80% clear.

            >>> masked = cube.apply_mask(mask_band="scl", exclude_values=[3, 8, 9, 10], clear_cover=80)
            >>> masked.data.clear_percent.values
        """
        masked_dataset = apply_cloud_mask(
            dataset=self._dataset,
            mask_dataset=mask_dataset,
            mask_band=mask_band,
            custom_mask_function=custom_mask_function,
            include_mask_band=include_mask_band,
            mask_statistics=mask_statistics,
            intersects=intersects,
            bbox=bbox,
            fill_value=fill_value,
            round_time=round_time,
            clear_cover=clear_cover,
            clear_values=clear_values,
            exclude_values=exclude_values,
        )
        return self._create_new(masked_dataset)

    def clip(self, geometry: str | dict[str, Any] | gpd.GeoDataFrame) -> Datacube:
        """Clip the Datacube to a geometry.

        Crops to the geometry's bounding box, then sets pixels outside the
        geometry to nodata (NaN for float data). The geometry is reprojected to
        the Datacube's CRS.

        Args:
            geometry: GeoJSON (dict or string), WKT string, GeoDataFrame,
                GeoSeries or shapely geometry. Without a CRS, EPSG:4326 is
                assumed.

        Returns:
            A new Datacube limited to the geometry.

        Raises:
            DatacubeOperationError: If the geometry does not overlap the data.
            ValueError: If ``geometry`` is not a supported type.

        Examples:
            >>> field = cube.clip("POLYGON ((-122.45 37.75, -122.4 37.75, -122.4 37.8, -122.45 37.8, -122.45 37.75))")
        """
        clipped_dataset = clip_datacube(self._dataset, geometry)
        return self._create_new(clipped_dataset)

    def merge(self, other: Datacube, compat: CompatType = "override") -> Datacube:
        """Combine this Datacube with another one.

        Variables from both are combined into one dataset. Coordinates are
        aligned with an outer join, so time steps or pixels present in only one
        Datacube are filled with NaN in the other's variables. The result keeps
        this Datacube's metadata.

        Args:
            other: Datacube to merge in, e.g. a mask or a different collection
                on the same grid.
            compat: How to handle a variable present in both. ``"override"``
                keeps this Datacube's values; ``"no_conflicts"``,
                ``"equals"``, ``"identical"``, ``"broadcast_equals"`` and
                ``"minimal"`` follow ``xarray.merge`` and raise on conflicts.

        Returns:
            A new Datacube with the variables of both.

        Raises:
            TypeError: If ``other`` is not a Datacube.
            DatacubeMergeError: If xarray cannot merge the two datasets.

        Examples:
            >>> combined = s2_cube.merge(mask_cube)
        """
        if not isinstance(other, Datacube):
            raise TypeError("Can only merge with another Datacube instance")

        merged_dataset = merge_datacubes(self._dataset, other._dataset, compat=compat)
        return self._create_new(merged_dataset)

    def select_time(
        self, start: str | None = None, end: str | None = None, time: TimeSelection | None = None
    ) -> Datacube:
        """Keep a time range or specific acquisitions.

        Either give a range with ``start`` and/or ``end``, or list acquisitions
        with ``time``. The result is sorted by time. With no argument, the
        Datacube is returned unchanged.

        Args:
            start: First date or datetime to keep, inclusive, e.g.
                ``"2024-07-01"``. ``None`` means from the first time step.
            end: Last date or datetime to keep, inclusive. A date-only value
                keeps the whole day. ``None`` means up to the last time step.
            time: One or more acquisitions to keep: a string, ``datetime`` or
                ``np.datetime64``, or a list/tuple of them. A date-only string
                (``"2024-07-05"``) keeps every acquisition on that day; a value
                with a time part must match exactly.

        Returns:
            A new Datacube with the selected time steps.

        Raises:
            DatacubeOperationError: If there is no ``time`` dimension,
                ``time`` is combined with ``start``/``end``, a value cannot be
                parsed, or nothing matches. The message lists the available
                time range.

        Constraints:
            - ``time`` cannot be combined with ``start`` or ``end``.

        Examples:
            >>> july = cube.select_time("2024-07-01", "2024-07-31")
            >>> two_dates = cube.select_time(time=["2024-07-05", "2024-07-10"])
        """
        filtered_dataset = select_time_range(self._dataset, start, end, time)
        return self._create_new(filtered_dataset)

    def rechunk(self, chunks: dict[str, Any]) -> Datacube:
        """Change the dask chunking of every variable.

        Chunking controls how much data dask loads at once. Larger spatial
        chunks with ``time: -1`` suit per-pixel time series work (e.g.
        `whittaker`); small chunks keep memory low on large areas.

        Args:
            chunks: Chunk size per dimension, as accepted by
                ``xr.Dataset.chunk``: an int, ``-1`` (whole dimension) or
                ``"auto"``, e.g. ``{"time": -1, "y": 512, "x": 512}``.

        Returns:
            A new, rechunked Datacube.

        Examples:
            >>> series_ready = cube.rechunk({"time": -1, "y": 256, "x": 256})
        """
        rechunked_dataset = rechunk_datacube(self._dataset, chunks)
        return self._create_new(rechunked_dataset)

    def plot_rgb(
        self,
        red: str = DEFAULT_RGB_RED,
        green: str = DEFAULT_RGB_GREEN,
        blue: str = DEFAULT_RGB_BLUE,
        col: str = DIM_TIME,
        col_wrap: int = DEFAULT_COL_WRAP,
        background: int | float | None = None,
        **kwargs: Any,
    ):
        """Plot a true or false color composite, one panel per time step.

        Loads the three bands. Float values are expected in 0-1 and integers in
        0-255; for raw reflectance pass ``vmax`` or ``robust=True`` to stretch.

        Args:
            red: Variable shown in the red channel.
            green: Variable shown in the green channel.
            blue: Variable shown in the blue channel.
            col: Dimension laid out as panels.
            col_wrap: Maximum panels per row (capped at the number of panels).
            background: Value that replaces NaN in the three bands, e.g. ``1``
                for a white background. ``None`` leaves NaN.
            **kwargs: Passed to ``xarray.plot.imshow``, e.g. ``vmax=0.3``,
                ``robust=True`` or ``size=4``.

        Returns:
            The ``xarray.plot.FacetGrid`` of the plot.

        Raises:
            DatacubeVisualizationError: If one of the bands is missing.

        Examples:
            >>> cube.plot_rgb(vmax=0.3)
            >>> cube.plot_rgb(red="nir", green="red", blue="green", robust=True)  # false color
        """
        return plot_rgb(self._dataset, red, green, blue, col, col_wrap, background, **kwargs)

    def plot_band(
        self,
        band: str,
        cmap: str = DEFAULT_COLORMAP,
        col: str = DIM_TIME,
        col_wrap: int = DEFAULT_COL_WRAP,
        **kwargs: Any,
    ):
        """Plot one variable, one panel per time step.

        Args:
            band: Variable to plot, e.g. ``"nir"`` or an index added with
                `add_indices` such as ``"NDVI"``.
            cmap: Matplotlib colormap name, e.g. ``"RdYlGn"`` for NDVI.
            col: Dimension laid out as panels.
            col_wrap: Maximum panels per row (capped at the number of panels).
            **kwargs: Passed to ``xarray.plot.imshow``, e.g. ``vmin=0``,
                ``vmax=1``.

        Returns:
            The ``xarray.plot.FacetGrid`` of the plot.

        Raises:
            DatacubeVisualizationError: If ``band`` is missing.

        Examples:
            >>> cube.plot_band("NDVI", cmap="RdYlGn", vmin=0, vmax=1)
        """
        return plot_band(self._dataset, band, cmap, col, col_wrap, **kwargs)

    def thumbnail(
        self,
        red: str = DEFAULT_RGB_RED,
        green: str = DEFAULT_RGB_GREEN,
        blue: str = DEFAULT_RGB_BLUE,
        time_index: int = DEFAULT_TIME_INDEX,
        **kwargs: Any,
    ) -> Figure:
        """Plot a single RGB image for a quick look.

        Args:
            red: Variable shown in the red channel.
            green: Variable shown in the green channel.
            blue: Variable shown in the blue channel.
            time_index: Position of the time step to show (0 is the first).
                Must be lower than the number of time steps.
            **kwargs: Passed to ``xarray.plot.imshow``, e.g. ``vmax=0.3``.

        Returns:
            The matplotlib Figure, e.g. to call ``savefig``.

        Raises:
            DatacubeVisualizationError: If one of the bands is missing.

        Examples:
            >>> cube.thumbnail(time_index=-1, vmax=0.3).savefig("latest.png")
        """
        return thumbnail(self._dataset, red, green, blue, time_index, **kwargs)

    def add_indices(self, indices: list[str], **kwargs: Any) -> Datacube:
        """Compute spectral indices and add them as new variables.

        Uses the spyndex catalog of spectral indices. Each index is added as a
        variable named after it (e.g. ``"NDVI"``).

        Args:
            indices: spyndex index names, case-sensitive, e.g.
                ``["NDVI", "EVI", "NDMI"]``.
            **kwargs: The spyndex input each index needs, mapped to data:
                band symbols such as ``R`` (red), ``N`` (near infrared),
                ``G``, ``B``, ``S1`` (SWIR 1), given as variables of this
                Datacube (``R=cube.data["red"]``), and constants such as
                ``L=0.5`` for SAVI. ``spyndex.indices.<NAME>.bands`` lists
                what an index needs.

        Returns:
            A new Datacube with one extra variable per index.

        Raises:
            ValueError: If ``kwargs`` or ``indices`` is empty, or spyndex fails
                (unknown index, missing input). The message lists the
                Datacube's variables and the inputs given.

        Examples:
            >>> with_ndvi = cube.add_indices(["NDVI"], R=cube.data["red"], N=cube.data["nir"])
            >>> with_evi = cube.add_indices(
            ...     ["EVI"], R=cube.data["red"], N=cube.data["nir"], B=cube.data["blue"], g=2.5, C1=6, C2=7.5, L=1
            ... )
        """
        dataset_with_indices = add_indices(self._dataset, indices, **kwargs)
        return self._create_new(dataset_with_indices)

    def zonal_stats(
        self,
        geometry: str | dict[str, Any] | gpd.GeoDataFrame,
        reducers: list[str] = DEFAULT_ZONAL_REDUCERS,
        all_touched: bool = True,
        preserve_columns: bool = True,
        lazy_load: bool = True,
    ):
        """Summarize each variable over one or more zones, per time step.

        Rasterizes the geometries onto the Datacube grid and reduces the
        pixels inside each one, ignoring NaN (e.g. masked clouds). Unlike the
        other methods, this returns an ``xr.Dataset``, not a Datacube.

        Args:
            geometry: Zones as a GeoDataFrame (one row per zone), GeoJSON
                (Feature, FeatureCollection or geometry; dict or string), WKT
                string or GeoSeries. Without a CRS, EPSG:4326 is assumed.
                Reprojected to the Datacube's CRS.
            reducers: Statistics to compute: ``"mean"``, ``"median"``,
                ``"min"``, ``"max"``, ``"sum"``, ``"std"``, ``"var"`` (NaN is
                ignored) or ``"mode"``.
            all_touched: If True, count every pixel the zone touches. If False,
                count only pixels whose center is inside the zone.
            preserve_columns: If True and ``geometry`` has attribute columns
                (e.g. a field ID), copy them to coordinates along ``feature``.
            lazy_load: If True, return a lazy result. If False, compute it now.

        Returns:
            An ``xr.Dataset`` with one variable per Datacube variable and
                dimensions ``(time, feature, zonal_statistics)``. ``feature`` has
                one entry per zone that overlaps at least one pixel, in input
                order; ``zonal_statistics`` has one entry per reducer. Along ``feature``, the
                ``geometry`` coordinate holds each zone's WKT, plus the preserved
                columns.

        Raises:
            ValueError: If no zone overlaps a pixel of the Datacube, or
                ``geometry`` is not a supported type.
            rioxarray.exceptions.NoDataInBounds: If the zones lie entirely
                outside the Datacube.

        Examples:
            >>> stats = cube.zonal_stats(fields_gdf, reducers=["mean", "std"], lazy_load=False)
            >>> stats["NDVI"].sel(zonal_statistics="mean").to_pandas()
        """
        return compute_zonal_stats(self._dataset, geometry, reducers, all_touched, preserve_columns, lazy_load)

    def whittaker(
        self, beta: float = DEFAULT_WHITTAKER_BETA, weights: np.ndarray | list | None = None, time: str = DIM_TIME
    ) -> Datacube:
        """Smooth each pixel's time series with a Whittaker filter.

        Removes noise such as residual clouds from vegetation index series and
        fills gaps: NaN observations get zero weight and receive a smoothed
        value. Every variable is smoothed, so select the ones you need first.
        The series is interpolated to daily steps,
        smoothed (third-order penalty, Eilers 2003), then sampled back at the
        original acquisition times.

        Args:
            beta: Smoothing strength (lambda). Higher is smoother; try 100 to
                10000 for vegetation indices.
            weights: Confidence of each acquisition date, e.g. its clear
                percentage. A scalar, or one value per distinct acquisition
                date in time order. ``None`` weights all dates equally.
            time: Name of the time dimension.

        Returns:
            A new Datacube with smoothed values and the same time steps.

        Raises:
            ValueError: If ``weights`` does not have one value per distinct
                acquisition date.

        Examples:
            >>> ndvi_only = cube.with_dataset(cube.data[["NDVI"]])
            >>> smooth = ndvi_only.whittaker(beta=1000)
        """
        smoothed_dataset = whittaker_smooth(self._dataset, beta, weights, time)
        return self._create_new(smoothed_dataset)

    def temporal_aggregate(
        self,
        method: AggregationMethod = DEFAULT_AGGREGATION,
        freq: str = DEFAULT_TEMPORAL_FREQ,
        groupby: GroupByOption | None = None,
    ) -> Datacube:
        """Aggregate time steps into periods, such as monthly composites.

        Args:
            method: Statistic computed per period and pixel: ``"mean"``,
                ``"median"``, ``"min"``, ``"max"``, ``"sum"``, ``"std"`` or
                ``"var"``.
            freq: Period length as a pandas offset alias: ``"1ME"`` (month,
                labeled by its last day), ``"1W"``, ``"10D"``, ``"1YE"``, ...
                Ignored when ``groupby`` is set.
            groupby: ``"time.date"`` (or ``GroupByOption.DATE``) groups by
                calendar day instead, merging acquisitions from the same day.

        Returns:
            A new Datacube with one time step per period. Periods without data
                are kept and hold NaN.

        Raises:
            DatacubeOperationError: If there is no ``time`` dimension.
            ValueError: If ``method`` or ``groupby`` is not supported.

        Examples:
            >>> monthly = cube.temporal_aggregate(method="median", freq="1ME")
            >>> daily = cube.temporal_aggregate(method="max", groupby="time.date")
        """
        aggregated_dataset = temporal_aggregate(self._dataset, method, freq, groupby)
        return self._create_new(aggregated_dataset)

    def resample(self, freq: str, method: AggregationMethod = DEFAULT_AGGREGATION) -> Datacube:
        """Aggregate time steps into periods of a given length.

        Shortcut for ``temporal_aggregate(method, freq)``.

        Args:
            freq: Period length as a pandas offset alias, e.g. ``"1W"``,
                ``"10D"``, ``"1ME"``.
            method: Statistic computed per period and pixel: ``"mean"``,
                ``"median"``, ``"min"``, ``"max"``, ``"sum"``, ``"std"`` or
                ``"var"``.

        Returns:
            A new Datacube with one time step per period.

        Raises:
            DatacubeOperationError: If there is no ``time`` dimension.
            ValueError: If ``method`` is not supported.

        Examples:
            >>> dekadal = cube.resample("10D", method="max")
        """
        resampled_dataset = temporal_aggregate(self._dataset, method, freq)
        return self._create_new(resampled_dataset)

    @property
    def bands(self) -> list[str]:
        """Names of the data variables, e.g. ``['red', 'nir', 'NDVI']``."""
        return [str(name) for name in self._dataset.data_vars]

    @property
    def timestamps(self) -> list:
        """Acquisition times in order, as ``datetime`` objects; empty without a ``time`` dimension."""
        if DIM_TIME in self._dataset.dims and len(self._dataset.time) > 0:
            return self._dataset.time.values.tolist()
        return []

    @property
    def crs(self) -> str | None:
        """Coordinate reference system as a string, e.g. ``'EPSG:32631'``.

        A dataset without CRS metadata gives the string ``'None'``.
        """
        try:
            return str(self._dataset.rio.crs)
        except Exception:
            return None

    @property
    def resolution(self) -> tuple[float, float] | None:
        """Pixel size ``(x, y)`` in CRS units (meters for UTM), or None if unknown."""
        try:
            res = self._dataset.rio.resolution()
            return (abs(res[0]), abs(res[1]))
        except Exception:
            return None

    @property
    def shape(self) -> dict[str, int]:
        """Size of each dimension, e.g. ``{'time': 12, 'y': 500, 'x': 500}``."""
        return {str(k): int(v) for k, v in self._dataset.sizes.items()}

    @property
    def extent(self) -> tuple[float, float, float, float] | None:
        """Bounds ``(min_x, min_y, max_x, max_y)`` in the Datacube's CRS, or None if unknown."""
        try:
            bounds = self._dataset.rio.bounds()
            return bounds
        except Exception:
            return None

    def info(self) -> str:
        """Summarize the Datacube: dimensions, bands, CRS, resolution, extent and time range.

        Returns:
            A multi-line summary. It is returned, not printed; ``print(cube)``
                prints the same text.
        """
        info_lines = [
            "Datacube Information:",
            f"  Dimensions: {self.shape}",
            f"  Bands: {', '.join(self.bands)}",
            f"  CRS: {self.crs}",
            f"  Resolution: {self.resolution}",
            f"  Extent: {self.extent}",
            f"  Timestamps: {len(self.timestamps)} time steps",
        ]
        if self.timestamps:
            info_lines.append(f"  Time range: {self.timestamps[0]} to {self.timestamps[-1]}")
        return "\n".join(info_lines)

    def __repr__(self) -> str:
        return f"Datacube(bands={len(self.bands)}, shape={self.shape}, crs={self.crs})"

    def __str__(self) -> str:
        return self.info()
