from typing import Any

from pystac import Item

from earthdaily.datacube._builder import _deduplicate_items, build_datacube
from earthdaily.datacube._datacube import Datacube
from earthdaily.datacube._enrichment import RasterMetadataEnricher
from earthdaily.datacube.constants import DEFAULT_DTYPE, DEFAULT_ENGINE, DEFAULT_HREF_PATH, DEFAULT_NODATA


class DatacubeService:
    """Build datacubes from STAC items.

    Entry point of the datacube module. Get it from the client as
    ``client.datacube``, not by instantiating it: the client checks that the
    ``datacube`` extra (odc-stac, rasterio, geopandas, ...) is installed.

    Typical flow: search STAC items with ``client.platform``, pass them to
    `create`, then chain `Datacube` methods (mask, clip, indices, time
    selection, zonal statistics).

    Examples:
        >>> from earthdaily import EDSClient, EDSConfig
        >>> client = EDSClient(EDSConfig())
        >>> search = client.platform.pystac_client.search(
        ...     collections=["sentinel-2-l2a"],
        ...     bbox=[-122.5, 37.7, -122.3, 37.9],
        ...     datetime="2024-07-01/2024-07-15",
        ... )
        >>> items = list(search.items())
        >>> cube = client.datacube.create(items, assets=["red", "green", "blue", "nir"], resolution=60)
    """

    def enrich_raster_metadata(
        self,
        item: Item,
        *,
        force: bool = False,
    ) -> Item:
        """Enrich a STAC item with projection and raster band metadata read from its assets.

        Opens each GeoTIFF asset with rasterio to extract CRS, transform, shape
        and per-band information (data type, nodata, scale, offset), then writes
        these fields back into the item as ``proj:*`` and ``raster:bands``
        extension properties. Use it before `create` when items lack this
        metadata, for example items you created yourself.

        Args:
            item: STAC item to enrich. The input item is not mutated.
            force: If False, skip assets that already carry projection/raster
                metadata. If True, overwrite existing values.

        Returns:
            A new item with enriched metadata.
        """
        return RasterMetadataEnricher.enrich_item(item, force=force)

    def create(
        self,
        items: list[Item],
        assets: list[str] | dict[str, str] | None = None,
        bbox: list[float] | tuple | None = None,
        intersects: Any = None,
        dtype: str = DEFAULT_DTYPE,
        nodata: float | int | None = DEFAULT_NODATA,
        properties: bool | str | list[str] = False,
        apply_scale_offset: bool = False,
        engine: str = DEFAULT_ENGINE,
        replace_href_with: str = DEFAULT_HREF_PATH,
        deduplicate_by: list[str] | None = None,
        deduplicate_keep: str = "last",
        **kwargs,
    ) -> Datacube:
        """Load STAC items into a lazy, dask-backed `Datacube`.

        Each item becomes one step on the ``time`` dimension. Items are not
        grouped, so two items with the same acquisition date stay separate time
        steps unless you pass ``deduplicate_by``. Pixels are read only when the
        data is computed (plotting, ``.compute()``, writing to disk).

        Args:
            items: STAC items to load, typically from a ``client.platform``
                search. Must not be empty.
            assets: Assets to load as data variables. A list of asset keys
                (``["red", "nir"]``), or a dict mapping asset keys to output
                variable names (``{"B04": "red"}``). A key may carry a band
                index suffix (``"visual.1"``) for multi-band assets. ``None``
                loads every asset. Keys are checked against the first item.
            bbox: Area to load as ``[min_x, min_y, max_x, max_y]``. Interpreted
                in EPSG:4326, or in the output CRS when ``crs`` or ``epsg`` is
                passed in ``kwargs``. Ignored when ``intersects`` is given.
            intersects: Geometry of the area to load: GeoJSON (dict or string),
                WKT string, GeoDataFrame, GeoSeries, or any object with
                ``__geo_interface__`` (e.g. a shapely geometry). Geometries
                without a CRS are assumed to be EPSG:4326.
            dtype: NumPy data type of the loaded arrays.
            nodata: Fill value for pixels with no data (e.g. ``np.nan`` or
                ``-9999``). ``None`` uses the engine's default. Overrides a
                ``nodata`` passed in ``kwargs``.
            properties: STAC item properties to attach as coordinates along
                ``time``. ``True`` attaches every property found on the items,
                a string or list attaches only those. List values are stored as
                strings. ``False`` attaches none.
            apply_scale_offset: If True, convert raw values to physical units
                (e.g. reflectance) with ``value * scale + offset``, using each
                item's ``raster:bands`` metadata. Items without that metadata
                keep their raw values.
            engine: Loading engine. Only ``"odc"`` (odc-stac) is available.
            replace_href_with: Dot path to an alternate asset URL to read
                instead of the primary ``href``. The default reads the presigned
                download URL that EarthDaily items carry. Assets without that
                path keep their primary ``href`` and a warning is logged. Pass
                ``""`` to always use the primary ``href``.
            deduplicate_by: Item fields that together identify duplicate items,
                applied before loading. Each entry is ``"date"`` (acquisition
                day, YYYY-MM-DD), ``"collection_id"``, or the name of an item
                property (e.g. ``"proj:transform"``). ``None`` keeps every item.
            deduplicate_keep: Which duplicate to keep, in the order of
                ``items``: ``"first"`` or ``"last"``.
            **kwargs: Passed to ``odc.stac.load``. Common options:
                ``resolution`` (float, in output CRS units);
                ``crs`` (str, e.g. ``"EPSG:32631"``) or ``epsg`` (int, converted to ``crs``);
                ``resampling`` (str such as ``"bilinear"``, or a rasterio ``Resampling`` int);
                ``chunks`` (dict, default ``{"x": "auto", "y": "auto", "time": 1}``);
                ``pool`` (int, threads used to read metadata, e.g. ``os.cpu_count()``);
                ``fail_on_error`` (bool, default True; False skips assets that fail to load).
                ``groupby`` is fixed to ``None`` and cannot be passed.

        Returns:
            A `Datacube` whose ``data`` is an ``xr.Dataset`` with dimensions
                ``(time, y, x)`` and one data variable per asset. Latitude/longitude
                grids are renamed to ``y``/``x``.

        Raises:
            DatacubeCreationError: If ``items`` is empty, a requested asset is
                missing from the items, ``engine`` is not registered, or
                odc-stac fails to load the data.
            ValueError: If ``deduplicate_keep`` is not ``"first"`` or
                ``"last"``, ``bbox`` does not have 4 values, or ``intersects``
                is not a supported geometry type.

        Constraints:
            - ``intersects`` takes precedence over ``bbox``.
            - ``bbox`` is read in the output CRS when ``crs`` or ``epsg`` is in
              ``kwargs``, so pass projected coordinates in that case.
            - ``deduplicate_keep`` has no effect unless ``deduplicate_by`` is set.

        Examples:
            >>> cube = client.datacube.create(
            ...     items,
            ...     assets=["red", "green", "blue", "nir", "scl"],
            ...     intersects=field_geojson,
            ...     resolution=10,
            ...     crs="EPSG:32610",
            ...     deduplicate_by=["date"],
            ... )
            >>> cube.bands
            ['red', 'green', 'blue', 'nir', 'scl']
        """
        if deduplicate_by:
            items = _deduplicate_items(items, deduplicate_by, deduplicate_keep)

        dataset = build_datacube(
            items=items,
            assets=assets,
            bbox=bbox,
            intersects=intersects,
            dtype=dtype,
            nodata=nodata,
            properties=properties,
            apply_scale_offset=apply_scale_offset,
            engine=engine,
            replace_href_with=replace_href_with,
            **kwargs,
        )

        metadata = {"items_count": len(items), "engine": engine}

        return Datacube(dataset, metadata)
