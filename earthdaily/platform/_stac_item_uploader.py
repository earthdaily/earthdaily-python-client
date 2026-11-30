from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Union

from pystac import Item

from earthdaily._eds_logging import LoggerConfig
from earthdaily._uploader import HttpUploader

logger = LoggerConfig(logger_name=__name__).get_logger()

MAX_SINGLE_PUT_BYTES = 5 * 1024**3


class ItemUploader:
    """
    Uploader for assets of STAC Items created or updated through the platform API.
    """

    def __init__(self, max_workers: int = 3):
        """
        Initialize the ItemUploader.

        Args:
            max_workers: Maximum number of concurrent uploads

        Raises:
            ValueError: If max_workers is not a positive integer
        """
        if max_workers <= 0:
            raise ValueError(f"max_workers must be a positive integer, got {max_workers}")
        self.max_workers = max_workers

    def upload_assets(
        self,
        item: Union[Item, dict[str, Any]],
        asset_files: dict[str, Union[str, Path]],
        quiet: bool = False,
        continue_on_error: bool = False,
    ) -> dict[str, Path]:
        """
        Upload local files to the presigned upload URLs of a STAC Item's assets.

        All assets are checked before any upload starts, so a missing file or asset fails
        without uploading anything unless continue_on_error is True.

        Args:
            item: PySTAC Item or dictionary returned by create_item or update_item
            asset_files: Mapping of asset key to the local file to upload for that asset
            quiet: Whether to suppress progress bars
            continue_on_error: If True, skip assets that can't be uploaded and upload the rest

        Returns:
            Dict mapping asset keys to uploaded file paths
        """
        if isinstance(item, Item):
            item_dict = item.to_dict(transform_hrefs=False)
        elif isinstance(item, dict):
            item_dict = item
        else:
            raise TypeError(
                "Item must be the PySTAC Item or dictionary returned by create_item or update_item, "
                f"got {type(item).__name__}"
            )

        assets = item_dict.get("assets") or {}

        upload_tasks = []
        for key, file_path in asset_files.items():
            try:
                upload_url = self._get_upload_href(assets, key)
                path = self._check_file(Path(file_path))
            except (ValueError, FileNotFoundError) as e:
                if not continue_on_error:
                    raise
                logger.warning(f"Skipping asset '{key}': {e}")
                continue
            upload_tasks.append((key, upload_url, path))

        if not upload_tasks:
            logger.warning("No assets found to upload")
            return {}

        uploader = HttpUploader(quiet=quiet, continue_on_error=continue_on_error)

        results = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_task = {
                executor.submit(uploader.upload_file, path, upload_url): (key, path)
                for key, upload_url, path in upload_tasks
            }
            for future in as_completed(future_to_task):
                key, path = future_to_task[future]
                try:
                    if future.result():
                        results[key] = path
                except Exception as e:
                    if not continue_on_error:
                        # Don't start queued uploads; uploads already running finish before this raises
                        executor.shutdown(wait=False, cancel_futures=True)
                        raise
                    logger.warning(f"Error uploading asset '{key}': {e}")

        return results

    @staticmethod
    def _get_upload_href(assets: dict[str, Any], key: str) -> str:
        if key not in assets:
            raise ValueError(f"Asset key '{key}' not found in item")
        alternate = assets[key].get("alternate") or {}
        upload_href = (alternate.get("upload") or {}).get("href")
        if not upload_href:
            raise ValueError(
                f"Asset '{key}' has no upload URL. Upload URLs are only returned by create_item and update_item, "
                "for assets sent with a bare file name as their href (e.g. 'scene.tif')."
            )
        return upload_href

    @staticmethod
    def _check_file(file_path: Path) -> Path:
        if not file_path.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")
        if file_path.stat().st_size > MAX_SINGLE_PUT_BYTES:
            raise ValueError(f"File {file_path} exceeds the maximum upload size of {MAX_SINGLE_PUT_BYTES} bytes")
        return file_path
