import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from earthdaily.platform._stac_item import StacItemService

UPLOAD_URL = "https://bucket.s3.amazonaws.com/acct/col/2024/01/01/item/_API/data.bin?X-Amz-Signature=abc"


def build_item(assets: dict) -> dict:
    return {
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "item",
        "collection": "col",
        "geometry": {"type": "Point", "coordinates": [0, 0]},
        "bbox": [0, 0, 0, 0],
        "properties": {"datetime": "2024-01-01T00:00:00Z"},
        "links": [],
        "assets": assets,
    }


class TestStacItemServiceUploadAssets(unittest.TestCase):
    def setUp(self):
        self.mock_api_requester = Mock()
        self.mock_api_requester.base_url = "https://api.example.com"
        self.stac_item_service = StacItemService(self.mock_api_requester)
        self.created_item = build_item(
            {
                "data": {
                    "href": "s3://bucket/acct/col/2024/01/01/item/_API/data.bin",
                    "alternate": {"upload": {"href": UPLOAD_URL}},
                }
            }
        )

    @patch("earthdaily.platform._stac_item.ItemUploader")
    def test_upload_assets_default_options(self, mock_uploader_cls):
        mock_uploader_cls.return_value.upload_assets.return_value = {"data": Path("data.bin")}

        result = self.stac_item_service.upload_assets(self.created_item, {"data": "data.bin"})

        self.assertEqual(result, {"data": Path("data.bin")})
        mock_uploader_cls.assert_called_once_with(max_workers=3)
        mock_uploader_cls.return_value.upload_assets.assert_called_once_with(
            item=self.created_item, asset_files={"data": "data.bin"}, quiet=False, continue_on_error=True
        )
        self.mock_api_requester.send_request.assert_not_called()

    @patch("earthdaily.platform._stac_item.ItemUploader")
    def test_upload_assets_passes_options_to_uploader(self, mock_uploader_cls):
        self.stac_item_service.upload_assets(
            self.created_item, {"data": "data.bin"}, max_workers=7, quiet=True, continue_on_error=False
        )

        mock_uploader_cls.assert_called_once_with(max_workers=7)
        mock_uploader_cls.return_value.upload_assets.assert_called_once_with(
            item=self.created_item, asset_files={"data": "data.bin"}, quiet=True, continue_on_error=False
        )

    @patch("requests.put")
    def test_create_item_then_upload(self, mock_put):
        """The item returned by create_item can be passed straight to upload_assets."""
        mock_put.return_value = Mock(spec=requests.Response, status_code=200)
        self.mock_api_requester.send_request.return_value.status_code = 201
        self.mock_api_requester.send_request.return_value.body = self.created_item

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.bin"
            path.write_bytes(b"data")
            item = self.stac_item_service.create_item(
                "col", build_item({"data": {"href": "data.bin", "type": "image/tiff"}}), return_format="pystac"
            )
            result = self.stac_item_service.upload_assets(item, {"data": path}, quiet=True)

        self.assertEqual(result, {"data": path})
        self.assertEqual(mock_put.call_args.args, (UPLOAD_URL,))


if __name__ == "__main__":
    unittest.main()
