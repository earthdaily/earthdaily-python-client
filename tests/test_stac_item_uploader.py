import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pystac
import requests

from earthdaily.platform._stac_item_uploader import ItemUploader

UPLOAD_URL = "https://bucket.s3.amazonaws.com/acct/col/2024/01/01/item/_API/data.bin?X-Amz-Signature=abc"
NOTES_UPLOAD_URL = "https://bucket.s3.amazonaws.com/acct/col/2024/01/01/item/_API/notes.txt?X-Amz-Signature=def"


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


def upload_asset(filename: str, upload_url: str) -> dict:
    return {
        "href": f"s3://bucket/acct/col/2024/01/01/item/_API/{filename}",
        "file:size": 0,
        "file:local_path": filename,
        "alternate": {"upload": {"href": upload_url, "title": "Upload via HTTP PUT (max 5 GB)"}},
    }


def response(status_code: int, text: str = "") -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp._content = text.encode()
    return resp


class TestItemUploader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_dir = Path(self.tmp.name)
        self.data_file = self.tmp_dir / "data.bin"
        self.data_file.write_bytes(b"0123456789" * 1000)
        self.notes_file = self.tmp_dir / "notes.txt"
        self.notes_file.write_text("notes\n")
        self.item = build_item(
            {
                "data": upload_asset("data.bin", UPLOAD_URL),
                "notes": upload_asset("notes.txt", NOTES_UPLOAD_URL),
                "external": {"href": "https://example.com/external.json", "type": "application/json"},
            }
        )
        self.uploader = ItemUploader()

        put_patcher = patch("requests.put", return_value=response(200))
        self.mock_put = put_patcher.start()
        self.addCleanup(put_patcher.stop)

    def test_uploads_file_to_upload_url(self):
        result = self.uploader.upload_assets(self.item, {"data": self.data_file}, quiet=True)

        self.assertEqual(result, {"data": self.data_file})
        self.mock_put.assert_called_once()
        self.assertEqual(self.mock_put.call_args.args, (UPLOAD_URL,))
        self.assertEqual(self.mock_put.call_args.kwargs["data"], self.data_file.read_bytes())

    def test_uploads_multiple_assets(self):
        result = self.uploader.upload_assets(
            self.item, {"data": self.data_file, "notes": str(self.notes_file)}, quiet=True
        )

        self.assertEqual(result, {"data": self.data_file, "notes": self.notes_file})
        self.assertEqual({c.args[0] for c in self.mock_put.call_args_list}, {UPLOAD_URL, NOTES_UPLOAD_URL})

    def test_accepts_pystac_item(self):
        item = pystac.Item.from_dict(self.item)

        result = self.uploader.upload_assets(item, {"data": self.data_file}, quiet=True)

        self.assertEqual(result, {"data": self.data_file})
        self.assertEqual(self.mock_put.call_args.args, (UPLOAD_URL,))

    def test_rejects_non_positive_max_workers(self):
        with self.assertRaisesRegex(ValueError, "max_workers must be a positive integer, got 0"):
            ItemUploader(max_workers=0)

    def test_rejects_unsupported_item_type(self):
        with self.assertRaises(TypeError):
            self.uploader.upload_assets("col/item", {"data": self.data_file})  # type: ignore[arg-type]

    def test_missing_asset_key_raises_before_uploading(self):
        with self.assertRaisesRegex(ValueError, "'missing' not found"):
            self.uploader.upload_assets(self.item, {"data": self.data_file, "missing": self.data_file}, quiet=True)
        self.mock_put.assert_not_called()

    def test_asset_without_upload_url_raises(self):
        with self.assertRaisesRegex(ValueError, "'external' has no upload URL"):
            self.uploader.upload_assets(self.item, {"external": self.data_file}, quiet=True)
        self.mock_put.assert_not_called()

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            self.uploader.upload_assets(self.item, {"data": self.tmp_dir / "nope.bin"}, quiet=True)
        self.mock_put.assert_not_called()

    def test_directory_is_not_a_file(self):
        with self.assertRaises(FileNotFoundError):
            self.uploader.upload_assets(self.item, {"data": self.tmp_dir}, quiet=True)

    def test_file_over_single_put_limit_raises(self):
        with patch("earthdaily.platform._stac_item_uploader.MAX_SINGLE_PUT_BYTES", 10):
            with self.assertRaisesRegex(ValueError, "exceeds the maximum upload size"):
                self.uploader.upload_assets(self.item, {"data": self.data_file}, quiet=True)
        self.mock_put.assert_not_called()

    def test_continue_on_error_skips_invalid_assets(self):
        result = self.uploader.upload_assets(
            self.item,
            {"data": self.data_file, "missing": self.data_file, "external": self.data_file},
            quiet=True,
            continue_on_error=True,
        )

        self.assertEqual(result, {"data": self.data_file})
        self.mock_put.assert_called_once()

    def test_no_assets_to_upload_returns_empty(self):
        self.assertEqual(self.uploader.upload_assets(self.item, {}, quiet=True), {})
        self.mock_put.assert_not_called()

    def test_error_status_raises_http_error(self):
        self.mock_put.return_value = response(403, "Request has expired")

        with self.assertRaises(requests.HTTPError) as ctx:
            self.uploader.upload_assets(self.item, {"data": self.data_file}, quiet=True)

        self.assertEqual(ctx.exception.response.status_code, 403)

    def test_continue_on_error_returns_successful_uploads(self):
        self.mock_put.side_effect = lambda url, data, timeout: response(400) if url == UPLOAD_URL else response(200)

        with self.assertNoLogs("earthdaily.platform._stac_item_uploader", level="WARNING"):
            with self.assertLogs("earthdaily._uploader", level="WARNING") as logs:
                result = self.uploader.upload_assets(
                    self.item, {"data": self.data_file, "notes": self.notes_file}, quiet=True, continue_on_error=True
                )

        self.assertEqual(result, {"notes": self.notes_file})
        self.assertEqual(len(logs.records), 1)

    def test_continue_on_error_logs_non_request_errors_once(self):
        with patch("earthdaily._uploader.HttpUploader._check_protocol", side_effect=OSError("disk error")):
            with self.assertLogs("earthdaily.platform._stac_item_uploader", level="WARNING") as logs:
                result = self.uploader.upload_assets(
                    self.item, {"data": self.data_file}, quiet=True, continue_on_error=True
                )

        self.assertEqual(result, {})
        self.assertEqual(len(logs.records), 1)
        self.assertIn("Error uploading asset 'data'", logs.output[0])


if __name__ == "__main__":
    unittest.main()
