import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from werkzeug.datastructures import FileStorage

import upload


class UploadServerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.upload_dir = Path(self.temp_dir.name) / "uploads"
        self.description_dir = Path(self.temp_dir.name) / "descriptions"
        self.upload_dir.mkdir()
        self.description_dir.mkdir()

        self.original_upload_dir = upload.UPLOAD_DIR
        self.original_description_dir = upload.DESCRIPTION_DIR
        upload.UPLOAD_DIR = self.upload_dir
        upload.DESCRIPTION_DIR = self.description_dir
        upload.app.config.update(TESTING=True)
        self.client = upload.app.test_client()

    def tearDown(self):
        upload.UPLOAD_DIR = self.original_upload_dir
        upload.DESCRIPTION_DIR = self.original_description_dir
        self.temp_dir.cleanup()

    def headers(self):
        return {"X-API-Key": upload.API_TOKEN}

    def test_status_requires_api_token(self):
        response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 401)

        response = self.client.get("/api/status", headers=self.headers())
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.get_json()["ollama"])

    def test_upload_rejects_text_file_even_with_image_extension(self):
        response = self.client.post(
            "/api/upload",
            headers=self.headers(),
            data={
                "files": (io.BytesIO(b"not an image"), "fake.png"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Invalid or corrupted", response.get_json()["errors"][0])

    def test_upload_accepts_valid_png(self):
        image_bytes = io.BytesIO()
        Image.new("RGB", (8, 8), color="red").save(image_bytes, format="PNG")
        image_bytes.seek(0)

        response = self.client.post(
            "/api/upload",
            headers=self.headers(),
            data={"files": (image_bytes, "test.png")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertTrue(result["success"])
        self.assertEqual(len(result["uploaded"]), 1)

    def test_file_manager_rejects_mismatched_extension(self):
        source = io.BytesIO(b"\x89PNG\r\n\x1a\n")
        source.write(b"invalid")
        source.seek(0)
        file = FileStorage(stream=source, filename="broken.jpg")

        with self.assertRaises(ValueError):
            upload.FileManager.save_file(file)


if __name__ == "__main__":
    unittest.main()
