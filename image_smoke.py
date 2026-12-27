"""Exercise the real crop, WebP encoder and upload format with synthetic pixels."""
from io import BytesIO
from PIL import Image
from unittest.mock import patch
import covers

KEY = "0" * 64


class FixtureSite:
    uploaded = False

    def send(self, path, body):
        if path == "covers":
            return {"pages": [{"slug": "daylight", "key": KEY, "title": "Morning",
                               "summary": "The sun is out.", "scene": "A meadow.",
                               "backing": {"width": 1250, "height": 800, "name": "meadow", "version": "1"}}]}
        if path == "claim":
            assert body["key"] == KEY
            return {"status": "pending", "prompt": body["prompt"]}
        assert path == "cover-receipts"
        assert body["results"] == [{"key": KEY, "status": "complete", "provider": "library"}]
        return {"stored": True}

    def request(self, path, payload=None, content_type=None):
        if path == "asset/" + KEY:
            file = BytesIO()
            Image.new("RGB", (1250, 800), color="#a0cfca").save(file, format="PNG")
            return file.getvalue()
        assert path == "upload"
        assert content_type.startswith("multipart/form-data;")
        for width in covers.WIDTHS:
            marker = f'filename="{width}.webp"\r\nContent-Type: image/webp\r\n\r\n'.encode()
            image = payload.split(marker, 1)[1].split(b"\r\n--edition-", 1)[0]
            with Image.open(BytesIO(image)) as decoded:
                assert decoded.size == (width, round(width * 9 / 16))
                assert decoded.format == "WEBP"
        self.uploaded = True
        return b'{"status":"complete"}'


if __name__ == "__main__":
    client = FixtureSite()
    with patch.object(covers, "anonymous_image", side_effect=OSError):
        covers.release(client)
    assert client.uploaded
    print("Verified all responsive WebP variants.")
