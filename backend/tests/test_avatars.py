from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

import storage
from main import app


def test_avatar_replacement_is_persistent_and_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "IMAGE_DIR", tmp_path)
    monkeypatch.setattr(storage, "IMAGE_STORAGE_BACKEND", "local")
    url = "/puppies/Mochi/avatar"
    with TestClient(app) as client:
        assert client.get(url).status_code == 404
        for color in ("red", "blue"):
            photo = BytesIO()
            Image.new("RGB", (400, 300), color=color).save(photo, format="PNG")
            assert client.put(url, files={"file": ("photo.png", photo.getvalue())}).status_code == 204
            saved = client.get(url)
            assert saved.headers["content-type"] == "image/webp"
            with Image.open(BytesIO(saved.content)) as portrait:
                assert portrait.size == (256, 256)
                red, _, blue = portrait.getpixel((128, 128))
                assert (red > blue) == (color == "red")
        assert client.put(url, files={"file": ("bad.jpg", b"invalid")}).status_code == 422
        assert client.get(url).content == saved.content
        assert client.get("/puppies/mochi/avatar").status_code == 404
