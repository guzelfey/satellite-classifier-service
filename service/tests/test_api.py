import io
from fastapi.testclient import TestClient
from PIL import Image

from app.api import app

client = TestClient(app)

def test_read_main():
    """Проверка health-check эндпоинта."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_endpoint():
    """Проверка предсказания на сгенерированной картинке."""
    img = Image.new('RGB', (224, 224), color='red')
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    img_byte_arr.seek(0)

    response = client.post(
        "/predict",
        files={"file": ("test.jpg", img_byte_arr, "image/jpeg")}
    )

    assert response.status_code == 200
    data = response.json()

    assert "filename" in data
    assert "predictions" in data
    assert isinstance(data["predictions"], dict)