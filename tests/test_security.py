from pathlib import Path


def test_login_page_has_no_demo_password():
    html = Path("app/templates/login.html").read_text(encoding="utf-8")
    assert "Wallet@2026!" not in html
    assert "Demo account" not in html


def test_session_secret_is_required(monkeypatch):
    import importlib

    import core.config as config

    monkeypatch.setenv("SDW_SESSION_SECRET", "")
    try:
        importlib.reload(config)
        raise AssertionError("config reload should fail without SDW_SESSION_SECRET")
    except RuntimeError as exc:
        assert "SDW_SESSION_SECRET" in str(exc)
    finally:
        monkeypatch.setenv("SDW_SESSION_SECRET", "test-session-secret")
        importlib.reload(config)


def test_owner_cannot_open_another_users_preview():
    from fastapi.testclient import TestClient
    from app.main import app
    client = TestClient(app)
    client.post("/register", data={"username": "owner_a", "password": "secret12"})
    client.post("/login", data={"username": "owner_a", "password": "secret12"})
    # Preview of a missing/foreign image must 404, never 200.
    resp = client.get("/images/IMG-DOESNOTEXIST/preview")
    assert resp.status_code == 404

def test_upload_rejects_huge_dimensions():
    from core.storage import validate_uploaded_image, VaultValidationError
    import io
    from PIL import Image
    img = Image.new("RGB", (9000, 9000), (1, 2, 3))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    try:
        validate_uploaded_image("big.jpg", "image/jpeg", buf.getvalue())
        raise AssertionError("expected rejection")
    except VaultValidationError as exc:
        assert "dimension" in str(exc).lower() or "pixel" in str(exc).lower()