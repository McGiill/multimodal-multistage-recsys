from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.serving.routers import closet


@pytest.fixture
def gateway(monkeypatch):
    app = FastAPI()
    app.include_router(closet.router)
    connection = Mock()
    upstream = connection.getresponse.return_value
    upstream.status = 200
    upstream.read.return_value = b'{"ok":true}'
    upstream.getheader.side_effect = lambda name, default: default
    connect = Mock(return_value=connection)
    monkeypatch.setenv("CLOSET_SERVICE_URL", "http://closet:8767")
    monkeypatch.setattr(closet, "HTTPConnection", connect)
    return TestClient(app), connection


def test_update_forwards_member_query_and_json(gateway):
    client, connection = gateway
    data = b'{"action":"styles","values":[]}'
    result = client.post("/api/closet/profile?user_id=NEW-1&tag=a%2Bb", content=data,
                         headers={"Content-Type": "application/json"})
    assert result.json() == {"ok": True}
    connection.request.assert_called_once_with(
        "POST", "/api/closet/profile?user_id=NEW-1&tag=a%2Bb", body=data,
        headers={"Content-Type": "application/json"},
    )
    connection.close.assert_called_once()


def test_media_and_closet_product_status(gateway):
    client, connection = gateway
    upstream = connection.getresponse.return_value
    upstream.read.return_value = b"photo-bytes"
    upstream.getheader.side_effect = {"Content-Type": "image/jpeg"}.get
    response = client.get("/media/outfit/musinsa_123")
    assert response.content == b"photo-bytes"
    assert response.headers["content-type"] == "image/jpeg"
    connection.request.assert_called_once_with("GET", "/media/outfit/musinsa_123", body=None, headers={})

    upstream.status = 404
    upstream.read.return_value = b'{"detail":"missing"}'
    response = client.get("/api/closet/products/unknown")
    assert response.status_code == 404
    assert response.json()["detail"] == "missing"


def test_only_registered_closet_methods_are_forwarded(gateway, monkeypatch):
    client, connection = gateway
    assert client.post("/api/closet/catalog").status_code == 405
    assert client.get("/api/closet/other").status_code == 404
    assert client.get("/media/anything/123").status_code == 404
    monkeypatch.setattr(closet, "MAX_BODY_BYTES", 3)
    assert client.post("/api/closet/survey", json="1234").status_code == 413
    assert client.post("/api/closet/survey", content=b"{}").status_code == 415
    connection.request.assert_not_called()


def test_unavailable_closet_returns_503(gateway):
    client, connection = gateway
    connection.getresponse.side_effect = ConnectionError("offline")
    response = client.get("/api/closet/discover?user_id=U00005")
    assert response.status_code == 503
    assert "옷장" in response.json()["detail"]
    connection.close.assert_called_once()
