"""A7 硬件分档 + 云端客户端 单元测试（全 mock，不打真 API、不碰 GPU）

只跑本文件：.venv\\Scripts\\python.exe -m pytest tests/test_hardware_and_cloud.py -v
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from krvoiceai.core import hardware as hw
from krvoiceai.modules.omnihuman_client import OmniHumanClient, OmniHumanError
from krvoiceai.modules.seedance_client import SeedanceClient, SeedanceError


# ============ 硬件分档 ============

def test_detect_tier_no_gpu():
    assert hw.detect_tier([]) == "cloud"


def test_detect_tier_lite_2060():
    gpus = [{"name": "NVIDIA GeForce RTX 2060", "total_mb": 6144, "free_mb": 5000}]
    assert hw.detect_tier(gpus) == "lite"


def test_detect_tier_pro_4090():
    gpus = [{"name": "NVIDIA GeForce RTX 4090", "total_mb": 24564, "free_mb": 20000}]
    assert hw.detect_tier(gpus) == "pro"


def test_tier_allows_ordering():
    assert hw.tier_allows("pro", "lite")
    assert hw.tier_allows("lite", "cloud")
    assert not hw.tier_allows("lite", "pro")
    assert not hw.tier_allows("cloud", "lite")


def test_ensure_vram_blocks_small_card():
    """2060(6GB) 上申请 18GB —— 必须拦截且报错含人话"""
    gpus = [{"name": "NVIDIA GeForce RTX 2060", "total_mb": 6144, "free_mb": 5000}]
    with patch.object(hw, "query_gpus", return_value=gpus):
        with pytest.raises(hw.VramGateError) as ei:
            hw.ensure_vram(18, "LatentSync 1.6")
        assert "18" in str(ei.value)
        assert "拦截" in str(ei.value)


def test_ensure_vram_blocks_no_gpu():
    with patch.object(hw, "query_gpus", return_value=[]):
        with pytest.raises(hw.VramGateError):
            hw.ensure_vram(12, "EchoMimic V3")


def test_ensure_vram_passes_big_card():
    gpus = [{"name": "NVIDIA GeForce RTX 4090", "total_mb": 24564, "free_mb": 20000}]
    with patch.object(hw, "query_gpus", return_value=gpus):
        hw.ensure_vram(18, "LatentSync 1.6")  # 不应抛


def test_model_catalog_allowed_flags_on_lite():
    """lite 档：pro 模型 allowed=False，云端/lite 模型 allowed=True"""
    gpus = [{"name": "RTX 2060", "total_mb": 6144, "free_mb": 5000}]
    with patch.object(hw, "query_gpus", return_value=gpus):
        catalog = hw.get_model_catalog(None)
    by_id = {m["id"]: m for m in catalog}
    assert by_id["latentsync"]["allowed"] is False
    assert by_id["echomimic_v3"]["allowed"] is False
    assert by_id["musetalk"]["allowed"] is True
    assert by_id["omnihuman_api"]["allowed"] is True
    assert by_id["seedance_api"]["allowed"] is True


# ============ Seedance 客户端 ============

class _FakeResp:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = json.dumps(self._payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=0):
        yield b"FAKE_MP4_BYTES" * 100

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _make_seedance(monkeypatch):
    monkeypatch.setenv("ARK_API_KEY", "test-key")
    c = SeedanceClient(None, None)
    c.poll_interval = 0.01
    c.poll_timeout = 5
    return c


def test_seedance_no_key(monkeypatch):
    monkeypatch.delenv("ARK_API_KEY", raising=False)
    c = SeedanceClient(None, None)
    ok, reason = c.available()
    assert not ok and "ARK_API_KEY" in reason


def test_seedance_happy_path(tmp_path, monkeypatch):
    c = _make_seedance(monkeypatch)
    posted = {}

    def fake_post(url, headers=None, json=None, timeout=0):
        posted["url"] = url
        posted["payload"] = json
        assert headers["Authorization"] == "Bearer test-key"
        return _FakeResp(200, {"id": "cgt-test-123"})

    def fake_get(url, headers=None, timeout=0, stream=False, **kw):
        if stream:  # 下载
            return _FakeResp(200)
        assert url.endswith("/tasks/cgt-test-123")
        return _FakeResp(200, {
            "status": "succeeded",
            "content": {"video_url": "https://fake.tos/video.mp4"},
        })

    monkeypatch.setattr("krvoiceai.modules.seedance_client.requests.post", fake_post)
    monkeypatch.setattr("krvoiceai.modules.seedance_client.requests.get", fake_get)

    out = tmp_path / "clip.mp4"
    c.generate_clip("城市夜景空镜", out, duration=5, ratio="9:16")
    assert out.exists() and out.stat().st_size > 0
    # 载荷用一级 JSON 字段（新契约）
    p = posted["payload"]
    assert p["model"].startswith("doubao-seedance")
    assert p["duration"] == 5 and p["ratio"] == "9:16"
    assert p["generate_audio"] is False
    assert p["content"][0]["text"] == "城市夜景空镜"


def test_seedance_reference_image(tmp_path, monkeypatch):
    """参考图模式：content 含 base64 data URL + role=reference_image，可开 generate_audio"""
    c = _make_seedance(monkeypatch)
    posted = {}

    def fake_post(url, headers=None, json=None, timeout=0):
        posted["payload"] = json
        return _FakeResp(200, {"id": "cgt-ref-1"})

    def fake_get(url, headers=None, timeout=0, stream=False, **kw):
        if stream:
            return _FakeResp(200)
        return _FakeResp(200, {
            "status": "succeeded",
            "content": {"video_url": "https://fake.tos/video.mp4"},
        })

    monkeypatch.setattr("krvoiceai.modules.seedance_client.requests.post", fake_post)
    monkeypatch.setattr("krvoiceai.modules.seedance_client.requests.get", fake_get)

    ref = tmp_path / "face.jpg"
    ref.write_bytes(b"\xff\xd8\xffFAKEJPG")
    out = tmp_path / "avatar.mp4"
    c.generate_clip("全身站姿，外滩街头", out, duration=10,
                    reference_image=ref, generate_audio=True)
    assert out.exists()
    content = posted["payload"]["content"]
    assert len(content) == 2
    assert content[1]["role"] == "reference_image"
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert posted["payload"]["generate_audio"] is True


def test_seedance_reference_image_missing(tmp_path, monkeypatch):
    """参考图路径不存在：报清晰错误而不是提交无效任务"""
    c = _make_seedance(monkeypatch)
    with pytest.raises(SeedanceError, match="参考图不存在"):
        c.generate_clip("x", tmp_path / "o.mp4",
                        reference_image=tmp_path / "nope.jpg")


def test_seedance_task_failed(tmp_path, monkeypatch):
    c = _make_seedance(monkeypatch)
    monkeypatch.setattr(
        "krvoiceai.modules.seedance_client.requests.post",
        lambda *a, **k: _FakeResp(200, {"id": "cgt-x"}))
    monkeypatch.setattr(
        "krvoiceai.modules.seedance_client.requests.get",
        lambda *a, **k: _FakeResp(200, {
            "status": "failed",
            "error": {"message": "content risk"},
        }))
    with pytest.raises(SeedanceError, match="failed"):
        c.generate_clip("x", tmp_path / "c.mp4")


# ============ OmniHuman 客户端 ============

def test_omnihuman_no_keys(monkeypatch):
    monkeypatch.delenv("VOLC_ACCESS_KEY", raising=False)
    monkeypatch.delenv("VOLC_SECRET_KEY", raising=False)
    c = OmniHumanClient(None, None)
    ok, reason = c.available()
    assert not ok and "VOLC_ACCESS_KEY" in reason


def test_omnihuman_signature_shape(monkeypatch):
    """V4 签名头结构：Credential scope + SignedHeaders + Signature"""
    monkeypatch.setenv("VOLC_ACCESS_KEY", "AKTEST")
    monkeypatch.setenv("VOLC_SECRET_KEY", "SKTEST")
    c = OmniHumanClient(None, None)
    captured = {}

    def fake_post(url, headers=None, data=None, timeout=0):
        captured["url"] = url
        captured["headers"] = headers
        return _FakeResp(200, {"code": 10000, "data": {"task_id": "t1"},
                               "message": "Success"})

    monkeypatch.setattr("krvoiceai.modules.omnihuman_client.requests.post", fake_post)
    data = c._signed_request("CVSubmitTask", {"req_key": "x"})
    assert data["code"] == 10000
    auth = captured["headers"]["Authorization"]
    assert auth.startswith("HMAC-SHA256 Credential=AKTEST/")
    assert "/cn-north-1/cv/request" in auth
    assert "SignedHeaders=content-type;host;x-content-sha256;x-date" in auth
    assert "Signature=" in auth
    assert "Action=CVSubmitTask&Version=2022-08-31" in captured["url"]
    assert captured["headers"]["X-Content-Sha256"]


def test_omnihuman_api_error_raises(monkeypatch):
    monkeypatch.setenv("VOLC_ACCESS_KEY", "AK")
    monkeypatch.setenv("VOLC_SECRET_KEY", "SK")
    c = OmniHumanClient(None, None)
    monkeypatch.setattr(
        "krvoiceai.modules.omnihuman_client.requests.post",
        lambda *a, **k: _FakeResp(200, {"code": 50411, "message": "审核不通过"}))
    with pytest.raises(OmniHumanError, match="50411"):
        c._signed_request("CVSubmitTask", {"req_key": "x"})


def test_omnihuman_generate_flow(tmp_path, monkeypatch):
    """主体识别 → 视频生成 → 下载 全流程（mock 网络层）"""
    monkeypatch.setenv("VOLC_ACCESS_KEY", "AK")
    monkeypatch.setenv("VOLC_SECRET_KEY", "SK")
    c = OmniHumanClient(None, None)
    c.poll_interval = 0.01
    c.poll_timeout = 5

    calls = []

    def fake_signed(action, body):
        calls.append((action, body.get("req_key")))
        if action == "CVSubmitTask":
            return {"code": 10000, "data": {"task_id": f"task{len(calls)}"}}
        # CVGetResult
        if "create_role" in body["req_key"]:
            return {"code": 10000, "data": {
                "status": "done",
                "resp_data": json.dumps({"status": 1}),
            }}
        return {"code": 10000, "data": {
            "status": "done",
            "video_url": "https://fake/v.mp4",
        }}

    monkeypatch.setattr(c, "_signed_request", fake_signed)
    monkeypatch.setattr(c, "_ensure_url", lambda p: f"https://fake.tos/{Path(str(p)).name}")
    monkeypatch.setattr(
        "krvoiceai.modules.omnihuman_client.requests.get",
        lambda *a, **k: _FakeResp(200))

    out = tmp_path / "omni.mp4"
    c.generate(Path("face.jpg"), Path("voice.wav"), out)
    assert out.exists() and out.stat().st_size > 0
    # 默认 v15：先 create_role 再 video
    req_keys = [rk for _, rk in calls if rk]
    assert any("create_role_omni_v15" in rk for rk in req_keys)
    assert any(rk.endswith("omni_v15") and "create_role" not in rk for rk in req_keys)


def test_omnihuman_resume_task_skips_submit(tmp_path, monkeypatch):
    """续轮询模式：不做主体识别、不重新提交（防 50430 撞并发 + 双倍计费），
    直接轮询给定 task_id 并下载；on_video_task 回调收到复用的 id。"""
    monkeypatch.setenv("VOLC_ACCESS_KEY", "AK")
    monkeypatch.setenv("VOLC_SECRET_KEY", "SK")
    c = OmniHumanClient(None, None)
    c.poll_interval = 0.01
    c.poll_timeout = 5

    calls = []

    def fake_signed(action, body):
        calls.append((action, body.get("task_id")))
        assert action == "CVGetResult", "续轮询模式不允许出现提交调用"
        assert body["task_id"] == "orphan-task-1"
        return {"code": 10000, "data": {
            "status": "done",
            "video_url": "https://fake/v.mp4",
        }}

    monkeypatch.setattr(c, "_signed_request", fake_signed)
    monkeypatch.setattr(
        c, "_ensure_url",
        lambda p: (_ for _ in ()).throw(AssertionError("续轮询不应上传 TOS")))
    monkeypatch.setattr(
        "krvoiceai.modules.omnihuman_client.requests.get",
        lambda *a, **k: _FakeResp(200))

    seen = []
    out = tmp_path / "omni_resume.mp4"
    c.generate(Path("face.jpg"), Path("voice.wav"), out,
               resume_task_id="orphan-task-1", on_video_task=seen.append)
    assert out.exists() and out.stat().st_size > 0
    assert seen == ["orphan-task-1"]
    assert all(a == "CVGetResult" for a, _ in calls)


def test_omnihuman_rejects_photo_without_person(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLC_ACCESS_KEY", "AK")
    monkeypatch.setenv("VOLC_SECRET_KEY", "SK")
    c = OmniHumanClient(None, None)
    c.poll_interval = 0.01
    c.poll_timeout = 5

    def fake_signed(action, body):
        if action == "CVSubmitTask":
            return {"code": 10000, "data": {"task_id": "t"}}
        return {"code": 10000, "data": {
            "status": "done", "resp_data": json.dumps({"status": 0}),
        }}

    monkeypatch.setattr(c, "_signed_request", fake_signed)
    monkeypatch.setattr(c, "_ensure_url", lambda p: "https://fake/x")
    with pytest.raises(OmniHumanError, match="人物主体"):
        c.generate(Path("cat.jpg"), Path("a.wav"), tmp_path / "o.mp4")


def test_omnihuman_tos_not_configured(monkeypatch):
    monkeypatch.setenv("VOLC_ACCESS_KEY", "AK")
    monkeypatch.setenv("VOLC_SECRET_KEY", "SK")
    monkeypatch.delenv("VOLC_TOS_BUCKET", raising=False)
    c = OmniHumanClient(None, None)
    with pytest.raises(OmniHumanError, match="TOS"):
        c._ensure_url(Path("local_face.jpg"))
    # 已是公网 URL 的输入直接放行
    assert c._ensure_url("https://example.com/a.jpg") == "https://example.com/a.jpg"
