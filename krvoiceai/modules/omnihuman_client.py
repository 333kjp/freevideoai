"""即梦数字人（OmniHuman）云端客户端 —— 火山引擎 CV 服务

一张人像照片 + 一段音频（<60s，官方建议 ≤15s 效果最佳）→ 全身驱动数字人视频。
任意机器可用（无显存要求），按生成视频时长计费（1 元/秒，默认并发 1）。

契约（2026-07 官方文档核实）：
- host  https://visual.volcengineapi.com  POST  Action=CVSubmitTask/CVGetResult  Version=2022-08-31
- 鉴权  AK/SK V4 签名（HMAC-SHA256，region=cn-north-1 service=cv），本文件手写实现，零新依赖
- req_key（v15，默认）：主体识别 jimeng_realman_avatar_picture_create_role_omni_v15
                       视频生成 jimeng_realman_avatar_picture_omni_v15
  req_key（v1 快速模式，480P）：..._create_role_omni / ..._omni_v2
- 输入图片/音频必须是**公网可访问 URL**（不支持 base64）→ 本地文件经 TOS 对象存储中转
  （懒加载 `tos` SDK：pip install tos，.env 配 VOLC_TOS_BUCKET/VOLC_TOS_ENDPOINT/VOLC_TOS_REGION）
- 结果 data.video_url 有效期仅 1 小时，成功后立即下载落盘

.env 密钥：VOLC_ACCESS_KEY / VOLC_SECRET_KEY（https://console.volcengine.com/iam/keymanage）
开通：火山引擎控制台 → 即梦AI → 数字人（https://console.volcengine.com/ai/ability/detail/2）
"""
from __future__ import annotations

import datetime
import hashlib
import hmac
import json
import os
import time
import uuid
from pathlib import Path

import requests

HOST = "visual.volcengineapi.com"
REGION = "cn-north-1"
SERVICE = "cv"
VERSION = "2022-08-31"

REQ_KEYS = {
    "v15": {
        "create_role": "jimeng_realman_avatar_picture_create_role_omni_v15",
        "video": "jimeng_realman_avatar_picture_omni_v15",
    },
    "v1": {
        "create_role": "jimeng_realman_avatar_picture_create_role_omni",
        "video": "jimeng_realman_avatar_picture_omni_v2",
    },
}


class OmniHumanError(RuntimeError):
    pass


def _hmac(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


class OmniHumanClient:
    def __init__(self, config=None, logger=None):
        self.config = config
        self.logger = logger
        self.ak = os.environ.get("VOLC_ACCESS_KEY", "")
        self.sk = os.environ.get("VOLC_SECRET_KEY", "")
        get = config.get if config is not None else (lambda k, d=None: d)
        self.version = str(get("avatar.omnihuman.version", "v15"))
        if self.version not in REQ_KEYS:
            self.version = "v15"
        self.output_resolution = int(get("avatar.omnihuman.output_resolution", 1080))
        self.prompt = str(get("avatar.omnihuman.prompt", ""))
        self.poll_interval = float(get("avatar.omnihuman.poll_interval", 10))
        self.poll_timeout = float(get("avatar.omnihuman.poll_timeout", 900))

    def _log(self, msg: str) -> None:
        if self.logger:
            self.logger.info(msg)

    def available(self) -> tuple[bool, str]:
        if not (self.ak and self.sk):
            return False, ("未配置火山引擎密钥（.env 需 VOLC_ACCESS_KEY/VOLC_SECRET_KEY，"
                           "控制台 IAM→密钥管理 创建）")
        return True, "ok"

    # ---------- V4 签名（官方算法，与 volc-sdk-python 一致） ----------

    def _signed_request(self, action: str, body: dict) -> dict:
        payload = json.dumps(body)
        payload_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        now = datetime.datetime.now(datetime.timezone.utc)
        x_date = now.strftime("%Y%m%dT%H%M%SZ")
        datestamp = now.strftime("%Y%m%d")
        query = f"Action={action}&Version={VERSION}"

        canonical_headers = (
            f"content-type:application/json\n"
            f"host:{HOST}\n"
            f"x-content-sha256:{payload_hash}\n"
            f"x-date:{x_date}\n"
        )
        signed_headers = "content-type;host;x-content-sha256;x-date"
        canonical_request = "\n".join([
            "POST", "/", query, canonical_headers, signed_headers, payload_hash,
        ])
        scope = f"{datestamp}/{REGION}/{SERVICE}/request"
        string_to_sign = "\n".join([
            "HMAC-SHA256", x_date, scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ])
        k_date = _hmac(self.sk.encode("utf-8"), datestamp)
        k_region = _hmac(k_date, REGION)
        k_service = _hmac(k_region, SERVICE)
        k_signing = _hmac(k_service, "request")
        signature = hmac.new(
            k_signing, string_to_sign.encode("utf-8"), hashlib.sha256
        ).hexdigest()

        headers = {
            "Content-Type": "application/json",
            "Host": HOST,
            "X-Date": x_date,
            "X-Content-Sha256": payload_hash,
            "Authorization": (
                f"HMAC-SHA256 Credential={self.ak}/{scope}, "
                f"SignedHeaders={signed_headers}, Signature={signature}"
            ),
        }
        resp = requests.post(
            f"https://{HOST}/?{query}", headers=headers, data=payload, timeout=60,
        )
        try:
            data = resp.json()
        except ValueError:
            raise OmniHumanError(
                f"即梦数字人接口非 JSON 响应 HTTP {resp.status_code}: {resp.text[:200]}")
        code = data.get("code")
        if code != 10000:
            raise OmniHumanError(
                f"即梦数字人接口错误 code={code}: {data.get('message', '')[:300]}")
        return data

    # ---------- 任务提交与轮询 ----------

    def _submit(self, req_key: str, extra: dict) -> str:
        body = {"req_key": req_key, **extra}
        data = self._signed_request("CVSubmitTask", body)
        task_id = (data.get("data") or {}).get("task_id")
        if not task_id:
            raise OmniHumanError(f"提交任务未返回 task_id: {data}")
        return task_id

    def _poll(self, req_key: str, task_id: str) -> dict:
        deadline = time.time() + self.poll_timeout
        while time.time() < deadline:
            time.sleep(self.poll_interval)
            data = self._signed_request(
                "CVGetResult", {"req_key": req_key, "task_id": task_id})
            d = data.get("data") or {}
            status = d.get("status")
            if status == "done":
                return d
            if status in ("not_found", "expired"):
                raise OmniHumanError(f"任务 {status}（task_id={task_id}）")
            self._log(f"即梦数字人任务 {task_id} 状态={status}，继续等待...")
        raise OmniHumanError(f"任务轮询超时（>{self.poll_timeout:.0f}s）")

    # ---------- 本地文件 → 公网 URL（TOS 中转） ----------

    def _upload_to_tos(self, path: Path) -> str:
        bucket = os.environ.get("VOLC_TOS_BUCKET", "")
        endpoint = os.environ.get("VOLC_TOS_ENDPOINT", "tos-cn-beijing.volces.com")
        region = os.environ.get("VOLC_TOS_REGION", "cn-beijing")
        if not bucket:
            raise OmniHumanError(
                "即梦数字人的图片/音频必须是公网 URL。请开通火山 TOS 对象存储并在 .env 配置 "
                "VOLC_TOS_BUCKET（桶名）/VOLC_TOS_ENDPOINT/VOLC_TOS_REGION，"
                "文件会自动中转（1小时限时链接，不公开）。"
            )
        try:
            import tos  # 懒加载：pip install tos（火山 TOS 官方 SDK，纯 Python）
        except ImportError:
            raise OmniHumanError(
                "缺少 TOS SDK：请在主 venv 执行 pip install tos 后重试")
        client = tos.TosClientV2(self.ak, self.sk, endpoint, region)
        key = f"krvoiceai/{uuid.uuid4().hex[:12]}/{path.name}"
        client.put_object_from_file(bucket, key, str(path))
        out = client.pre_signed_url(
            tos.HttpMethodType.Http_Method_Get, bucket, key, expires=3600)
        self._log(f"已上传 TOS: {path.name} → {bucket}/{key}")
        return out.signed_url

    def _ensure_url(self, path_or_url) -> str:
        s = str(path_or_url)
        if s.startswith("http://") or s.startswith("https://"):
            return s
        return self._upload_to_tos(Path(s))

    # ---------- 对外主流程 ----------

    def generate(
        self,
        image: Path,
        audio: Path,
        output_path: Path,
        resume_task_id: str | None = None,
        on_video_task=None,
    ) -> Path:
        """主体识别 → 视频生成 → 下载。阻塞直至完成（云端排队+生成通常数分钟）。

        resume_task_id: 传入未完成的视频任务 id 时，跳过提交直接续轮询——
        轮询超时后的重试必须走这里：重新提交会撞并发上限（code=50430），
        且原任务照常计费，等于双倍花钱。
        on_video_task: 视频任务提交成功后回调 task_id（调用方持久化以便续跑）。
        """
        ok, reason = self.available()
        if not ok:
            raise OmniHumanError(reason)
        keys = REQ_KEYS[self.version]

        if resume_task_id:
            self._log(
                f"复用未完成的即梦任务 {resume_task_id}，续轮询（不重复提交/计费）...")
            video_task = resume_task_id
        else:
            image_url = self._ensure_url(image)
            audio_url = self._ensure_url(audio)

            # 1. 主体识别（校验图片含人物/类人主体，避免白花视频生成的钱）
            self._log(f"即梦数字人[{self.version}] 主体识别中...")
            role_task = self._submit(keys["create_role"], {"image_url": image_url})
            role_result = self._poll(keys["create_role"], role_task)
            resp_data = role_result.get("resp_data")
            if resp_data:
                try:
                    status = int(json.loads(resp_data).get("status", 1))
                    if status != 1:
                        raise OmniHumanError(
                            "照片未检测到人物主体，请换一张清晰的正面人像照")
                except (ValueError, TypeError):
                    pass  # resp_data 结构变化时不拦截，交给视频生成步骤裁决

            # 2. 视频生成
            body: dict = {"image_url": image_url, "audio_url": audio_url}
            if self.version == "v15":
                body["output_resolution"] = self.output_resolution
                body["pe_fast_mode"] = self.output_resolution <= 720  # 官方建议
                if self.prompt:
                    body["prompt"] = self.prompt[:300]
            self._log("即梦数字人视频生成中（1元/秒计费，按生成时长）...")
            video_task = self._submit(keys["video"], body)
        if on_video_task:
            try:
                on_video_task(video_task)
            except Exception:
                pass  # 回调失败不阻断生成
        video_result = self._poll(keys["video"], video_task)
        video_url = video_result.get("video_url")
        if not video_url:
            raise OmniHumanError(f"任务完成但无 video_url: {video_result}")

        # 3. 下载（URL 有效期仅 1 小时，立即落盘）
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(video_url, stream=True, timeout=600) as dl:
            dl.raise_for_status()
            with open(output_path, "wb") as f:
                for chunk in dl.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        if not output_path.exists() or output_path.stat().st_size == 0:
            raise OmniHumanError("视频下载后为空")
        self._log(f"即梦数字人完成: {output_path.name} "
                  f"({output_path.stat().st_size // 1024}KB)")
        return output_path
