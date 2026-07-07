"""Seedance 视频生成客户端（火山方舟 Ark API）

用于 B-roll 空镜自动生成：文字描述 → 短视频片段（约 1 元/秒，别浪费）。
鉴权：.env 配置 ARK_API_KEY（火山方舟控制台开通 Seedance 后创建推理接入点获得）。

契约（方舟内容生成任务 API）：
  POST {base}/contents/generations/tasks   创建任务
  GET  {base}/contents/generations/tasks/{id}   轮询状态
成功后返回视频下载 URL（有效期有限，立即下载落盘）。
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import requests

DEFAULT_BASE = "https://ark.cn-beijing.volces.com/api/v3"


class SeedanceError(RuntimeError):
    pass


class SeedanceClient:
    def __init__(self, config=None, logger=None):
        self.config = config
        self.logger = logger
        self.api_key = os.environ.get("ARK_API_KEY", "")
        self.base = os.environ.get("ARK_BASE_URL", DEFAULT_BASE).rstrip("/")
        get = config.get if config is not None else (lambda k, d=None: d)
        self.model = get("broll_auto.model", "doubao-seedance-2-0")
        self.resolution = str(get("broll_auto.resolution", "720p"))
        self.poll_interval = float(get("broll_auto.poll_interval", 10))
        self.poll_timeout = float(get("broll_auto.poll_timeout", 600))

    def _log(self, msg: str) -> None:
        if self.logger:
            self.logger.info(msg)

    def available(self) -> tuple[bool, str]:
        if not self.api_key:
            return False, "未配置 ARK_API_KEY（火山方舟控制台开通 Seedance 后写入 .env）"
        return True, "ok"

    def generate_clip(
        self,
        prompt: str,
        output_path: Path,
        duration: int = 5,
        ratio: str = "9:16",
        reference_image: Path | None = None,
        generate_audio: bool = False,
    ) -> Path:
        """文生/图生视频一条龙：创建任务 → 轮询 → 下载 mp4 到 output_path。

        reference_image: 传入人物参考图（如头像）时走"参考图模式"——保主体、
        按提示词重新构图（可从头像生成全身+新背景）。不传则纯文生视频。
        """
        ok, reason = self.available()
        if not ok:
            raise SeedanceError(reason)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        content: list[dict] = [{"type": "text", "text": prompt}]
        if reference_image is not None:
            import base64
            import mimetypes
            ref = Path(reference_image)
            if not ref.exists():
                raise SeedanceError(f"参考图不存在: {ref}")
            mime = mimetypes.guess_type(str(ref))[0] or "image/jpeg"
            b64 = base64.b64encode(ref.read_bytes()).decode()
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
                # 参考图模式保主体换构图；首帧模式（first_frame）会锁死原图构图，
                # 不适合"头像扩全身"的场景
                "role": "reference_image",
            })
        # 规格参数用一级 JSON 字段（官方推荐"新方式"）
        payload = {
            "model": self.model,
            "content": content,
            "resolution": self.resolution,
            "ratio": ratio,
            "duration": int(duration),
            "generate_audio": bool(generate_audio),
            "watermark": False,
        }
        resp = requests.post(
            f"{self.base}/contents/generations/tasks",
            headers=headers, json=payload, timeout=60,
        )
        if resp.status_code != 200:
            raise SeedanceError(
                f"Seedance 创建任务失败 HTTP {resp.status_code}: {resp.text[:300]}"
            )
        task_id = resp.json().get("id")
        if not task_id:
            raise SeedanceError(f"Seedance 未返回任务 id: {resp.text[:300]}")
        self._log(f"Seedance 任务已提交 id={task_id} duration={duration}s")

        # 轮询
        deadline = time.time() + self.poll_timeout
        video_url = None
        while time.time() < deadline:
            time.sleep(self.poll_interval)
            r = requests.get(
                f"{self.base}/contents/generations/tasks/{task_id}",
                headers=headers, timeout=60,
            )
            if r.status_code != 200:
                raise SeedanceError(
                    f"Seedance 查询失败 HTTP {r.status_code}: {r.text[:300]}"
                )
            data = r.json()
            status = data.get("status")
            if status == "succeeded":
                content = data.get("content") or {}
                video_url = content.get("video_url")
                break
            if status in ("failed", "cancelled", "expired"):
                err = (data.get("error") or {})
                raise SeedanceError(
                    f"Seedance 任务 {status}: {err.get('message', '')[:300]}"
                )
            self._log(f"Seedance 任务 {task_id} 状态={status}，继续等待...")
        if not video_url:
            raise SeedanceError(f"Seedance 任务超时（>{self.poll_timeout:.0f}s）或无视频 URL")

        # 下载（URL 有效期有限，立即落盘）
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(video_url, stream=True, timeout=300) as dl:
            dl.raise_for_status()
            with open(output_path, "wb") as f:
                for chunk in dl.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        if not output_path.exists() or output_path.stat().st_size == 0:
            raise SeedanceError("Seedance 视频下载后为空")
        self._log(f"Seedance 片段已下载: {output_path.name} "
                  f"({output_path.stat().st_size // 1024}KB)")
        return output_path
