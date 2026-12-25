"""Alibaba Wan video on DashScope (US endpoint).

Wan 3.0 takes a resolution, a ratio and a list of media; older models take a pixel size and
``img_url``. Both are the same asynchronous task API.
"""
from __future__ import annotations

from typing import Any, Dict

from ...providers.errors import ProviderError
from .._base import VideoProvider
from ..image.alibaba import DASHSCOPE_BASE
from ..types import VideoGenerationRequest, VideoGenerationResponse, VideoMode, VideoStatusArtifact

STATUS_MAP = {
    "PENDING": "pending",
    "RUNNING": "processing",
    "SUCCEEDED": "completed",
    "FAILED": "failed",
    "CANCELED": "failed",
    "UNKNOWN": "failed",
}
SIZE_MAP = {"16:9": "1280*720", "9:16": "720*1280", "1:1": "1024*1024"}
SIZE_MAP_1080P = {"16:9": "1920*1080", "9:16": "1080*1920"}
WAN3_RATIOS = ("16:9", "9:16", "1:1", "4:3", "3:4", "21:9")


class AlibabaWanProvider(VideoProvider):
    provider_name = "alibaba"
    label = "Alibaba"
    API_URL = f"{DASHSCOPE_BASE}/services/aigc/video-generation/video-synthesis"

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._require_key()}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",
        }

    def start_generation(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        request.validate()
        if request.model.startswith("wan3"):
            return self._start_wan3(request)
        model_name = request.model if "wan" in request.model else "wanx-v1"
        config = request.config or {}

        input_payload: Dict[str, Any] = {"prompt": request.prompt}
        if request.normalized_mode == VideoMode.IMG_TO_VIDEO.value:
            input_payload["img_url"] = request.images[0]

        size = SIZE_MAP.get(request.aspect_ratio, "1280*720")
        if config.get("resolution") == "1080p":
            size = SIZE_MAP_1080P.get(request.aspect_ratio, size)
        parameters: Dict[str, Any] = {"size": size}
        if request.negative_prompt:
            parameters["negative_prompt"] = request.negative_prompt
        for key in ("duration", "camera_motion", "seed"):
            if key in config:
                parameters[key] = config[key]
        if "use_prompt_extend" in config:
            value = config["use_prompt_extend"]
            parameters["use_prompt_extend"] = value if isinstance(value, bool) else str(value).lower() == "true"

        task_id = self._submit(model_name, input_payload, parameters)
        return VideoGenerationResponse.now(provider=self.provider_name, model=model_name, job_id=task_id, status="queued")

    def _start_wan3(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        duration = self._duration(request, 2, 30)
        resolution = self._resolution(request, ("480p", "720p", "1080p"), "720p")
        input_payload: Dict[str, Any] = {"prompt": self._prompt(request)}
        image = self._first_image(request)
        if image:
            input_payload["media"] = [{"type": "first_frame", "url": image}]
        parameters: Dict[str, Any] = {
            "resolution": resolution.upper(),
            "ratio": "adaptive" if image else self._aspect_ratio(request, WAN3_RATIOS),
            "duration": duration,
            "watermark": False,
        }
        if "seed" in (request.config or {}):
            parameters["seed"] = request.config["seed"]
        task_id = self._submit(request.model, input_payload, parameters)
        return VideoGenerationResponse.now(
            self.provider_name, request.model, task_id, "queued", duration, resolution
        )

    def _submit(self, model: str, input_payload: Dict[str, Any], parameters: Dict[str, Any]) -> str:
        payload = {"model": model, "input": input_payload, "parameters": parameters}
        data = self._json(self._check(self._send("POST", self.API_URL, headers=self._headers(), json=payload)))
        if data.get("code"):
            raise ProviderError(
                "bad_request",
                f"Alibaba API error: {data.get('message')} (code: {data.get('code')})",
                provider=self.provider_name,
            )
        task_id = (data.get("output") or {}).get("task_id")
        if not task_id:
            raise ProviderError("upstream", "Alibaba returned no task id", provider=self.provider_name)
        return task_id

    def check_status(self, job_id: str) -> VideoStatusArtifact:
        data, failed = self._poll(job_id, f"{DASHSCOPE_BASE}/tasks/{job_id}")
        if failed:
            return failed

        output = data.get("output") or {}
        status = STATUS_MAP.get(output.get("task_status"), "processing")
        result_url = error = None
        if status == "completed":
            result_url = output.get("video_url")
            if not result_url and isinstance(output.get("results"), list) and output["results"]:
                result_url = output["results"][0].get("url")
        elif status == "failed":
            error = output.get("message") or data.get("message") or "Task Failed"
        return VideoStatusArtifact(provider_job_id=job_id, status=status, result_url=result_url, error=error)
