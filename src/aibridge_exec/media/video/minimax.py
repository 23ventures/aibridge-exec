"""MiniMax H3 video (``/v2/video_generation``)."""
from __future__ import annotations

from typing import Any, Dict, List

from ...providers.errors import ProviderError
from .._base import VideoProvider
from ..types import VideoGenerationRequest, VideoGenerationResponse, VideoStatusArtifact

ASPECT_RATIOS = ("16:9", "9:16", "1:1", "4:3", "3:4", "21:9")


class MiniMaxVideoProvider(VideoProvider):
    provider_name = "minimax"
    label = "MiniMax"
    BASE_URL = "https://api.minimax.io/v2"

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self._require_key()}", "Content-Type": "application/json"}

    def start_generation(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        request.validate()
        duration = self._duration(request, 4, 15)
        resolution = self._resolution(request, ("768p", "2k"), "768p")
        content: List[Dict[str, Any]] = [{"type": "text", "text": self._prompt(request)}]
        image = self._first_image(request)
        if image:
            content.append({"type": "image_url", "image_url": {"url": image}, "role": "first_frame"})
        payload = {
            "model": request.model,
            "content": content,
            "resolution": resolution.upper(),
            "duration": duration,
            "ratio": "adaptive" if image else self._aspect_ratio(request, ASPECT_RATIOS),
        }
        url = f"{self.BASE_URL}/video_generation"
        data = self._json(self._check(self._send("POST", url, headers=self._headers(), json=payload)))
        if not data.get("task_id"):
            raise ProviderError("upstream", "MiniMax returned no task id", provider=self.provider_name)
        return VideoGenerationResponse.now(
            self.provider_name, request.model, str(data["task_id"]), "queued", duration, resolution
        )

    def check_status(self, job_id: str) -> VideoStatusArtifact:
        data, failed = self._poll(job_id, f"{self.BASE_URL}/query/video_generation/{job_id}")
        if failed:
            return failed
        task = data.get("task") or {}
        status = task.get("status")
        if status == "succeeded":
            return self._finished(job_id, (task.get("content") or {}).get("url"))
        if status in ("failed", "cancelled", "expired"):
            error = task.get("error")
            message = error.get("message") if isinstance(error, dict) else error
            return VideoStatusArtifact(
                provider_job_id=job_id, status="failed", error=message or f"Video generation {status}"
            )
        return VideoStatusArtifact(provider_job_id=job_id, status="processing")
