"""xAI Grok Imagine video (``/v1/videos``)."""
from __future__ import annotations

from typing import Any, Dict

from ...providers.errors import ProviderError
from .._base import VideoProvider
from ..types import VideoGenerationRequest, VideoGenerationResponse, VideoStatusArtifact

ASPECT_RATIOS = ("16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9", "5:2")


class XAIVideoProvider(VideoProvider):
    provider_name = "xai"
    label = "Grok Imagine"
    BASE_URL = "https://api.x.ai/v1/videos"

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self._require_key()}", "Content-Type": "application/json"}

    def start_generation(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        request.validate()
        duration = self._duration(request, 1, 15)
        # Only the 1.5 models go to 1080p.
        allowed = ("480p", "720p", "1080p") if "1.5" in request.model else ("480p", "720p")
        resolution = self._resolution(request, allowed, "720p")
        payload: Dict[str, Any] = {
            "model": request.model, "prompt": self._prompt(request), "duration": duration, "resolution": resolution,
        }
        image = self._first_image(request)
        if image:
            payload["image"] = {"url": image}  # the video takes the image's shape
        else:
            payload["aspect_ratio"] = self._aspect_ratio(request, ASPECT_RATIOS)

        url = f"{self.BASE_URL}/generations"
        data = self._json(self._check(self._send("POST", url, headers=self._headers(), json=payload)))
        if not data.get("request_id"):
            raise ProviderError("upstream", "Grok Imagine returned no request id", provider=self.provider_name)
        return VideoGenerationResponse.now(
            self.provider_name, request.model, data["request_id"], "queued", duration, resolution
        )

    def check_status(self, job_id: str) -> VideoStatusArtifact:
        data, failed = self._poll(job_id, f"{self.BASE_URL}/{job_id}")
        if failed:
            return failed
        status = data.get("status")
        if status == "done":
            video = data.get("video") or {}
            if video.get("respect_moderation") is False:
                return VideoStatusArtifact(
                    provider_job_id=job_id, status="failed", error="Video blocked by the provider's moderation"
                )
            return self._finished(job_id, video.get("url"))
        if status in ("failed", "expired"):
            error = data.get("error")
            message = error.get("message") if isinstance(error, dict) else error
            return VideoStatusArtifact(
                provider_job_id=job_id, status=status, error=message or f"Video generation {status}"
            )
        return VideoStatusArtifact(provider_job_id=job_id, status="processing")
