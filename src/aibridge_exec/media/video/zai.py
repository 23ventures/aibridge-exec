"""Z.ai CogVideoX (``/api/paas/v4/videos/generations``)."""
from __future__ import annotations

import logging
from typing import Any, Dict

from ...providers.errors import ProviderError
from .._base import VideoProvider
from ..types import VideoGenerationRequest, VideoGenerationResponse, VideoStatusArtifact

logger = logging.getLogger(__name__)

SIZES = {
    "720p": {"16:9": "1280x720", "9:16": "720x1280"},
    "1080p": {"16:9": "1920x1080", "9:16": "1080x1920", "1:1": "1024x1024"},
}
MAX_PROMPT = 512


class ZAIVideoProvider(VideoProvider):
    provider_name = "zai"
    label = "CogVideoX"
    BASE_URL = "https://api.z.ai/api/paas/v4"

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self._require_key()}", "Content-Type": "application/json"}

    def start_generation(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        request.validate()
        duration = 5 if self._duration(request, 5, 10) == 5 else 10
        # One price per video, so the better resolution is the default.
        resolution = self._resolution(request, tuple(SIZES), "1080p")
        prompt = self._prompt(request)
        if len(prompt) > MAX_PROMPT:
            logger.warning("CogVideoX prompt cut from %d to %d characters", len(prompt), MAX_PROMPT)
            prompt = prompt[:MAX_PROMPT]
        payload: Dict[str, Any] = {
            "model": request.model, "prompt": prompt, "duration": duration, "with_audio": True,
        }
        image = self._first_image(request)
        if image:
            payload["image_url"] = [image]  # without a size the video takes the image's shape, at 1080
            resolution = "1080p"
        else:
            sizes = SIZES[resolution]
            payload["size"] = sizes[self._aspect_ratio(request, tuple(sizes))]

        url = f"{self.BASE_URL}/videos/generations"
        data = self._json(self._check(self._send("POST", url, headers=self._headers(), json=payload)))
        if not data.get("id"):
            raise ProviderError("upstream", "Z.ai returned no task id", provider=self.provider_name)
        return VideoGenerationResponse.now(
            self.provider_name, request.model, data["id"], "queued", duration, resolution
        )

    def check_status(self, job_id: str) -> VideoStatusArtifact:
        data, failed = self._poll(job_id, f"{self.BASE_URL}/async-result/{job_id}")
        if failed:
            return failed
        status = data.get("task_status")
        if status == "SUCCESS":
            videos = data.get("video_result") or [{}]
            return self._finished(job_id, videos[0].get("url"))
        if status == "FAIL":
            error = data.get("error")
            message = error.get("message") if isinstance(error, dict) else data.get("message")
            return VideoStatusArtifact(
                provider_job_id=job_id, status="failed", error=message or "Video generation failed"
            )
        return VideoStatusArtifact(provider_job_id=job_id, status="processing")
