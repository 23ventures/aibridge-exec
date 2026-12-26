"""Luma video.

Ray 3.2 runs on the Luma Agents API, which needs its own key (``luma-api-...``). Older models
stay on the Dream Machine API, which Luma is retiring. Job ids from the Agents API carry a
prefix, so ``check_status`` knows which of the two to ask.
"""
from __future__ import annotations

from typing import Any, Dict

from ...providers.errors import ProviderError
from .._base import VideoProvider
from ..types import VideoGenerationRequest, VideoGenerationResponse, VideoStatusArtifact

STATUS_MAP = {"queued": "pending", "dreaming": "processing", "completed": "completed", "failed": "failed"}


AGENTS_MODELS = ("ray-3.2",)
AGENTS_PREFIX = "agents:"
AGENTS_RATIOS = ("16:9", "9:16", "1:1", "4:3", "3:4", "21:9")


class LumaVideoProvider(VideoProvider):
    provider_name = "luma"
    label = "Luma"
    API_URL = "https://api.lumalabs.ai/dream-machine/v1/generations"
    AGENTS_URL = "https://agents.lumalabs.ai/v1/generations"

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._require_key()}",
            "Content-Type": "application/json",
            "accept": "application/json",
        }

    def start_generation(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        request.validate()
        if request.model in AGENTS_MODELS:
            return self._start_agents(request)
        headers = self._headers()
        payload: Dict[str, Any] = {"prompt": request.prompt, "aspect_ratio": request.aspect_ratio, "loop": False}
        # Provider options (model, resolution, keyframes, ...) pass straight through.
        payload.update(request.config or {})

        data = self._json(self._check(self._send("POST", self.API_URL, headers=headers, json=payload)))
        if not data.get("id"):
            raise ProviderError("upstream", "Luma returned no generation id", provider=self.provider_name)
        return VideoGenerationResponse.now(provider=self.provider_name, model=request.model, job_id=data["id"], status="queued")

    def _start_agents(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        # Only 5 seconds: 10 costs three times as much and isn't possible with a start image.
        duration = 5
        resolution = self._resolution(request, ("540p", "720p", "1080p"), "720p")
        video: Dict[str, Any] = {"resolution": resolution, "duration": f"{duration}s"}
        payload: Dict[str, Any] = {
            "model": request.model, "type": "video", "prompt": self._prompt(request), "video": video,
        }
        image = self._first_image(request)
        if image and image.startswith("data:"):
            header, encoded = image.split(",", 1)
            video["start_frame"] = {"data": encoded, "media_type": header[5:].split(";")[0]}
        elif image:
            video["start_frame"] = {"url": image}
        else:
            payload["aspect_ratio"] = self._aspect_ratio(request, AGENTS_RATIOS)

        data = self._json(self._check(self._send("POST", self.AGENTS_URL, headers=self._headers(), json=payload)))
        if not data.get("id"):
            raise ProviderError("upstream", "Luma returned no generation id", provider=self.provider_name)
        return VideoGenerationResponse.now(
            self.provider_name, request.model, f"{AGENTS_PREFIX}{data['id']}", "queued", duration, resolution
        )

    def _check_agents(self, job_id: str) -> VideoStatusArtifact:
        data, failed = self._poll(job_id, f"{self.AGENTS_URL}/{job_id.removeprefix(AGENTS_PREFIX)}")
        if failed:
            return failed
        if data.get("state") == "completed":
            return self._finished(job_id, (data.get("output") or [{}])[0].get("url"))
        if data.get("state") == "failed":
            return VideoStatusArtifact(
                provider_job_id=job_id, status="failed", error=data.get("failure_reason") or "Video generation failed"
            )
        return VideoStatusArtifact(provider_job_id=job_id, status="processing")

    def check_status(self, job_id: str) -> VideoStatusArtifact:
        if job_id.startswith(AGENTS_PREFIX):
            return self._check_agents(job_id)
        try:
            data = self._json(self._check(self._send("GET", f"{self.API_URL}/{job_id}", headers=self._headers())))
        except ProviderError as exc:
            return VideoStatusArtifact(provider_job_id=job_id, status="processing", error=str(exc))

        status = STATUS_MAP.get(data.get("state"), "processing")
        return VideoStatusArtifact(
            provider_job_id=job_id,
            status=status,
            result_url=(data.get("assets") or {}).get("video") if status == "completed" else None,
            error=data.get("failure_reason") if status == "failed" else None,
        )
