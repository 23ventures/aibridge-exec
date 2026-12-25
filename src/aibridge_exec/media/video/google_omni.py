"""Google Gemini Omni video on the Interactions API, which replaced Veo in the Gemini API.

The interaction runs in the background: starting it returns its id, and ``check_status`` reads
``GET v1beta/interactions/{id}``. A finished interaction holds the video itself (base64) or a
Files API link to it. For the first, the result URL is the interaction's own, and
``download_video`` takes the video out of it. The API key is only ever sent in a header.
"""
from __future__ import annotations

import base64
from typing import Any, Dict, Optional

import httpx

from ...providers.errors import ProviderError
from .._base import DOWNLOAD_TIMEOUT, VideoProvider
from ..types import VideoGenerationRequest, VideoGenerationResponse, VideoStatusArtifact


class GoogleOmniProvider(VideoProvider):
    provider_name = "google"
    label = "Gemini Omni"
    HOST = "generativelanguage.googleapis.com"
    BASE_URL = f"https://{HOST}/v1beta"

    def _headers(self) -> Dict[str, str]:
        return {"x-goog-api-key": self._require_key(), "Content-Type": "application/json"}

    def start_generation(self, request: VideoGenerationRequest) -> VideoGenerationResponse:
        request.validate()
        image = self._first_image(request)
        duration = self._duration(request, 3, 10 if image else 15)
        resolution = self._resolution(request, ("360p", "720p", "1080p", "4k"), "720p")
        output: Dict[str, Any] = {
            "type": "video", "delivery": "uri", "duration": f"{duration}s", "resolution": resolution,
        }
        payload: Dict[str, Any] = {
            "model": request.model.removeprefix("models/"),
            "input": self._prompt(request),
            "background": True,
            "response_format": output,
        }
        if image:
            data, mime = self.load_reference(image)
            if not mime.startswith("image/"):
                raise ProviderError(
                    "bad_request", f"Gemini Omni expected an image, received '{mime}'", provider=self.provider_name
                )
            payload["input"] = [
                {"type": "image", "data": base64.b64encode(data).decode("ascii"), "mime_type": mime},
                {"type": "text", "text": self._prompt(request)},
            ]
            payload["generation_config"] = {"video_config": {"task": "image_to_video"}}
        if not image or request.aspect_ratio in ("16:9", "9:16"):
            output["aspect_ratio"] = self._aspect_ratio(request, ("16:9", "9:16"))

        url = f"{self.BASE_URL}/interactions"
        body = self._json(self._check(self._send("POST", url, headers=self._headers(), json=payload)))
        if not body.get("id"):
            raise ProviderError("upstream", "Gemini Omni returned no interaction id", provider=self.provider_name)
        return VideoGenerationResponse.now(
            self.provider_name, request.model, body["id"], "queued", duration, resolution
        )

    def check_status(self, job_id: str) -> VideoStatusArtifact:
        url = f"{self.BASE_URL}/interactions/{job_id}"
        body, failed = self._poll(job_id, url, DOWNLOAD_TIMEOUT)
        if failed:
            return failed
        status = body.get("status")
        if status in ("in_progress", "queued"):
            return VideoStatusArtifact(provider_job_id=job_id, status="processing")
        if status != "completed":
            error = body.get("error")
            message = error.get("message") if isinstance(error, dict) else error
            return VideoStatusArtifact(
                provider_job_id=job_id, status="failed", error=message or f"Video generation ended as {status}"
            )

        video = self._video(body)
        if not video:
            return VideoStatusArtifact(
                provider_job_id=job_id, status="failed",
                error="Gemini Omni returned no video; the prompt may have been blocked",
            )
        if video.get("data"):
            return self._finished(job_id, url)
        # A linked file can still be processing after the interaction is done.
        link = video.get("uri") or ""
        if self._is_google(link) and "/files/" in link:
            name = link.split("/files/", 1)[1].split(":", 1)[0].split("?", 1)[0]
            info, failed = self._poll(job_id, f"{self.BASE_URL}/files/{name}")
            if failed:
                return failed
            if info.get("state") == "FAILED":
                return VideoStatusArtifact(provider_job_id=job_id, status="failed", error="The video file failed")
            if info.get("state") != "ACTIVE":
                return VideoStatusArtifact(provider_job_id=job_id, status="processing")
            link = f"{self.BASE_URL}/files/{name}:download?alt=media"
        return self._finished(job_id, link)

    @staticmethod
    def _video(body: dict) -> Optional[dict]:
        for step in reversed(body.get("steps") or []):
            if step.get("type") == "model_output":
                for part in step.get("content") or []:
                    if part.get("type") == "video" and (part.get("data") or part.get("uri")):
                        return part
        return None

    def _is_google(self, url: str) -> bool:
        parsed = httpx.URL(url)
        return parsed.scheme == "https" and parsed.host == self.HOST

    def download_video(self, url: str) -> bytes:
        headers = {"x-goog-api-key": self._require_key()} if self._is_google(url) else {}
        response = self._check(self._send("GET", url, timeout=DOWNLOAD_TIMEOUT, headers=headers))
        if not url.startswith(f"{self.BASE_URL}/interactions/"):
            return response.content
        video = self._video(self._json(response)) or {}
        if not video.get("data"):
            raise ProviderError("upstream", "Gemini Omni returned no video data", provider=self.provider_name)
        return base64.b64decode(video["data"])
