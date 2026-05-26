import base64
import json
import os
import time
import numpy as np
import cv2

MOCK_RESPONSE = {
    "object_identified": "bottle",
    "origin": "shelf",
    "theft_confirmed": True,
    "reasoning": "[MOCK] Item trajectory consistent with removal from shelf display and concealment in personal bag.",
}

COT_PROMPT = """Analyze the video frames showing a person in a retail environment.
Reason step by step:
1. Identify the object being handled. What is it?
2. Determine the object's origin: was it already in the person's possession, or did it come from a shelf/display?
3. Assess whether the action constitutes theft.

Respond ONLY with valid JSON in this exact format:
{"object_identified": "...", "origin": "...", "theft_confirmed": true/false, "reasoning": "..."}"""


class VLMClient:
    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "",
        model: str = "gpt-4o",
        mock_mode: bool = True,
        frames_to_send: int = 10,
    ):
        self.base_url = base_url
        # env var takes precedence over config value; neither is stored in git
        self.api_key = os.environ.get("OPENAI_API_KEY", "") or api_key
        self.model = model
        self.mock_mode = mock_mode
        self.frames_to_send = frames_to_send

    def verify_concealment(self, frames: list) -> dict:
        if self.mock_mode:
            return {**MOCK_RESPONSE, "timestamp": time.time()}

        try:
            from openai import OpenAI

            client = OpenAI(base_url=self.base_url, api_key=self.api_key)
            sampled = self._sample_frames(frames, self.frames_to_send)
            image_content = [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{self._encode_frame(f)}"},
                }
                for f in sampled
            ]
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": COT_PROMPT}] + image_content,
                    }
                ],
                max_tokens=512,
            )
            raw = response.choices[0].message.content.strip()
            # strip markdown code fences if present (GPT-4o frequently wraps JSON)
            if raw.startswith("```"):
                raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            result = json.loads(raw)
            result["timestamp"] = time.time()
            return result
        except Exception as e:
            return {
                "object_identified": "unknown",
                "origin": "unknown",
                "theft_confirmed": False,
                "reasoning": f"VLM call failed: {e}",
                "timestamp": time.time(),
            }

    def _encode_frame(self, frame: np.ndarray) -> str:
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return base64.b64encode(buf.tobytes()).decode("utf-8")

    def _sample_frames(self, frames: list, n: int) -> list:
        if not frames:
            return []
        if n <= 1:
            return [frames[len(frames) // 2]]
        if len(frames) <= n:
            return frames
        indices = [int(i * (len(frames) - 1) / (n - 1)) for i in range(n)]
        return [frames[i] for i in indices]
