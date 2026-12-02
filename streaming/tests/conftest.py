import base64
import cv2
import numpy as np
import pytest
import torch


class TinyTokenizer:
    def convert_tokens_to_ids(self, text):
        return {"<|vision_start|>": 10, "<|vision_end|>": 11,
                "<|image_pad|>": 12, "<|video_pad|>": 13}[text]

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        assert not tokenize
        return "".join(f"[{message['role']}]" + message["content"] for message in messages) + "[assistant]"

    def encode(self, text, add_special_tokens=False):
        return [1000 + ord(char) for char in text]


@pytest.fixture(autouse=True)
def cpu_threads():
    torch.set_num_threads(1)


@pytest.fixture
def tokenizer():
    return TinyTokenizer()


@pytest.fixture
def frame_urls():
    result = []
    for color in (10, 20, 30, 40, 50):
        frame = np.full((32, 32, 3), color, np.uint8)
        ok, data = cv2.imencode(".png", frame)
        assert ok
        result.append("data:image/png;base64," + base64.b64encode(data).decode())
    return result


def messages(urls):
    return [{"role": "system", "content": "Watch the video."},
            {"role": "user", "content": [
                *[{"type": "image_url", "image_url": {"url": url}} for url in urls],
                {"type": "text", "text": "What changed?"},
            ]}]


def simple_estimate(previous, current):
    return {"inter_cost": 0.0, "residual": (current.astype(np.float32) - previous.astype(np.float32)).transpose(2, 0, 1) / 255,
            "mv": np.zeros((2, *current.shape[:2]), np.float32)}
