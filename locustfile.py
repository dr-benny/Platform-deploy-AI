"""Load test for the cell detection API.

    pip install locust
    locust -f locustfile.py --host http://localhost:8080

Then open http://localhost:8089, or run headless:

    locust -f locustfile.py --host http://localhost:8080 \
        --headless -u 16 -r 4 -t 60s

Set IMAGE_DIR to a folder of test images (default: ./samples).
"""
import os
import random

from locust import HttpUser, between, task

IMAGE_DIR = os.environ.get("IMAGE_DIR", os.path.join(os.path.dirname(__file__), "samples"))
IMAGES = [
    os.path.join(IMAGE_DIR, f)
    for f in sorted(os.listdir(IMAGE_DIR))
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]


class Clinician(HttpUser):
    wait_time = between(0.5, 1.5)

    def _upload(self, path):
        with open(random.choice(IMAGES), "rb") as f:
            self.client.post(path, files={"image": f}, name=path)

    @task(3)
    def detect_json(self):
        self._upload("/detect.json")

    @task(1)
    def detect_image(self):
        self._upload("/detect")
