import os
import cv2
import numpy as np
from groundingdino.util.inference import load_model, load_image, predict, annotate
from PIL import Image
import psutil
import time



class GroundingDINOPredictor:
    def __init__(self, project_root: str):
        self.project_root = project_root
        self.device = "cpu"

        self.config_path = os.path.join(
            project_root,
            "GroundingDINO",
            "groundingdino",
            "config",
            "GroundingDINO_SwinT_OGC.py",
        )
        self.weights_path = os.path.join(
            project_root,
            "weights",
            "groundingdino_swint_ogc.pth",
        )

        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Config not found: {self.config_path}")
        if not os.path.exists(self.weights_path):
            raise FileNotFoundError(f"Weights not found: {self.weights_path}")

        self.model = load_model(self.config_path, self.weights_path, device=self.device)
        

    def run(
        self,
        image_path: str,
        prompt: str,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
    ) -> tuple[str, list[dict], dict]:
        image_source, image = load_image(image_path)

        process = psutil.Process(os.getpid())
        start = time.perf_counter()
        start_ram_mb = process.memory_info().rss / 1024**2

        boxes, logits, phrases = predict(
            model=self.model,
            image=image,
            caption=prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            device=self.device,
        )
   
        end = time.perf_counter()
        inference_time_ms = (end - start) * 1000
        end_ram_mb = process.memory_info().rss / 1024**2
        ram_usage_mb = end_ram_mb - start_ram_mb


        annotated_frame = annotate(
            image_source=image_source,
            boxes=boxes,
            logits=logits,
            phrases=phrases,
        )

        outputs_dir = os.path.join(self.project_root, "outputs")
        os.makedirs(outputs_dir, exist_ok=True)

        output_filename = f"result_{os.path.basename(image_path)}"
        output_path = os.path.join(outputs_dir, output_filename)

        # annotated_frame is already in BGR here, so save it directly
        cv2.imwrite(output_path, annotated_frame)

        detections = []
        for box, logit, phrase in zip(boxes, logits, phrases):
            detections.append(
                {
                    "label": phrase,
                    "confidence": float(logit),
                    "box": [float(x) for x in box.tolist()],
                }
            )

        metrics = {
        "inference_time_ms": round(inference_time_ms, 2),
        "ram_usage": round(ram_usage_mb, 2)
        }

        print(f"Inference time: {inference_time_ms:.2f} ms")
        print(f"RAM usage increase: {ram_usage_mb:.2f} MB, Starting RAM {start_ram_mb:.2f}, Ending RAM {end_ram_mb:.2f}")

        return output_path, detections, metrics