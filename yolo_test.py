from ultralytics import YOLO
import time
import os
import psutil

model = YOLO("yolov8n.pt")

start = time.perf_counter()
process = psutil.Process(os.getpid())
start_ram_mb = process.memory_info().rss / 1024**2

results = model("./uploads/dog-in-grass.jpg")

end = time.perf_counter()
end_ram_mb = process.memory_info().rss / 1024**2
ram_usage_mb = end_ram_mb - start_ram_mb

print((end - start) * 1000)
print(f"RAM usage increase: {ram_usage_mb:.2f} MB, Starting RAM {start_ram_mb:.2f}, Ending RAM {end_ram_mb:.2f}")