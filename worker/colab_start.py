"""
Colab quick start:

!git clone https://github.com/Oleg4311/kamarello_hack.git
%cd kamarello_hack
!pip install -r worker/requirements.txt

import os
os.environ["BACKEND_URL"] = "https://kamarello-backend.onrender.com"
os.environ["WORKER_TOKEN"] = "PASTE_RENDER_WORKER_TOKEN"
os.environ["LENTA_DETECTOR_MODEL_PATH"] = "/content/best.pt"  # or repo/backend/models/detector.pt
os.environ["LENTA_USE_CV_DETECTOR"] = "1"
os.environ["LENTA_USE_OCR"] = "1"
os.environ["LENTA_OCR_ENGINE"] = "auto"
os.environ["LENTA_USE_LLM_REFINER"] = "0"
os.environ["LENTA_MAX_CROPS_PER_VIDEO"] = "80"

!python worker/worker.py
"""
