# DeepTrust — Deepfake Trust & Attribution System

## Setup (do this first, takes ~5 min)

```bash
cd backend
pip install -r requirements.txt
python app.py
```

Then open `frontend/index.html` in your browser.

## Architecture

```
User uploads image/video
        ↓
Frontend (HTML/JS)  →  Flask Backend (port 5000)
                              ↓
                1. Metadata Check (Pillow EXIF)
                2. Face Detection (MTCNN)
                3. FFT Frequency Analysis (OpenCV + NumPy)
                4. EfficientNet Feature Analysis (timm)
                              ↓
                  JSON: { trust_score, risk_level, verdict, criteria }
                              ↓
                  Frontend renders breakdown card
```

## What each module does

| Module | What it detects |
|---|---|
| Metadata | Missing EXIF, suspicious software tags, timestamp gaps |
| MTCNN | Low-confidence face detections, blur artifacts in face regions |
| FFT | GAN grid artifacts, abnormal high-frequency energy |
| EfficientNet | Feature variance anomalies (GAN over-smoothing signatures) |

## Trust Score

- **75-100** → LIKELY AUTHENTIC (LOW risk)
- **50-74** → SUSPICIOUS (MEDIUM risk)
- **30-49** → LIKELY MANIPULATED (HIGH risk)
- **0-29** → DEEPFAKE DETECTED (CRITICAL risk)

## For demo — test files

Use images/videos from:
- FaceForensics++ dataset (public samples on GitHub)
- thispersondoesnotexist.com (generates deepfake faces)
- Any real photo from your phone (should score high)
