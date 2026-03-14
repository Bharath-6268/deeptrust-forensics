import cv2
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS
import os
import json
import torch
import timm
from torchvision import transforms
from facenet_pytorch import MTCNN
import warnings
warnings.filterwarnings('ignore')


class DeepfakeAnalyzer:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[INFO] Using device: {self.device}")

        # MTCNN for face detection
        self.mtcnn = MTCNN(keep_all=True, device=self.device)

        # EfficientNet feature extractor (pretrained on ImageNet)
        self.efficientnet = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0)
        self.efficientnet.eval()
        self.efficientnet.to(self.device)

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    # ─── Public Entry Point ──────────────────────────────────────────────────

    def analyze(self, filepath: str, suffix: str) -> dict:
        is_video = suffix in ['.mp4', '.avi', '.mov', '.mkv', '.webm']
        if is_video:
            return self._analyze_video(filepath)
        else:
            return self._analyze_image(filepath)

    # ─── Image Analysis ──────────────────────────────────────────────────────

    def _analyze_image(self, filepath: str) -> dict:
        img_pil = Image.open(filepath).convert('RGB')
        img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

        criteria = {}

        # 1. Metadata check
        meta_result = self._check_metadata(filepath, img_pil)
        criteria['metadata'] = meta_result

        # 2. Face detection with MTCNN
        face_result = self._check_faces(img_pil)
        criteria['face_detection'] = face_result

        # 3. FFT frequency analysis
        fft_result = self._fft_analysis(img_cv)
        criteria['frequency_analysis'] = fft_result

        # 4. EfficientNet feature consistency
        effnet_result = self._efficientnet_analysis(img_pil, face_result.get('faces', []))
        criteria['efficientnet_analysis'] = effnet_result

        # Compute trust score
        trust_score, verdict, risk_level = self._compute_score(criteria)

        return {
            'type': 'image',
            'trust_score': trust_score,
            'risk_level': risk_level,
            'verdict': verdict,
            'criteria': criteria,
            'explanation': self._generate_explanation(criteria, trust_score, verdict)
        }

    # ─── Video Analysis ──────────────────────────────────────────────────────

    def _analyze_video(self, filepath: str) -> dict:
        cap = cv2.VideoCapture(filepath)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        sample_interval = max(1, total_frames // 10)  # sample 10 frames

        frame_scores = []
        fft_scores = []
        face_counts = []

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_interval == 0:
                frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                fft_r = self._fft_analysis(frame)
                fft_scores.append(fft_r['score'])

                face_r = self._check_faces(frame_pil)
                face_counts.append(face_r.get('face_count', 0))

                effnet_r = self._efficientnet_analysis(frame_pil, face_r.get('faces', []))
                frame_scores.append(effnet_r['score'])

            frame_idx += 1
        cap.release()

        # Aggregate
        avg_fft = float(np.mean(fft_scores)) if fft_scores else 50.0
        avg_effnet = float(np.mean(frame_scores)) if frame_scores else 50.0
        face_variance = float(np.var(face_counts)) if face_counts else 0.0

        criteria = {
            'metadata': {
                'score': 40.0,
                'flags': ['Video metadata stripped or unavailable'],
                'detail': f'Duration: {total_frames/max(fps,1):.1f}s, FPS: {fps:.1f}, Frames sampled: {len(frame_scores)}'
            },
            'face_detection': {
                'score': max(0, 80 - face_variance * 5),
                'face_count': int(np.mean(face_counts)) if face_counts else 0,
                'flags': ['High face count variance across frames'] if face_variance > 2 else [],
                'detail': f'Avg faces per frame: {np.mean(face_counts):.1f}, variance: {face_variance:.2f}'
            },
            'frequency_analysis': {
                'score': avg_fft,
                'flags': ['Unnatural frequency patterns detected'] if avg_fft < 50 else [],
                'detail': f'Average FFT anomaly score: {avg_fft:.1f}'
            },
            'efficientnet_analysis': {
                'score': avg_effnet,
                'flags': ['Feature inconsistencies across frames'] if avg_effnet < 50 else [],
                'detail': f'Average EfficientNet consistency score: {avg_effnet:.1f}'
            }
        }

        trust_score, verdict, risk_level = self._compute_score(criteria)
        return {
            'type': 'video',
            'trust_score': trust_score,
            'risk_level': risk_level,
            'verdict': verdict,
            'criteria': criteria,
            'explanation': self._generate_explanation(criteria, trust_score, verdict)
        }

    # ─── Individual Checks ───────────────────────────────────────────────────

    def _check_metadata(self, filepath: str, img_pil: Image.Image) -> dict:
        score = 100.0
        flags = []
        details = []

        try:
            exif_data = img_pil._getexif()
            if not exif_data:
                score -= 30
                flags.append('No EXIF metadata found — stripped or synthetically generated')
            else:
                exif = {TAGS.get(k, k): v for k, v in exif_data.items()}
                details.append(f"Camera: {exif.get('Make', '?')} {exif.get('Model', '?')}")

                if 'DateTimeOriginal' not in exif:
                    score -= 15
                    flags.append('No capture timestamp in EXIF')
                if 'GPSInfo' not in exif and 'Make' in exif:
                    score -= 5
                    flags.append('GPS info absent (minor)')
                if 'Software' in exif:
                    sw = str(exif['Software'])
                    suspicious_sw = ['photoshop', 'gimp', 'stable diffusion', 'midjourney', 'dall-e']
                    if any(s in sw.lower() for s in suspicious_sw):
                        score -= 40
                        flags.append(f'Suspicious software tag: {sw}')
                    else:
                        details.append(f"Software: {sw}")
        except Exception:
            score -= 20
            flags.append('Could not parse EXIF metadata')

        # File modification vs creation time check
        try:
            stat = os.stat(filepath)
            time_diff = abs(stat.st_mtime - stat.st_ctime)
            if time_diff > 3600:
                score -= 10
                flags.append(f'File modified significantly after creation ({time_diff/3600:.1f}h gap)')
        except Exception:
            pass

        score = max(0.0, min(100.0, score))
        return {
            'score': round(score, 1),
            'flags': flags,
            'detail': ', '.join(details) if details else 'Limited metadata available'
        }

    def _check_faces(self, img_pil: Image.Image) -> dict:
        score = 70.0
        flags = []
        faces_list = []

        try:
            boxes, probs = self.mtcnn.detect(img_pil)
            if boxes is None or len(boxes) == 0:
                return {
                    'score': 60.0,
                    'face_count': 0,
                    'faces': [],
                    'flags': ['No faces detected'],
                    'detail': 'No human faces found in the media'
                }

            face_count = len(boxes)
            for i, (box, prob) in enumerate(zip(boxes, probs)):
                if prob < 0.9:
                    score -= 10
                    flags.append(f'Face {i+1}: Low detection confidence ({prob:.2f}) — may be synthetic')
                faces_list.append({
                    'box': [round(float(x), 1) for x in box],
                    'confidence': round(float(prob), 3)
                })

            # Check face region for blending artifacts
            img_np = np.array(img_pil)
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = [int(v) for v in box]
                face_region = img_np[max(0,y1):y2, max(0,x1):x2]
                if face_region.size > 0:
                    blur_score = self._estimate_blur(face_region)
                    if blur_score < 20:
                        score -= 15
                        flags.append(f'Face {i+1}: Unusual sharpness pattern (possible GAN artifact)')

        except Exception as e:
            score = 50.0
            flags.append(f'Face analysis error: {str(e)[:50]}')

        score = max(0.0, min(100.0, score))
        return {
            'score': round(score, 1),
            'face_count': len(faces_list),
            'faces': faces_list,
            'flags': flags,
            'detail': f'{len(faces_list)} face(s) detected'
        }

    def _fft_analysis(self, img_cv: np.ndarray) -> dict:
        """
        GAN-generated images often have periodic artifacts visible in FFT.
        We look for unusual spectral peaks compared to natural images.
        """
        score = 100.0
        flags = []

        try:
            gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY) if len(img_cv.shape) == 3 else img_cv
            gray = cv2.resize(gray, (256, 256))
            gray_float = np.float32(gray)

            # Apply FFT
            dft = cv2.dft(gray_float, flags=cv2.DFT_COMPLEX_OUTPUT)
            dft_shift = np.fft.fftshift(dft[:, :, 0] + 1j * dft[:, :, 1])
            magnitude = np.abs(dft_shift)
            log_magnitude = np.log1p(magnitude)

            # Normalize
            log_magnitude = (log_magnitude - log_magnitude.min()) / (log_magnitude.max() - log_magnitude.min() + 1e-8)

            # Check for unusual spectral peaks (GAN fingerprints appear as grid artifacts)
            center_y, center_x = log_magnitude.shape[0] // 2, log_magnitude.shape[1] // 2
            center_region = log_magnitude[center_y-5:center_y+5, center_x-5:center_x+5]
            outer_region = log_magnitude.copy()
            outer_region[center_y-20:center_y+20, center_x-20:center_x+20] = 0

            # Find suspicious peaks in outer region
            peak_threshold = np.mean(outer_region) + 3 * np.std(outer_region)
            suspicious_peaks = np.sum(outer_region > peak_threshold)

            if suspicious_peaks > 50:
                score -= 40
                flags.append(f'GAN grid artifacts detected in frequency domain ({suspicious_peaks} anomalous peaks)')
            elif suspicious_peaks > 20:
                score -= 20
                flags.append(f'Moderate frequency anomalies ({suspicious_peaks} peaks above threshold)')

            # Check high frequency energy ratio (deepfakes often have unnatural HF content)
            h, w = log_magnitude.shape
            hf_region = log_magnitude[:h//4, :] + log_magnitude[3*h//4:, :]
            hf_energy = np.mean(hf_region)
            total_energy = np.mean(log_magnitude)
            hf_ratio = hf_energy / (total_energy + 1e-8)

            if hf_ratio > 0.7:
                score -= 20
                flags.append('Abnormally high frequency energy — possible upsampling artifact')

            detail = f'Spectral peaks: {suspicious_peaks}, HF ratio: {hf_ratio:.2f}'

        except Exception as e:
            score = 50.0
            flags.append(f'FFT analysis error: {str(e)[:50]}')
            detail = 'FFT analysis failed'

        score = max(0.0, min(100.0, score))
        return {
            'score': round(score, 1),
            'flags': flags,
            'detail': detail
        }

    def _efficientnet_analysis(self, img_pil: Image.Image, faces: list) -> dict:
        """
        Use EfficientNet to extract deep features.
        Deepfake faces often have feature vectors that cluster differently
        from natural faces — we measure internal feature variance as a proxy.
        """
        score = 70.0
        flags = []
        detail = ''

        try:
            img_tensor = self.transform(img_pil).unsqueeze(0).to(self.device)

            with torch.no_grad():
                features = self.efficientnet(img_tensor)

            feature_np = features.cpu().numpy().flatten()

            # Feature statistics as manipulation signal
            feat_std = float(np.std(feature_np))
            feat_mean = float(np.mean(np.abs(feature_np)))
            feat_kurtosis = float(self._kurtosis(feature_np))

            # Natural images tend to have moderate std and kurtosis
            # GAN outputs often have unusually low variance (over-smooth) or spiky kurtosis
            if feat_std < 0.3:
                score -= 25
                flags.append('Unusually low feature variance — possible GAN over-smoothing')
            elif feat_std > 2.5:
                score -= 15
                flags.append('High feature variance — possible composite image')

            if feat_kurtosis > 10:
                score -= 20
                flags.append(f'Abnormal feature distribution (kurtosis: {feat_kurtosis:.1f})')

            detail = f'Feature std: {feat_std:.3f}, mean activation: {feat_mean:.3f}, kurtosis: {feat_kurtosis:.1f}'

        except Exception as e:
            score = 50.0
            flags.append(f'EfficientNet error: {str(e)[:50]}')
            detail = 'EfficientNet analysis failed'

        score = max(0.0, min(100.0, score))
        return {
            'score': round(score, 1),
            'flags': flags,
            'detail': detail
        }

    # ─── Scoring ─────────────────────────────────────────────────────────────

    def _compute_score(self, criteria: dict) -> tuple:
        weights = {
            'metadata': 0.20,
            'face_detection': 0.25,
            'frequency_analysis': 0.30,
            'efficientnet_analysis': 0.25
        }

        trust_score = 0.0
        for key, weight in weights.items():
            if key in criteria:
                trust_score += criteria[key]['score'] * weight

        trust_score = round(trust_score, 1)

        if trust_score >= 75:
            verdict = 'LIKELY AUTHENTIC'
            risk_level = 'LOW'
        elif trust_score >= 50:
            verdict = 'SUSPICIOUS'
            risk_level = 'MEDIUM'
        elif trust_score >= 30:
            verdict = 'LIKELY MANIPULATED'
            risk_level = 'HIGH'
        else:
            verdict = 'DEEPFAKE DETECTED'
            risk_level = 'CRITICAL'

        return trust_score, verdict, risk_level

    def _generate_explanation(self, criteria: dict, trust_score: float, verdict: str) -> str:
        all_flags = []
        for key, val in criteria.items():
            all_flags.extend(val.get('flags', []))

        if not all_flags:
            return f'No significant manipulation signals detected. Trust score: {trust_score}/100.'

        flag_str = '; '.join(all_flags[:4])
        return (
            f'Analysis identified {len(all_flags)} signal(s) of potential manipulation. '
            f'Key findings: {flag_str}. '
            f'Overall trust score: {trust_score}/100 — verdict: {verdict}.'
        )

    # ─── Helpers ─────────────────────────────────────────────────────────────

    def _estimate_blur(self, region: np.ndarray) -> float:
        gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY) if len(region.shape) == 3 else region
        return cv2.Laplacian(gray, cv2.CV_64F).var()

    def _kurtosis(self, data: np.ndarray) -> float:
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0.0
        return float(np.mean(((data - mean) / std) ** 4))
