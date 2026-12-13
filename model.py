import cv2
from PIL import Image
from transformers import pipeline

EMOTION_COLORS = {
    'happy': (60, 200, 80),
    'surprise': (0, 200, 255),
    'neutral': (200, 200, 200),
    'sad': (220, 130, 50),
    'fear': (200, 80, 180),
    'disgust': (70, 160, 130),
    'angry': (60, 60, 230),
}
DEFAULT_COLOR = (0, 220, 0)


class EmotionDetector:
    def __init__(
        self,
        model_name='trpakov/vit-face-expression',
        device=-1,
        scale_factor=1.1,
        min_neighbors=5,
        min_size=(60, 60),
    ):
        self.classifier = pipeline('image-classification', model=model_name, device=device)
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_detector = cv2.CascadeClassifier(cascade_path)
        if self.face_detector.empty():
            raise RuntimeError(f'Could not load face detector from {cascade_path}')
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect_faces(self, frame):
        if frame is None or frame.size == 0:
            return ()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return self.face_detector.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )

    def predict(self, face, top_k=7):
        if face is None or face.size == 0:
            return []
        rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        return self.classifier(Image.fromarray(rgb), top_k=top_k)

    def analyze_frame(self, frame, top_k=7):
        if frame is None or frame.size == 0:
            return []
        height, width = frame.shape[:2]
        predictions = []
        for x, y, w, h in self.detect_faces(frame):
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(width, x1 + int(w)), min(height, y1 + int(h))
            if x2 <= x1 or y2 <= y1:
                continue
            results = self.predict(frame[y1:y2, x1:x2], top_k=top_k)
            if results:
                predictions.append((x1, y1, x2 - x1, y2 - y1, results))
        return predictions


def draw_predictions(frame, predictions, show_top_bars=False):
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    for x, y, w, h, results in predictions:
        if not results:
            continue
        best = max(results, key=lambda item: item['score'])
        color = EMOTION_COLORS.get(best['label'].lower(), DEFAULT_COLOR)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        label = f"{best['label']}: {best['score']:.1%}"
        (text_w, text_h), baseline = cv2.getTextSize(label, font, 0.6, 2)
        label_x = max(0, min(x, width - text_w - 10)) if width > text_w + 10 else 0
        pill_top = max(0, y - text_h - baseline - 8)
        pill_bottom = max(text_h + baseline + 8, y)
        pill_right = min(width, label_x + text_w + 10)
        cv2.rectangle(frame, (label_x, pill_top), (pill_right, pill_bottom), color, -1)
        cv2.putText(
            frame,
            label,
            (label_x + 5, pill_bottom - baseline - 4),
            font,
            0.6,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )

        if show_top_bars:
            top_items = sorted(results, key=lambda item: item['score'], reverse=True)[:3]
            panel_w = 148
            panel_h = len(top_items) * 18 + 8
            bar_x = x + w + 8 if x + w + panel_w + 8 <= width else max(4, x)
            bar_y = y if x + w + panel_w + 8 <= width else max(0, min(height - panel_h, y + h + 8))
            cv2.rectangle(
                frame,
                (bar_x - 4, bar_y - 4),
                (min(width, bar_x + panel_w), min(height, bar_y + panel_h - 4)),
                (25, 25, 25),
                -1,
            )
            for idx, item in enumerate(top_items):
                row_y = bar_y + idx * 18
                if row_y + 12 > height:
                    break
                bar_color = EMOTION_COLORS.get(item['label'].lower(), DEFAULT_COLOR)
                bar_len = int(68 * max(0.0, min(1.0, item['score'])))
                cv2.rectangle(frame, (bar_x, row_y), (bar_x + 68, row_y + 10), (65, 65, 65), -1)
                if bar_len > 0:
                    cv2.rectangle(frame, (bar_x, row_y), (bar_x + bar_len, row_y + 10), bar_color, -1)
                cv2.putText(
                    frame,
                    f"{item['label'][:3]} {item['score']:.0%}",
                    (bar_x + 74, row_y + 9),
                    font,
                    0.4,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )
    return frame
