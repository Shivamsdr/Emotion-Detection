import argparse
from datetime import datetime
from pathlib import Path
import time

import cv2

from model import EmotionDetector, draw_predictions

WINDOW_TITLE = 'Facial Expression Detection | Q/Esc to quit | S to save'


def _draw_hud(frame, fps, face_count, status_text=''):
    height, width = frame.shape[:2]
    cv2.rectangle(frame, (0, height - 28), (width, height), (20, 20, 20), -1)
    text = f'FPS: {fps:.1f} | Faces: {face_count} | Q/Esc: Quit | S: Snapshot'
    if status_text:
        text = f'{text} | {status_text}'
    cv2.putText(
        frame,
        text,
        (10, height - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description='Real-time facial emotion detection.')
    parser.add_argument('--camera', type=int, default=0, help='Webcam device index')
    parser.add_argument('--source', type=str, default=None, help='Optional video file path instead of webcam')
    parser.add_argument('--interval', type=int, default=5, help='Run inference every N frames')
    parser.add_argument('--no-flip', action='store_true', help='Disable horizontal mirror flip for webcam')
    parser.add_argument('--no-bars', action='store_true', help='Hide top-3 emotion probability bars')
    parser.add_argument('--headless', action='store_true', help='Process frames without opening a GUI window')
    parser.add_argument('--max-frames', type=int, default=0, help='Stop automatically after N frames (0 = unlimited)')
    args = parser.parse_args(argv)

    if args.interval < 1:
        parser.error('--interval must be at least 1')
    if args.max_frames < 0:
        parser.error('--max-frames must be 0 or greater')

    detector = EmotionDetector()
    capture_target = args.source if args.source is not None else args.camera
    cap = cv2.VideoCapture(capture_target)
    try:
        if not cap.isOpened():
            if args.source is not None:
                raise RuntimeError(f'Cannot open video source: {args.source}')
            raise RuntimeError('Cannot open webcam. Check permissions or try --camera 1.')
        if args.source is None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        count = 0
        predictions = []
        last_tick = time.perf_counter()
        fps = 0.0
        status_text = ''
        status_until = 0.0

        while True:
            ok, frame = cap.read()
            if not ok:
                if args.source is None:
                    print('Cannot read webcam frame.')
                break
            if args.source is None and not args.no_flip:
                frame = cv2.flip(frame, 1)

            if count % args.interval == 0:
                predictions = detector.analyze_frame(frame)

            draw_predictions(frame, predictions, show_top_bars=not args.no_bars)

            now = time.perf_counter()
            elapsed = now - last_tick
            if elapsed > 0:
                fps = 0.8 * fps + 0.2 * (1.0 / elapsed) if fps > 0 else 1.0 / elapsed
            last_tick = now

            active_status = status_text if now < status_until else ''
            _draw_hud(frame, fps, len(predictions), active_status)

            count += 1
            if not args.headless:
                cv2.imshow(WINDOW_TITLE, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), ord('Q'), 27):
                    break
                if key in (ord('s'), ord('S')):
                    Path('images').mkdir(parents=True, exist_ok=True)
                    snap_path = Path('images') / f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(snap_path), frame)
                    status_text = f'Saved {snap_path.name}'
                    status_until = time.perf_counter() + 2.5
                if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break

            if args.max_frames and count >= args.max_frames:
                break
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
