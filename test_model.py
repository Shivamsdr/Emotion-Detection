import argparse
from pathlib import Path

import cv2

from model import EmotionDetector, draw_predictions


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run facial emotion detection on a static image.')
    parser.add_argument('image', nargs='?', default='images/test.jpg', help='Path to input image')
    parser.add_argument('-o', '--output', default=None, help='Optional path to save annotated image')
    parser.add_argument('--show', action='store_true', help='Display annotated image in a window')
    parser.add_argument('--no-bars', action='store_true', help='Hide top-3 emotion probability bars')
    args = parser.parse_args(argv)

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f'Cannot read image: {args.image}')

    detector = EmotionDetector()
    predictions = detector.analyze_frame(image)
    if not predictions:
        raise SystemExit('No frontal face detected. Try a clearer photo.')

    for i, (x, y, w, h, results) in enumerate(predictions, 1):
        print(f'\nFace {i} (x={x}, y={y}, w={w}, h={h}):')
        for result in results:
            print(f"{result['label']}: {result['score']:.2%}")

    if args.output or args.show:
        annotated = draw_predictions(image.copy(), predictions, show_top_bars=not args.no_bars)
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(out_path), annotated):
                raise SystemExit(f'Failed to write output image: {args.output}')
            print(f'\nSaved annotated image to {out_path}')
        if args.show:
            title = f'Emotion Detection: {Path(args.image).name} (Press any key to close)'
            cv2.imshow(title, annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
