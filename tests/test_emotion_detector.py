from pathlib import Path

import cv2
import numpy as np
import pytest

import main as webcam_app
import test_model
from model import EmotionDetector, draw_predictions


@pytest.fixture(scope='module')
def detector():
    return EmotionDetector()


def test_empty_inputs_are_safe(detector):
    assert detector.detect_faces(None) == ()
    assert detector.detect_faces(np.empty((0, 0, 3), dtype=np.uint8)) == ()
    assert detector.predict(None) == []
    assert detector.predict(np.empty((0, 0, 3), dtype=np.uint8)) == []
    assert detector.analyze_frame(None) == []


def test_draw_predictions_handles_edge_boxes():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    predictions = [
        (
            100,
            5,
            55,
            55,
            [
                {'label': 'happy', 'score': 0.92},
                {'label': 'neutral', 'score': 0.05},
                {'label': 'surprise', 'score': 0.03},
            ],
        ),
        (10, 10, 40, 40, []),
    ]
    out = draw_predictions(frame.copy(), predictions, show_top_bars=True)
    assert out.shape == frame.shape
    assert np.any(out != 0)


def test_analyze_sample_image(detector):
    sample_path = Path('images/test.jpg')
    if not sample_path.exists():
        pytest.skip('images/test.jpg not present')
    image = cv2.imread(str(sample_path))
    assert image is not None

    predictions = detector.analyze_frame(image)
    assert len(predictions) >= 1

    x, y, w, h, results = predictions[0]
    assert w > 0 and h > 0
    assert len(results) == 7
    assert results[0]['label'] == 'happy'
    assert results[0]['score'] > 0.5


def test_cli_static_image_output(tmp_path):
    sample_path = Path('images/test.jpg')
    if not sample_path.exists():
        pytest.skip('images/test.jpg not present')
    output_file = tmp_path / 'annotated.jpg'
    test_model.main([str(sample_path), '--output', str(output_file)])
    assert output_file.exists()
    saved = cv2.imread(str(output_file))
    assert saved is not None and saved.size > 0


def test_cli_static_image_errors(tmp_path):
    with pytest.raises(SystemExit):
        test_model.main([str(tmp_path / 'does_not_exist.jpg')])

    blank_path = tmp_path / 'blank.jpg'
    cv2.imwrite(str(blank_path), np.full((200, 200, 3), 180, dtype=np.uint8))
    with pytest.raises(SystemExit):
        test_model.main([str(blank_path)])


def test_main_cli_validation_and_headless_video(tmp_path):
    with pytest.raises(SystemExit):
        webcam_app.main(['--interval', '0'])

    video_path = tmp_path / 'sample.avi'
    sample_path = Path('images/test.jpg')
    if sample_path.exists():
        image = cv2.imread(str(sample_path))
    else:
        image = np.full((240, 320, 3), 120, dtype=np.uint8)
    assert image is not None
    height, width = image.shape[:2]
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*'MJPG'),
        10.0,
        (width, height),
    )
    assert writer.isOpened()
    for _ in range(4):
        writer.write(image)
    writer.release()

    webcam_app.main(['--source', str(video_path), '--interval', '2', '--headless', '--max-frames', '3'])
