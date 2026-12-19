import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from fashion_cnn import CLASS_NAMES
from fashion_cnn.data import normalize, preprocess_image
from fashion_cnn.metrics import expected_calibration_error, evaluate_model


class DataTests(unittest.TestCase):
    def test_dataset_labels(self):
        self.assertEqual(len(CLASS_NAMES), 10)
        self.assertEqual(CLASS_NAMES[9], "Ankle boot")

    def test_normalization(self):
        x = np.full((2, 28, 28), 255, dtype=np.uint8)
        result = normalize(x)
        self.assertEqual(result.shape, (2, 28, 28, 1))
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(float(result.max()), 1.0)

    def test_invalid_shape(self):
        with self.assertRaises(ValueError):
            normalize(np.zeros((28, 28)))

    def test_white_background_inversion(self):
        a = np.full((80, 80), 255, dtype=np.uint8)
        a[20:60, 30:50] = 0
        result = preprocess_image(Image.fromarray(a))
        self.assertEqual(result.shape, (1, 28, 28, 1))
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(float(result[0, 0, 0, 0]), 0.0)
        self.assertGreater(float(result[0, 14, 14, 0]), 0.9)

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            preprocess_image(Image.new("L", (28, 28), 255))


class MetricTests(unittest.TestCase):
    def test_calibration(self):
        probs = np.array([[1.,0.], [0.,1.]])
        error, bins = expected_calibration_error(probs, np.array([0,1]))
        self.assertEqual(error, 0.0)
        self.assertEqual(bins[-1][2], 2)

    def test_export_evaluation(self):
        class FakeModel:
            def predict(self, x, **kwargs):
                probs = np.eye(10, dtype=np.float32)
                probs[0] = probs[1]
                return probs
            def count_params(self):
                return 123
        with tempfile.TemporaryDirectory() as path:
            metrics = evaluate_model(FakeModel(), np.zeros((10,28,28,1)),
                                     np.arange(10), path)
            self.assertAlmostEqual(metrics["test_accuracy"], 0.9)
            for name in ("metrics.json", "classification_report.csv", "confusion_matrix.png",
                         "per_class_f1.png", "calibration.png", "errors.png"):
                self.assertTrue((Path(path) / name).is_file())


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow not installed")
class ModelTests(unittest.TestCase):
    def test_forward_and_gradcam(self):
        from fashion_cnn.model import build_model, gradcam
        model = build_model()
        image = np.random.default_rng(42).random((1,28,28,1), dtype=np.float32)
        output = model(image, training=False).numpy()
        self.assertEqual(output.shape, (1,10))
        np.testing.assert_allclose(output.sum(axis=1), 1, atol=1e-5)
        heatmap = gradcam(model, image)
        self.assertEqual(heatmap.shape, (7,7))
        self.assertTrue(np.all(np.isfinite(heatmap)))
        self.assertTrue(np.all((heatmap >= 0) & (heatmap <= 1)))

    def test_training_step_and_save(self):
        import tensorflow as tf
        from fashion_cnn.model import build_model
        model = build_model()
        image = np.random.default_rng(1).random((2,28,28,1), dtype=np.float32)
        labels = np.array([0, 1])
        model.train_on_batch(image, labels)
        with tempfile.TemporaryDirectory() as path:
            target = Path(path) / "test.keras"
            model.save(target)
            loaded = tf.keras.models.load_model(target, compile=False)
            np.testing.assert_allclose(model(image, training=False).numpy(),
                                       loaded(image, training=False).numpy(), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
