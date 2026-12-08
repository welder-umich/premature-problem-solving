import unittest
from predictor import load_pipeline, make_predictor, EXAMPLES, LABELS

class TestApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predict = staticmethod(make_predictor(*load_pipeline()))

    def test_invalid_inputs(self):
        for context, response in [("", ""), (123, "x"), ("A" * 4001, "x"), ("word " * 600, "x")]:
            with self.assertRaises(ValueError):
                self.predict(context, response)

    def test_examples(self):
        for context, response in EXAMPLES:
            label, margin, timing = self.predict(context, response)
            self.assertIn(label, LABELS.values())
            self.assertGreaterEqual(float(margin), 0)
            self.assertTrue(timing.endswith(" ms"))

if __name__ == "__main__":
    unittest.main()
