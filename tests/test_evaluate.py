import json
import tempfile
import unittest
from pathlib import Path
from evaluate import evaluate, token_f1

class EvaluationTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(token_f1('Hello, WORLD!', 'hello world'), 1)

    def test_repeated_tokens(self):
        self.assertAlmostEqual(token_f1('a a b', 'a b'), 0.8)

    def test_empty(self):
        self.assertEqual(token_f1('', ''), 1)
        self.assertEqual(token_f1('', 'a'), 0)

    def test_sample(self):
        result = evaluate(Path(__file__).resolve().parents[1] / 'sample.jsonl')
        self.assertEqual(result['count'], 3)
        self.assertAlmostEqual(result['exact_match'], 1 / 3)

    def test_invalid_and_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'data.jsonl'
            path.write_text('{}\n')
            with self.assertRaisesRegex(ValueError, 'Line 1'):
                evaluate(path)
            row = json.dumps({'id': 'a', 'reference': 'x', 'prediction': 'x'})
            path.write_text(row + '\n' + row)
            with self.assertRaisesRegex(ValueError, 'Line 2'):
                evaluate(path)
