import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

from sayyad.api import make_handler
from sayyad.features import MODEL_FEATURES, extract_features
from sayyad.model import predict


class TinyModel:
    """Stand-in with the predict_proba shape, trained on nothing.

    Scores a URL by two features so tests can assert end-to-end plumbing
    (feature order, probability, verdict, reasons) without the dataset.
    """

    def predict_proba(self, rows):
        out = []
        for row in rows:
            feats = dict(zip(MODEL_FEATURES, row))
            score = 0.9 if (feats["has_ip_host"] or feats["brand_in_host"]) else 0.05
            out.append([1 - score, score])
        return out


class TestPredict(unittest.TestCase):
    def test_predict_with_model(self):
        result = predict("http://203.0.113.9/login", model=TinyModel())
        self.assertEqual(result["mode"], "model")
        self.assertEqual(result["verdict"], "phishing")
        self.assertGreater(result["probability"], 0.7)
        self.assertTrue(result["reasons"])
        self.assertEqual(result["features"]["has_ip_host"], 1)

    def test_predict_clean_url(self):
        result = predict("https://www.example.com/", model=TinyModel())
        self.assertEqual(result["verdict"], "legitimate")
        self.assertLess(result["probability"], 0.4)

    def test_features_in_result_match_extractor(self):
        url = "https://sub.example.co.uk/path?q=1"
        result = predict(url, model=TinyModel())
        self.assertEqual(result["features"], extract_features(url))


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(TinyModel())
        )
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def _post(self, payload):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/predict",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())

    def test_health(self):
        with urllib.request.urlopen(
            f"http://127.0.0.1:{self.port}/health", timeout=5
        ) as response:
            body = json.loads(response.read())
        self.assertEqual(body, {"status": "ok", "mode": "model"})

    def test_predict_endpoint(self):
        status, body = self._post({"url": "http://198.51.100.7/verify"})
        self.assertEqual(status, 200)
        self.assertEqual(body["verdict"], "phishing")
        self.assertIn("reasons", body)

    def test_predict_missing_url_is_400(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post({})
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
