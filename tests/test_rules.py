import unittest

from app.rules import detect_sensitive_reason


class RulesTests(unittest.TestCase):
    def test_sensitive_keyword_is_hard_stop(self):
        result, reason = detect_sensitive_reason("I have contacted my attorney and will file a lawsuit.")
        self.assertTrue(result)
        self.assertTrue(reason.startswith("sensitive_keyword:"))

    def test_review_only_keyword(self):
        result, reason = detect_sensitive_reason("My account seems compromised and I cannot log in.")
        self.assertEqual(result, "REVIEW_ONLY")
        self.assertTrue(reason.startswith("review_keyword:"))

    def test_abuse_keyword_is_hard_stop(self):
        result, reason = detect_sensitive_reason("This service is a scam and your support is shit.")
        self.assertTrue(result)
        self.assertTrue(reason.startswith("abuse_keyword:"))

    def test_safe_text_returns_false(self):
        result, reason = detect_sensitive_reason("Can you share the shipping ETA for order #123?")
        self.assertFalse(result)
        self.assertEqual(reason, "")


if __name__ == "__main__":
    unittest.main()
