import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

from app.llm import get_support_time_context


class LLMTimeContextTests(unittest.TestCase):
    def test_within_support_hours_true(self):
        knowledge = {"support_hours": "Mon-Fri, 9am-5pm EST"}
        now = datetime(2026, 2, 20, 15, 30, tzinfo=ZoneInfo("UTC"))  # Friday 10:30 AM EST
        ctx = get_support_time_context(knowledge, "America/New_York", now=now)
        self.assertEqual(ctx["within_support_hours_now"], "YES")

    def test_within_support_hours_false_weekend(self):
        knowledge = {"support_hours": "Mon-Fri, 9am-5pm EST"}
        now = datetime(2026, 2, 21, 16, 0, tzinfo=ZoneInfo("UTC"))  # Saturday 11:00 AM EST
        ctx = get_support_time_context(knowledge, "America/New_York", now=now)
        self.assertEqual(ctx["within_support_hours_now"], "NO")

    def test_within_support_hours_false_after_hours(self):
        knowledge = {"support_hours": "Mon-Fri, 9am-5pm EST"}
        now = datetime(2026, 2, 20, 0, 30, tzinfo=ZoneInfo("UTC"))  # Thursday 7:30 PM EST
        ctx = get_support_time_context(knowledge, "America/New_York", now=now)
        self.assertEqual(ctx["within_support_hours_now"], "NO")

    def test_with_unknown_schedule(self):
        knowledge = {"support_hours": "Weekdays"}
        now = datetime(2026, 2, 20, 15, 30, tzinfo=ZoneInfo("UTC"))
        ctx = get_support_time_context(knowledge, "America/New_York", now=now)
        self.assertEqual(ctx["within_support_hours_now"], "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
