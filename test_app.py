"""Exercise the browser app's main recording scenarios without a browser."""

import unittest
from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def test_example_diverse_and_overflow(self):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.metric[0].value, "2")
        app.sidebar.selectbox[0].select("Diverse batch").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.metric[0].value, "16")
        app.sidebar.selectbox[0].select("Repeated inputs / overflow").run()
        app.sidebar.checkbox[0].check().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.metric[0].value, "4")
        self.assertEqual(app.metric[2].value, "12")
        app.selectbox(key="inspected_token").select(7).run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("All selected routes were dropped" in item.value for item in app.info))


if __name__ == "__main__":
    unittest.main()
