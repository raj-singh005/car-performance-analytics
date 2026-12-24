from pathlib import Path
from unittest import TestCase
from streamlit.testing.v1 import AppTest

class Dashboard(TestCase):
    def test_default_data(self):
        script = "app.py"
        if Path("dashboard.py").exists():
            from pipeline import run
            run()
            script = "dashboard.py"
        app = AppTest.from_file(script).run(timeout=90)
        self.assertFalse(app.exception, [e.message for e in app.exception])
        self.assertFalse(app.error)
        self.assertGreaterEqual(len(app.metric), 2)
