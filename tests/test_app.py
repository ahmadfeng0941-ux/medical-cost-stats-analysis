import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_FILE = PROJECT_ROOT / "app.py"


class MedicalCostAppTests(unittest.TestCase):
    def run_app(self, selection=None, app=None):
        app = app or AppTest.from_file(str(APP_FILE), default_timeout=90).run()
        self.assertFalse(app.exception, [error.message for error in app.exception])
        if selection is not None:
            app.selectbox[4].select(selection).run()
            self.assertFalse(app.exception, [error.message for error in app.exception])
        return app

    def test_initial_render_has_four_tabs(self):
        app = self.run_app()
        self.assertEqual(len(app.tabs), 4)

    def test_tab_four_test_selectors_and_options(self):
        app = self.run_app()
        choices = [
            ("One-sample t-test", ["Numeric response"]),
            ("Independent Welch t-test", ["Numeric response", "Grouping variable", "First group", "Second group"]),
            ("One-way ANOVA", ["Numeric response", "Grouping variable"]),
            ("Chi-square test", ["Row categorical variable", "Column variable"]),
            ("Pearson / Spearman correlation", ["Numeric predictor", "Numeric response"]),
        ]
        for test_name, required_labels in choices:
            with self.subTest(test=test_name):
                app.selectbox[4].select(test_name).run()
                self.assertFalse(app.exception, [error.message for error in app.exception])
                labels = [widget.label for widget in app.selectbox]
                for label in required_labels:
                    self.assertIn(label, labels)
                self.assertTrue(app.info, f"No p-value interpretation for {test_name}")

    def test_all_chart_options_render(self):
        app = self.run_app()
        for chart in ["Histogram", "Box plot", "Bar chart", "Scatter plot", "Correlation heatmap"]:
            with self.subTest(chart=chart):
                app.selectbox[2].select(chart).run()
                self.assertFalse(app.exception, [error.message for error in app.exception])


if __name__ == "__main__":
    unittest.main(verbosity=2)
