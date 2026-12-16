import unittest

from domain.finqa.tools.search_report import search_report


REPORT = """
Apple reported total revenue of 394.3 billion dollars in 2022.
The company reported operating income of 119.4 billion dollars.
Net income for the year was 99.8 billion dollars.
Research and development expenses were 26.3 billion dollars.
"""


class TestSearchReport(unittest.TestCase):

    def test_retrieves_relevant_sentence(self):
        result = search_report("total revenue", REPORT)
        self.assertTrue(result["success"])
        self.assertIn("394.3", result["results"][0]["text"])

    def test_retrieves_net_income(self):
        result = search_report("net income", REPORT)
        self.assertIn("99.8", result["results"][0]["text"])

    def test_respects_top_k(self):
        result = search_report("income revenue", REPORT, top_k=2)
        self.assertLessEqual(len(result["results"]), 2)

    def test_empty_query(self):
        self.assertFalse(search_report("", REPORT)["success"])

    def test_empty_report(self):
        self.assertFalse(search_report("revenue", "")["success"])

    def test_invalid_top_k(self):
        self.assertFalse(search_report("revenue", REPORT, top_k=0)["success"])

    def test_no_match(self):
        result = search_report("cryptocurrency", REPORT)
        self.assertEqual(result["results"], [])


if __name__ == "__main__":
    unittest.main()


class TestStructuredFinQAReport(unittest.TestCase):

    def setUp(self):
        self.pre_text = [
            "The company reported strong financial performance."
        ]
        self.table = [
            ["Metric", "2022", "2021"],
            ["Total revenue", "394.3", "365.8"],
            ["Operating income", "119.4", "108.9"],
            ["Net income", "99.8", "94.7"],
        ]
        self.post_text = [
            "Revenue increased compared with the previous year."
        ]

    def test_retrieves_table_row(self):
        result = search_report(
            "total revenue 2022",
            pre_text=self.pre_text,
            table=self.table,
            post_text=self.post_text,
        )

        self.assertTrue(result["success"])
        self.assertIn("394.3", result["results"][0]["text"])
        self.assertEqual(result["results"][0]["source"], "table")

    def test_retrieves_text_passage(self):
        result = search_report(
            "strong financial performance",
            pre_text=self.pre_text,
            table=self.table,
            post_text=self.post_text,
        )

        self.assertEqual(result["results"][0]["source"], "pre_text")

    def test_preserves_table_row_index(self):
        result = search_report(
            "operating income",
            table=self.table,
        )

        self.assertEqual(result["results"][0]["index"], 2)
