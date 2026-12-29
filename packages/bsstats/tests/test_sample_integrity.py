"""Check analysis units and valid correction families through the public engine."""
import unittest

from scipy import stats

from bsstats import engine


def request(records, method, params, **design):
    return {"sources": [{"alias": "obs", "records": records}],
            "operations": [], "outputs": {},
            "design": {"unit": "subject", "subject": "subject_id", "missing": "drop", **design},
            "methods": [{"method": method, "params": params}]}


class SampleIntegrityTests(unittest.TestCase):
    def test_paired_t_matches_by_id(self):
        rows = [dict(subject_id=sid, condition=level, value=v)
                for sid, pre, post in [("01", 10, 12), ("1", 8, 9), ("03", 15, 16),
                                       ("04", 7, 7), ("05", 9, None), ("06", None, None)]
                for level, v in [("pre", pre), ("post", post)]]
        rows = rows[::2] + rows[::-2]
        req = request(rows, "paired_t", dict(value="value", group="condition", levels=["pre", "post"]),
                      paired=True)
        plan = engine.preview(req)
        sample = plan["methods"][0]["sample"]
        self.assertEqual(sample["n_incomplete_subjects"], 2)
        self.assertEqual((sample["n_subjects"], sample["n_observations"]), (4, 8))
        result = engine.run(req, confirm_plan=plan["confirmation_token"])
        row = result["results"][0]["rows"][0]
        self.assertEqual((row["n"], row["df"]), (4, 3))
        self.assertAlmostEqual(row["p_value"], stats.ttest_rel([10, 8, 15, 7], [12, 9, 16, 7]).pvalue)
        rows.append(rows[0].copy())
        with self.assertRaisesRegex(ValueError, "重复"):
            engine.preview(req)

    def test_constant_column_does_not_inflate_family(self):
        rows = [dict(subject_id=str(i), a=i, b=b, c=i % 3, fixed=1)
                for i, b in enumerate([2, 1, 4, 3, 6, 7, 10, 8])]
        req = request(rows, "correlation_matrix",
                      dict(columns=["a", "b", "c", "fixed"], coefficient="pearson", correction="bonferroni"))
        plan = engine.preview(req)
        self.assertEqual(plan["methods"][0]["candidate_pairs"], 6)
        result = engine.run(req, confirm_plan=plan["confirmation_token"])
        self.assertEqual(result["status"], "partial")
        cells = result["results"][0]["rows"]
        self.assertEqual(sum("issue" in cell for cell in cells), 3)
        for cell in cells:
            if "issue" in cell:
                self.assertIsNone(cell["p_corrected"])
            else:
                self.assertEqual(cell["family_size"], 3)
                self.assertAlmostEqual(cell["p_corrected"], min(1., 3 * cell["p_value"]))
