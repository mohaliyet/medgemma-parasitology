"""CPU regression tests for bounded smoke aggregation."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"E0_2"))
from evaluation import Detection, Sample
from smoke import summarize

class SmokeTests(unittest.TestCase):
    def test_only_first_50_and_no_silent_missing(self):
        g=Detection(0,(0,0,10,10))
        samples=tuple(Sample(i,Path("fixture"),100,100,(g,),(g,)) for i in range(51))
        row=dict(generated_tokens=2,visual_tokens=500,truncated=False,
                 generation_seconds=1,processing_seconds=0.1,raw_response="[]",content="[]")
        rows={i:dict(row) for i in range(51)}
        rows[50]["content"]="ignored"
        report=summarize(tuple(reversed(samples)),rows,1120)
        self.assertEqual(report["subset_images"],50)
        self.assertEqual(report["full_manifest_images"],51)
        self.assertEqual(report["valid_empty_responses"],50)
        self.assertEqual(report["primary"]["micro"]["fn"],50)
        self.assertEqual(report["primary"]["invalid_responses"],0)
        del rows[0]
        with self.assertRaises(ValueError):
            summarize(samples,rows,1120)

if __name__=="__main__":
    unittest.main()
