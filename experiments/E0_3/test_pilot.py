"""CPU-only checkpoint and failure policy tests."""
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"E0_2"))
from pilot import Checkpoint, response_from_row, MAX_NEW_TOKENS, operational_stop, final_manifest

class PilotTests(unittest.TestCase):
    def test_resume_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"checkpoint"
            a=Checkpoint(path,{"budget":280},[1,2])
            a.commit(1,{"content":"[]"})
            b=Checkpoint(path,{"budget":280},[1,2])
            self.assertEqual(set(b.rows),{1})
            with self.assertRaises(ValueError):
                b.commit(1,{"content":"[]"})
            with self.assertRaises(ValueError):
                Checkpoint(path,{"budget":1120},[1,2])
            with self.assertRaises(ValueError):
                Checkpoint(path,{"budget":280},[2])

    def test_interruption_temp_not_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"checkpoint"
            Checkpoint(path,{"budget":280},[1])
            (path/"1.result.json.tmp").write_text("{")
            b=Checkpoint(path,{"budget":280},[1])
            self.assertEqual(b.rows,{})
            b.commit(1,{"content":"[]"})
            self.assertEqual(set(Checkpoint(path,{"budget":280},[1]).rows),{1})

    def test_operational_stop(self):
        self.assertFalse(operational_stop(9,752,10))
        self.assertTrue(operational_stop(10,752,10))
        self.assertFalse(operational_stop(10,752,0))
        self.assertFalse(operational_stop(752,752,10))
        with self.assertRaises(ValueError):
            operational_stop(0,752,-1)

    def test_final_manifest_wrong_split(self):
        with self.assertRaises(ValueError):
            final_manifest(Path("development"),"development","0"*64)

    def test_response_policy(self):
        row=dict(generated_tokens=2,visual_tokens=200,truncated=False,
                 generation_seconds=1,processing_seconds=0.1,raw_response="[]",content="[]")
        self.assertEqual(response_from_row(row,100,100,280),((),True,True))
        row["content"]="invalid"
        self.assertEqual(response_from_row(row,100,100,280),((),False,False))
        row.update(content="[]",generated_tokens=MAX_NEW_TOKENS,truncated=True)
        self.assertEqual(response_from_row(row,100,100,280),((),False,False))
        row["truncated"]=False
        with self.assertRaises(ValueError):
            response_from_row(row,100,100,280)

if __name__=="__main__":
    unittest.main()
