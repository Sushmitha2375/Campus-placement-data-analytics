import tempfile, unittest
from pathlib import Path
import pandas as pd
import core as c
class CoreTest(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as t:
            old=(c.DB,c.MODEL,c.DATA);c.DATA=Path(t);c.DB=c.DATA/'test.db';c.MODEL=c.DATA/'model.joblib'
            try:
                rows,errors=c.validate(pd.read_csv(c.ROOT/'data/initial.csv'));self.assertEqual(len(rows),9000);self.assertFalse(errors);c.upsert(rows);c.train(c.read());c.report(c.read());self.assertEqual(c.summary(c.read())['placed'],7702)
                rows,errors=c.validate(pd.DataFrame([{'student_id':'S0','placed':'Pending'}]));self.assertFalse(errors);c.upsert(rows);self.assertEqual(len(c.read()),9000);self.assertEqual(len(c.predictions(c.read())),1)
                rows,errors=c.validate(pd.DataFrame([{'student_id':'S0','placed':0,'salary_lpa':100}]));self.assertFalse(rows);self.assertTrue(errors)
            finally:c.DB,c.MODEL,c.DATA=old
if __name__=='__main__':unittest.main()
