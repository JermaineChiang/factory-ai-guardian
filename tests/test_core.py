import unittest
from ml_core import sample_frame,FEATURES,models,train
class TestFactory(unittest.TestCase):
    def test_demo_columns_and_classes(self):
        df=sample_frame(n=1600)
        self.assertTrue(set(FEATURES).issubset(df.columns))
        self.assertEqual(set(df['Machine failure'].unique()),{0,1})
    def test_model_count(self):self.assertEqual(len(models()),4)
    def test_training_demo(self):
        report=train(demo=True)
        self.assertTrue(all('f1' in m for m in report['scores'].values()))
        self.assertIn('DEMO',report['dataset'])
if __name__=='__main__':unittest.main()
