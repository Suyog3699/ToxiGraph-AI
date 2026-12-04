import unittest
from src.features import describe
from src.predict import load_model,predict,explain
class PredictionTests(unittest.TestCase):
    def test_invalid(self):
        with self.assertRaises(ValueError): describe('not a molecule')
    def test_prediction(self):
        bundle=load_model(); r=predict('CCO',bundle)
        self.assertTrue(0<=r['score']<=1)
        self.assertEqual(r['active'],r['score']>=bundle['threshold'])
        self.assertGreater(len(explain(r,bundle)[0]),0)
if __name__=='__main__': unittest.main()
