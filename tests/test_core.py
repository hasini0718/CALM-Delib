import unittest
from calm_delib.core import Candidate,normalize_answer,correct,features,consensus,run_item,MockBackend
from calm_delib.learning import TemperatureCalibrator,ece,soft_rank_advantages
class TestCore(unittest.TestCase):
    def test_numbers(self):
        self.assertTrue(correct('The answer is 1,200. FINAL: 4','#### 4'))
        self.assertEqual(normalize_answer('\\boxed{12}'),'12.0')
    def test_disagreement(self):
        cs=[Candidate('1','',.8,2),Candidate('1','',.8,2),Candidate('2','',.7,2)]
        self.assertAlmostEqual(features(cs,6,100)[1],1/3)
        self.assertEqual(consensus(cs),'1.0')
    def test_calibration(self):
        c=TemperatureCalibrator().fit([.1,.2,.8,.9],[0,0,1,1]);self.assertTrue(c(.8)>c(.2))
        self.assertAlmostEqual(ece([.5,.5],[0,1]),0)
    def test_rank(self):
        a=soft_rank_advantages([0,1,2]);b=soft_rank_advantages([100,110,120]);self.assertTrue((abs(a-b)<1e-9).all())
    def test_pipeline(self):
        result=run_item('Calculate 2 + 3',MockBackend(),mode='fixed')
        self.assertTrue(result['tokens']>0);self.assertTrue(result['rounds']>=1)
if __name__=='__main__':unittest.main()
