import unittest
import pandas as pd
from src.network_analytics import merchant_customer_overlap

class OverlapDistinctTests(unittest.TestCase):
    def test_repeated_payments_do_not_inflate_overlap(self):
        data = pd.DataFrame({"customer_id": [1,1,1,2,2,2,3],
                             "merchant_id": [10,10,30,10,20,20,40]})
        overlap = merchant_customer_overlap(data, 10)
        self.assertEqual(overlap.to_dict("records"), [
            {"merchant_id": 20, "shared_customers": 1},
            {"merchant_id": 30, "shared_customers": 1},
        ])
        pd.testing.assert_frame_equal(overlap, merchant_customer_overlap(data.iloc[::-1], 10))

if __name__ == "__main__":
    unittest.main()
