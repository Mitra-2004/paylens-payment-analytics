import unittest
import pandas as pd
from src.data_quality import validate_transactions

class QualityBoundaryTests(unittest.TestCase):
    def test_midnight_and_weekend_transitions(self):
        rows = []
        for i, (stamp, hour, weekend, risk) in enumerate([
            ("2026-12-18 23:59:59", 23, 0, 0.0),
            ("2026-12-19 00:00:00", 0, 1, 1.0),
            ("2026-12-21 00:00:00", 0, 0, .5),
        ]):
            rows.append(dict(transaction_id=i, dataset_version=2,timestamp=stamp,
                customer_id=1,merchant_id=1,category="Retail",region="Pune",
                amount=1,success=1,payment_method="UPI",device_type="Web",
                transaction_hour=hour,is_weekend=weekend,merchant_risk_score=risk,is_fraud=0))
        data = pd.DataFrame(rows)
        self.assertEqual(validate_transactions(data), [])
        data.loc[1, "is_weekend"] = 0
        self.assertIn("Weekend flags do not match timestamps.", validate_transactions(data))

if __name__ == "__main__":
    unittest.main()
