import unittest
import pandas as pd
from src.network_analytics import merchant_connections, network_summary

class LinkReconciliationTests(unittest.TestCase):
    def test_all_links_reconcile_to_transaction_records(self):
        data = pd.DataFrame({
            "customer_id": [1, 1, 1, 2], "merchant_id": [10, 10, 11, 10],
            "transaction_id": [1, 2, 3, 4], "amount": [1.5, 2.5, 3, 5],
            "predicted_fraud_risk": [.2, .4, .8, .1],
        })
        links = merchant_connections(data, min_transactions=1)
        summary = network_summary(data)
        self.assertEqual(links.transactions.sum(), len(data))
        self.assertAlmostEqual(links.total_value.sum(), data.amount.sum())
        self.assertEqual(summary["unique_links"], len(links))
        self.assertEqual(summary["repeat_transactions"], links.loc[links.transactions >= 2, "transactions"].sum())
        self.assertAlmostEqual((links.avg_model_score * links.transactions).sum() / len(data), data.predicted_fraud_risk.mean())

if __name__ == "__main__":
    unittest.main()
