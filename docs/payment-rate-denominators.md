# Payment success-rate definitions

Distinguish attempt-level success (successful attempts / eligible attempts) from order-level success (orders with at least one successful attempt / eligible orders). A fictional example with two orders and three attempts, one failed retry followed by success and one immediate success, has attempt success 2/3 and order success 2/2.

Specify whether pending attempts are excluded, use a consistent observation window, and deduplicate events by their stable identifiers. An empty denominator should be displayed as unavailable rather than 0%. This is a metric definition guide, not a claim about the current dashboard implementation.
