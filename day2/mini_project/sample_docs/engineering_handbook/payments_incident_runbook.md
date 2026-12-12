# Payments Incident Runbook

## Severity
P1 means customers cannot make payments, or more than 5% of UPI transactions fail for 5 minutes. P2 means one channel is slow or a single partner bank is failing. P3 is everything else.

## First 15 minutes of a P1
Page the payments on-call engineer through PagerDuty and open a bridge call. Post an update in the #payments-incident Slack channel every 15 minutes. Inform the duty manager within 10 minutes.

## UPI timeouts
If UPI timeouts rise, first check the NPCI switch status page and the connection pool on the UPI gateway service. Restarting the gateway is allowed only after the duty manager agrees. Never replay failed transactions by hand; reversals are automatic.
