# Release and Change Process

## Release windows
Production releases happen Tuesday and Thursday between 8 pm and 11 pm IST. There is a change freeze from Friday 4 pm to Monday 9 am, and during the last 3 working days of every quarter.

## Approvals
Every production change needs an approved change request (CR) in ServiceNow and a CAB approval. Emergency changes need approval from the duty manager and must be reviewed by CAB within 2 working days.

## Rollback
Every release must have a tested rollback plan. If error rate goes above 2% or p95 latency doubles in the first 30 minutes, roll back at once. Rollback must finish within 15 minutes.
