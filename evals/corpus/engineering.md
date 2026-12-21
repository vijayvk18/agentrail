# Engineering Practices

## On-call

Each team runs a weekly on-call rotation that starts on Monday at 10:00 IST. The primary on-call engineer must acknowledge a SEV-1 page within 5 minutes and a SEV-2 page within 30 minutes. On-call engineers receive a stipend of 4,000 INR per week.

## Code review

Every pull request needs one approving review. Changes to billing, authentication or database migrations need two approvals, one of them from a code owner.

## Database migrations

Migrations must be backwards compatible for one release. Indexes on tables larger than one million rows must be created with CREATE INDEX CONCURRENTLY to avoid locking writes.
