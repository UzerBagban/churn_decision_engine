# Security & Governance

- **PII & Data Minimization:** Never log raw customer emails or free-text ticket bodies in model artifacts or application logs; key all ML features by pseudonymous `account_id`.
- **Database Access:** Use parameterized queries exclusively; analytics/scoring readers use read-only credentials in production.
- **API Hardening:** Validate all payloads with Pydantic v2; restrict CORS origins via `CORS_ORIGINS`; enforce auth/RBAC at the API gateway before production exposure.
- **Auditability:** Record prediction versions, save-play dispatches, and model promotions in `audit_logs`.
