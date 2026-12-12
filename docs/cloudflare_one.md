# Cloudflare One Zero Trust Architecture for `churn_decision_engine`

This guide defines the target Cloudflare One (Access + Tunnel + Gateway) deployment architecture for protecting the `churn_decision_engine` FastAPI backend (`/api/*`) and React dashboard (`frontend/`) without exposing origin ports to the public Internet.

> **Rollout Guardrail:** Start with a pilot Access group (e.g., `churn-ops-pilot`) before expanding to all Customer Success / Data Science users. Never commit real Account IDs, Tunnel Tokens, or Service Token secrets.

---

## 1. Product Responsibilities & Traffic Path

```text
[Browser User] ---> [Cloudflare Edge + Access (IdP / OIDC / SAML)]
                         |
                         v
[Batch / CI Script] -> [Cloudflare Access (Service Auth Policy)]
  (CF-Access-Client-Id + CF-Access-Client-Secret)
                         |
                         v
               [Cloudflare Tunnel (HA: >=2 cloudflared connectors)]
                         |
          +--------------+--------------+
          |                             |
          v                             v
  [React Dashboard :5173/:80]   [FastAPI Backend :8000]
```

- **Cloudflare Tunnel (`cloudflared`):** Outbound-only encrypted off-ramp from the private VPC/Kubernetes cluster to Cloudflare. Run **at least 2 `cloudflared` replicas on separate hosts/nodes** using a **token-based, remotely managed tunnel** (recommended default).
- **Cloudflare Access:** Default-deny application authorization in front of both the dashboard and `/api/*` endpoints.
- **Cloudflare Gateway (Optional):** Egress DNS/HTTP filtering for worker pods calling external CRM/Slack webhooks.

---

## 2. Access Application & Reusable Policy Design

Per Cloudflare One best practices, create policies via the **reusable policy API** (`/access/policies`) and attach them to applications (do not create legacy `reusable: false` app-scoped policies):

1. **Self-Hosted Public Hostname Apps** (clientless browser access for UI, or service-token access for API):
   - **Dashboard App** (`churn-ui.<your-domain>`):
     - Attached reusable **Allow** policy: IdP group `cs-retention-team` + `ml-engineering`, session duration `12h`, device posture check (if Cloudflare One Client is deployed).
   - **API App** (`churn-api.<your-domain>`):
     - Attached reusable **Service Auth** policy (must use **Service Auth** action, not **Allow**, for non-browser clients): authorizes scoped Access Service Tokens used by `src/workers/batch_score.py`, `src/workers/drift_check.py`, and CI health checks.
     - Attached reusable **Allow** policy: browser sessions from `churn-ui.<your-domain>` authenticated users.

### Calling Access-Protected `/api/*` from Scripts or Workers
Non-browser clients must send both service-token headers on every request (and must **not** forward them across cross-origin redirects):

```http
CF-Access-Client-Id: <CF_ACCESS_CLIENT_ID>
CF-Access-Client-Secret: <CF_ACCESS_CLIENT_SECRET>
```

Store `CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET` in your secret manager / `.env` (never in git or logs). Note that Access Service Tokens are distinct from Cloudflare API Tokens.

---

## 3. Prerequisites & Validation Checklist

### Prerequisites
- [ ] Cloudflare Account ID and active Zero Trust organization (`<team-domain>.cloudflareaccess.com`)
- [ ] Identity Provider (Okta / Google Workspace / Entra ID) configured with SCIM or group claims
- [ ] Remotely managed Tunnel created with `>= 2` `cloudflared` connectors running on separate hosts
- [ ] Origin services (`api:8000`, `frontend`) reachable from the connector's private network

### Validation & Rollback
1. **Authorized user flow:** Verify `cs-retention-team` member reaches `https://churn-ui.<your-domain>` and `/api/health` returns `200`.
2. **Unauthorized flow:** Verify unauthenticated/non-group user is blocked by Access default-deny.
3. **Service token flow:** Verify `curl -H "CF-Access-Client-Id: ..." -H "CF-Access-Client-Secret: ..." https://churn-api.<your-domain>/api/health` returns `200` without an interactive login redirect (note: strict service token mode returns `401`/`403` on failure).
4. **Logs:** Inspect **Access authentication logs** and **Tunnel connector health** in Zero Trust Dashboard.
5. **Rollback:** Detach the Access policy or scale down the pilot DNS route in Cloudflare Zero Trust without exposing origin firewall ports.

---

## 4. Kubernetes & Docker Deployment Artifacts

- [`infra/k8s/configmap-secrets.yaml`](../infra/k8s/configmap-secrets.yaml) — Non-secret `ConfigMap` (`churn-engine-config`) and empty-template `Secret` (`churn-engine-secrets`) for `API_AUTH_KEY`, database/Redis URLs, `CLOUDFLARE_TUNNEL_TOKEN`, `CF_ACCESS_CLIENT_ID`/`CF_ACCESS_CLIENT_SECRET`, and outreach/SMTP credentials.
- [`infra/k8s/cloudflared.yaml`](../infra/k8s/cloudflared.yaml) — HA `cloudflared` Deployment (`replicas: 2`, `podAntiAffinity`, non-root `securityContext`, `cloudflared tunnel --no-autoupdate run`) routing public hostnames to `http://api:8000` and `http://frontend:80`.
- [`infra/k8s/api-deployment.yaml`](../infra/k8s/api-deployment.yaml) — Hardened FastAPI Deployment and ClusterIP `api` Service (`:8000`) wired to `churn-engine-config` and `churn-engine-secrets`.
- [`infra/k8s/worker-cronjobs.yaml`](../infra/k8s/worker-cronjobs.yaml) — Scheduled Kubernetes `CronJob` manifests for `batch_score` (`python -m src.workers.batch_score`) and `drift_check` (`python -m src.workers.drift_check`).
- [`infra/cloudflare/cloudflared-config.example.yaml`](../infra/cloudflare/cloudflared-config.example.yaml) — Reference ingress YAML for local/declarative tunnel testing.
- [`infra/docker/docker-compose.yml`](../infra/docker/docker-compose.yml) — Local/staging Docker Compose stack (`postgres`, `clickhouse`, `redis`, `api`, plus optional `worker` and `frontend` profiles).
