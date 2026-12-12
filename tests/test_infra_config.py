"""Validation tests for Docker, Kubernetes, Cloudflare One, and .env.example alignment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
K8S_DIR = REPO_ROOT / "infra" / "k8s"
DOCKER_DIR = REPO_ROOT / "infra" / "docker"
ENV_EXAMPLE_PATH = REPO_ROOT / ".env.example"


def _load_yaml_docs(path: Path) -> list[dict[str, Any]]:
    docs = [doc for doc in yaml.safe_load_all(path.read_text(encoding="utf-8")) if doc is not None]
    assert docs, f"Expected at least one YAML document in {path}"
    return docs


def _parse_env_example(path: Path) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        assert "=" in line, f"Malformed .env.example line: {raw_line!r}"
        key, value = line.split("=", 1)
        parsed[key.strip()] = value.strip()
    return parsed


def _assert_non_root_security_context(pod_spec: dict[str, Any], container: dict[str, Any]) -> None:
    pod_sec = pod_spec.get("securityContext", {})
    assert pod_sec.get("runAsNonRoot") is True
    assert pod_sec.get("seccompProfile", {}).get("type") == "RuntimeDefault"

    container_sec = container.get("securityContext", {})
    assert container_sec.get("allowPrivilegeEscalation") is False
    assert container_sec.get("readOnlyRootFilesystem") is True
    assert "ALL" in container_sec.get("capabilities", {}).get("drop", [])


def test_all_k8s_and_cloudflare_yaml_files_parse() -> None:
    yaml_files = sorted(K8S_DIR.glob("*.yaml")) + [
        REPO_ROOT / "infra" / "cloudflare" / "cloudflared-config.example.yaml",
    ]
    assert len(yaml_files) >= 5
    for yaml_file in yaml_files:
        docs = _load_yaml_docs(yaml_file)
        for doc in docs:
            assert isinstance(doc, dict)


def test_k8s_configmap_and_secrets_template() -> None:
    docs = _load_yaml_docs(K8S_DIR / "configmap-secrets.yaml")
    by_kind = {doc["kind"]: doc for doc in docs}
    assert "ConfigMap" in by_kind
    assert "Secret" in by_kind

    cm_data = by_kind["ConfigMap"]["data"]
    for key in (
        "APP_NAME",
        "APP_ENV",
        "LOG_LEVEL",
        "CLICKHOUSE_HOST",
        "CLICKHOUSE_PORT",
        "CLICKHOUSE_USER",
        "CLICKHOUSE_DATABASE",
        "CORS_ORIGINS",
        "SMTP_PORT",
    ):
        assert key in cm_data

    secret_data = by_kind["Secret"]["stringData"]
    expected_secret_keys = {
        "API_AUTH_KEY",
        "POSTGRES_URL",
        "CLICKHOUSE_PASSWORD",
        "REDIS_URL",
        "CLOUDFLARE_TUNNEL_TOKEN",
        "CF_ACCESS_CLIENT_ID",
        "CF_ACCESS_CLIENT_SECRET",
        "SLACK_WEBHOOK_URL",
        "OUTREACH_WEBHOOK_URL",
        "SMTP_PASSWORD",
    }
    assert expected_secret_keys.issubset(secret_data.keys())
    for key in expected_secret_keys:
        assert secret_data[key] == "", f"Secret template key {key} must be empty"


def test_k8s_worker_cronjobs() -> None:
    docs = _load_yaml_docs(K8S_DIR / "worker-cronjobs.yaml")
    cronjobs = {doc["metadata"]["name"]: doc for doc in docs if doc.get("kind") == "CronJob"}
    assert {"churn-batch-score", "churn-drift-check"} == set(cronjobs.keys())

    expected_modules = {
        "churn-batch-score": "src.workers.batch_score",
        "churn-drift-check": "src.workers.drift_check",
    }
    required_secret_envs = {
        "POSTGRES_URL",
        "CLICKHOUSE_PASSWORD",
        "REDIS_URL",
        "CF_ACCESS_CLIENT_ID",
        "CF_ACCESS_CLIENT_SECRET",
    }

    for name, cronjob in cronjobs.items():
        pod_spec = cronjob["spec"]["jobTemplate"]["spec"]["template"]["spec"]
        assert pod_spec["restartPolicy"] == "OnFailure"
        container = pod_spec["containers"][0]
        assert container["command"] == ["python", "-m", expected_modules[name]]
        _assert_non_root_security_context(pod_spec, container)

        resources = container["resources"]
        assert "cpu" in resources["requests"] and "memory" in resources["requests"]
        assert "cpu" in resources["limits"] and "memory" in resources["limits"]

        env_from_cms = [e.get("configMapRef", {}).get("name") for e in container.get("envFrom", [])]
        assert "churn-engine-config" in env_from_cms

        secret_envs = {
            entry["name"]: entry["valueFrom"]["secretKeyRef"]
            for entry in container.get("env", [])
            if "valueFrom" in entry and "secretKeyRef" in entry["valueFrom"]
        }
        assert required_secret_envs.issubset(secret_envs.keys())
        for ref in secret_envs.values():
            assert ref["name"] == "churn-engine-secrets"


def test_k8s_cloudflared_ha_deployment() -> None:
    raw_text = (K8S_DIR / "cloudflared.yaml").read_text(encoding="utf-8")
    docs = _load_yaml_docs(K8S_DIR / "cloudflared.yaml")
    dep = next(doc for doc in docs if doc.get("kind") == "Deployment")

    assert dep["metadata"]["name"] == "cloudflared"
    assert dep["spec"]["replicas"] == 2

    pod_spec = dep["spec"]["template"]["spec"]
    anti_affinity = pod_spec["affinity"]["podAntiAffinity"]
    assert len(anti_affinity["preferredDuringSchedulingIgnoredDuringExecution"]) >= 1

    container = pod_spec["containers"][0]
    _assert_non_root_security_context(pod_spec, container)
    assert container["command"] == ["cloudflared"]
    assert container["args"] == ["tunnel", "--no-autoupdate", "run"]

    env_map = {entry["name"]: entry for entry in container["env"]}
    assert env_map["TUNNEL_TOKEN"]["valueFrom"]["secretKeyRef"] == {
        "name": "churn-engine-secrets",
        "key": "CLOUDFLARE_TUNNEL_TOKEN",
    }
    assert "api:8000" in raw_text
    assert "frontend:80" in raw_text


def test_k8s_api_deployment_and_service_wiring() -> None:
    docs = _load_yaml_docs(K8S_DIR / "api-deployment.yaml")
    dep = next(doc for doc in docs if doc.get("kind") == "Deployment")
    svc = next(doc for doc in docs if doc.get("kind") == "Service")

    assert svc["metadata"]["name"] == "api"
    assert any(p["port"] == 8000 for p in svc["spec"]["ports"])

    pod_spec = dep["spec"]["template"]["spec"]
    container = pod_spec["containers"][0]
    _assert_non_root_security_context(pod_spec, container)
    assert container["readinessProbe"]["httpGet"]["path"] == "/api/health"
    assert container["livenessProbe"]["httpGet"]["path"] == "/api/health"

    env_names = {entry["name"] for entry in container.get("env", [])}
    for required_env in (
        "API_AUTH_KEY",
        "CORS_ORIGINS",
        "REDIS_URL",
        "POSTGRES_URL",
        "CLICKHOUSE_HOST",
        "CLICKHOUSE_PORT",
        "CLICKHOUSE_USER",
        "CLICKHOUSE_PASSWORD",
        "CLICKHOUSE_DATABASE",
    ):
        assert required_env in env_names


def test_docker_compose_and_dockerfiles_alignment() -> None:
    compose = yaml.safe_load((DOCKER_DIR / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert {"postgres", "clickhouse", "redis", "api", "worker", "frontend"}.issubset(services.keys())

    api_env = services["api"]["environment"]
    for key in (
        "POSTGRES_URL",
        "CLICKHOUSE_HOST",
        "CLICKHOUSE_PORT",
        "CLICKHOUSE_USER",
        "CLICKHOUSE_PASSWORD",
        "CLICKHOUSE_DATABASE",
        "REDIS_URL",
        "API_AUTH_KEY",
        "CORS_ORIGINS",
    ):
        assert key in api_env

    assert "workers" in services["worker"]["profiles"]
    assert "frontend" in services["frontend"]["profiles"]

    for dockerfile_name in ("Dockerfile.api", "Dockerfile.worker"):
        text = (DOCKER_DIR / dockerfile_name).read_text(encoding="utf-8")
        assert "--uid 10001 appuser" in text
        assert "USER appuser" in text


def test_env_example_alignment() -> None:
    env_vars = _parse_env_example(ENV_EXAMPLE_PATH)

    required_keys = {
        "APP_NAME",
        "APP_ENV",
        "LOG_LEVEL",
        "DB_DIALECT",
        "DB_PATH",
        "POSTGRES_URL",
        "CLICKHOUSE_HOST",
        "CLICKHOUSE_PORT",
        "CLICKHOUSE_USER",
        "CLICKHOUSE_PASSWORD",
        "CLICKHOUSE_DATABASE",
        "REDIS_URL",
        "MODEL_DIR",
        "PRIMARY_MODEL_TYPE",
        "CHURN_THRESHOLD",
        "OBSERVATION_WINDOW_DAYS",
        "BUFFER_WINDOW_DAYS",
        "PREDICTION_HORIZON_DAYS",
        "INTERVENTION_COST_USD",
        "EXPECTED_SAVE_LIFT",
        "API_HOST",
        "API_PORT",
        "API_AUTH_KEY",
        "CORS_ORIGINS",
        "CF_ACCESS_CLIENT_ID",
        "CF_ACCESS_CLIENT_SECRET",
        "CLOUDFLARE_TUNNEL_TOKEN",
        "SLACK_WEBHOOK_URL",
        "OUTREACH_WEBHOOK_URL",
        "SMTP_HOST",
        "SMTP_PORT",
        "SMTP_USER",
        "SMTP_PASSWORD",
        "SMTP_FROM",
    }
    assert required_keys.issubset(env_vars.keys())
    assert env_vars["SMTP_PORT"] == "587"

    for secret_key in (
        "API_AUTH_KEY",
        "CLICKHOUSE_PASSWORD",
        "CF_ACCESS_CLIENT_ID",
        "CF_ACCESS_CLIENT_SECRET",
        "CLOUDFLARE_TUNNEL_TOKEN",
        "SLACK_WEBHOOK_URL",
        "OUTREACH_WEBHOOK_URL",
        "SMTP_PASSWORD",
    ):
        assert env_vars[secret_key] == "", f".env.example key {secret_key} must have an empty default"
