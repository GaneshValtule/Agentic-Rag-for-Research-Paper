# Shortcuts for the commands in README.md and docs/deploy.md. Needs GNU make and bash
# (Linux, macOS, WSL, or Git Bash with make installed).
SHELL := bash

COMPOSE ?= docker compose
PROD    ?= $(COMPOSE) -f docker-compose.yml -f deploy/docker-compose.prod.yml
PYTHON  ?= python
SYSTEM  ?= agent                 # plain | plain_hybrid | agent_nocheck | agent
CI_MODEL ?= gemma4:latest        # model on your Ollama server used by the eval-subset CI job
SNAPSHOT ?=                      # snapshot-restore source: file | gh-release:<tag> | s3://... | https://...
PUBLISH ?=                       # snapshot-create target: gh-release:<tag> | s3://bucket/key
TAG ?=                           # snapshot / index tag (publish-index default: index-YYYYMMDD)
FROM ?=                          # pin-eval-snapshot: index release to copy, e.g. index-20261201

.PHONY: help up down build logs ingest ingest-smoke eval-retrieval eval-answers test \
        snapshot-create snapshot-restore publish-index pin-eval-snapshot ci-baseline \
        lambda-build lambda-deploy sam-validate check-leaks install-hooks \
        prod-config deploy-local-prod deploy-local-prod-down

help:
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | sed 's/:.*## /\t/' | expand -t 24

# ---------------------------------------------------------------- local development (Docker)
up: ## start backing services + API (dev, host ports open)
	$(COMPOSE) up -d

down: ## stop everything (volumes kept)
	$(COMPOSE) down

build: ## build the app image
	$(COMPOSE) build api

logs: ## follow API logs
	$(COMPOSE) logs -f api

ingest: ## full ingest (MAX_PAPERS, ~1 h+ for 400 papers)
	$(COMPOSE) run --rm ingest

ingest-smoke: ## ingest 5 papers
	$(COMPOSE) run --rm ingest --max-papers 5

eval-retrieval: ## recall@5 / MRR@10 per retrieval mode -> results/
	$(COMPOSE) run --rm eval

eval-answers: ## answer-level eval of SYSTEM on the full test set -> results/
	$(COMPOSE) run --rm eval python -m paperqa.eval.answers --system $(strip $(SYSTEM))

test: ## unit tests (DB tests skip when Postgres is down)
	$(PYTHON) -m pytest -q

# ---------------------------------------------------------------- corpus snapshots / index releases
snapshot-create: ## pack papers+chunks+Qdrant into snapshots/<tag>/ (PUBLISH=gh-release:<tag> to upload)
	bash scripts/snapshot_create.sh $(if $(strip $(TAG)),--tag $(strip $(TAG))) $(if $(strip $(PUBLISH)),--publish $(strip $(PUBLISH)))

snapshot-restore: ## restore SNAPSHOT=... into empty Postgres/Qdrant (FORCE=1 to overwrite)
	@test -n "$(strip $(SNAPSHOT))" || { echo "usage: make snapshot-restore SNAPSHOT=<file|gh-release:tag|s3://...|https://...>"; exit 2; }
	bash scripts/snapshot_restore.sh "$(strip $(SNAPSHOT))"

# First index release, from the corpus ingested on this machine (the daily workflow publishes
# the following ones). Public assets: only papers/chunks/vectors, never traces/feedback/config.
publish-index: ## snapshot + serverless bundle -> GitHub release index-YYYYMMDD (needs gh auth login)
	$(eval T := $(or $(strip $(TAG)),index-$(shell date -u +%Y%m%d)))
	rm -rf build/bundle build/index-bundle.tar.gz build/index-bundle.tar.gz.sha256
	bash scripts/snapshot_create.sh --strict --tag $(T) --out build/snapshots
	$(PYTHON) -m paperqa.serverless.export --out build/bundle --archive gz --models --rerank-model Xenova/ms-marco-MiniLM-L-6-v2
	cd build && sha256sum index-bundle.tar.gz > index-bundle.tar.gz.sha256
	tar -xzOf build/snapshots/$(T)/paperqa-snapshot.tar.gz manifest.json > build/manifest.json
	gh release create $(T) --title "Index $(T)" --notes-file build/manifest.json --latest=false \
	  build/snapshots/$(T)/paperqa-snapshot.tar.gz build/index-bundle.tar.gz build/index-bundle.tar.gz.sha256
	@echo "published $(T). Pin the CI eval corpus to a copy that is never pruned: make pin-eval-snapshot FROM=$(T)"

# The daily workflow keeps only the newest 14 index-* releases; the CI eval needs a corpus that
# never changes or disappears, so it gets its own eval-* release (ignored by pruning and lookups).
pin-eval-snapshot: ## copy FROM=index-YYYYMMDD's snapshot to release eval-YYYYMMDD and pin SNAPSHOT_SOURCE to it
	@test -n "$(strip $(FROM))" || { echo "usage: make pin-eval-snapshot FROM=index-YYYYMMDD"; exit 2; }
	$(eval E := eval-$(patsubst index-%,%,$(strip $(FROM))))
	rm -rf build/eval && mkdir -p build/eval
	gh release download $(strip $(FROM)) --pattern paperqa-snapshot.tar.gz --dir build/eval
	gh release create $(E) --title "CI eval corpus $(E)" --latest=false \
	  --notes "Copy of $(strip $(FROM)) pinned as SNAPSHOT_SOURCE for the CI eval; never pruned." \
	  build/eval/paperqa-snapshot.tar.gz
	gh variable set SNAPSHOT_SOURCE --body gh-release:$(E)
	@echo "CI eval corpus pinned to gh-release:$(E)"

# ---------------------------------------------------------------- CI baseline
# Same settings as the eval-subset CI job (remote LLM path), run on the host against the dev
# stack. The corpus must be the pinned CI snapshot (make snapshot-restore SNAPSHOT=$SNAPSHOT_SOURCE).
# OLLAMA_URL comes from your .env (never commit it).
ci-baseline: ## write ci/baseline.remote.json with the CI configuration
	mkdir -p results/ci-baseline
	SMALL_MODEL=$(strip $(CI_MODEL)) STRONG_MODEL=$(strip $(CI_MODEL)) LLM_TIMEOUT_S=300 \
	  SEARXNG_URL=http://127.0.0.1:9 \
	  $(PYTHON) -m paperqa.eval.answers --system $(strip $(SYSTEM)) --subset 20 --out results/ci-baseline
	cp "$$(ls -t results/ci-baseline/summary_*.json | head -n1)" ci/baseline.remote.json
	@echo "wrote ci/baseline.remote.json - review and commit it"

# ---------------------------------------------------------------- AWS serverless ($0 path)
lambda-build: ## build/lambda/{deps-layer,function}.zip (arm64, size limits checked)
	bash deploy/aws/build.sh

sam-validate: ## lint the SAM templates (needs: pip install aws-sam-cli cfn-lint)
	sam validate --lint --region us-east-1 --template-file deploy/aws/template.yaml
	cfn-lint deploy/aws/template.yaml deploy/aws/github-oidc.yaml

lambda-deploy: lambda-build ## deploy from this machine (needs AWS creds + OLLAMA_URL, ORIGIN_VERIFY_SECRET, ADMIN_TOKEN)
	bash deploy/aws/deploy.sh

# ---------------------------------------------------------------- leak check (public repo)
check-leaks: ## fail if OLLAMA_URL / SEARXNG_SECRET from .env appear in committable files or git history
	bash scripts/check-leaks.sh

install-hooks: ## run check-leaks as git pre-commit and pre-push hooks in this clone
	bash scripts/install-hooks.sh

# ---------------------------------------------------------------- optional self-hosted Docker path (paid)
prod-config: ## validate the production compose files
	$(PROD) config -q && echo "prod compose config OK"

# A local copy of the production stack under its own project name (own volumes, so it starts
# empty - restore a snapshot with PG_CONTAINER=paperqa-prodlocal-postgres-1 QDRANT_URL=http://localhost:16333).
deploy-local-prod: ## run the Docker prod stack locally as project paperqa-prodlocal on :8088
	COMPOSE_PROJECT_NAME=paperqa-prodlocal HTTP_PORT=8088 HTTPS_PORT=8443 DOMAIN=:80 \
	  POSTGRES_LOCAL_PORT=15432 QDRANT_LOCAL_PORT=16333 $(PROD) up -d --build
	@echo "http://localhost:8088  (health: curl -s localhost:8088/health)"

deploy-local-prod-down:
	COMPOSE_PROJECT_NAME=paperqa-prodlocal $(PROD) down
