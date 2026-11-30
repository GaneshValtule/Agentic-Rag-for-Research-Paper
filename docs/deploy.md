# Deployment

The production deployment is **serverless on AWS, sized so that even its worst case stays inside
the AWS Always Free limits**, at `https://researchpaper-agentic-rag.ganesh-valtule.in`. A
self-hosted Docker setup is documented at the end as an optional, paid alternative.

```
browser --HTTPS--> CloudFront (ACM cert, security headers, adds X-Origin-Verify)
                      |  /, /dashboard, /favicon.ico, /static/* cached 5 min, /health 30 s at the edge;
                      |  everything else uncached, /ask streamed
                      v
                   Lambda function URL (RESPONSE_STREAM)  -- one function, arm64, 1536 MB, reserved concurrency 1
                      Lambda Web Adapter -> uvicorn -> paperqa.serverless.lambda_app
                      |-- index bundle: GitHub Release asset, downloaded to /tmp on cold start
                      |-- DynamoDB (one provisioned table): traces, feedback, answer cache, daily quota
                      '-- your Ollama server (LLM) over HTTPS
AWS Budget ($0.01 actual + forecast, $0.50 actual) -> SNS -> kill-switch Lambda -> app reserved concurrency = 0
GitHub Actions: CI on every change; deploy on main (OIDC, no keys); daily index build on a runner
```

Prices and limits below were read from AWS pricing pages in November 2026. They are
**approximate; confirm them in your Billing console** before relying on them.

## 1. What this costs: $0 by design, bounded in the worst case

**A guaranteed $0 is not possible on the Paid plan.** AWS has no hard spending cap: billing data
lags by hours, budgets only alert, and anything above the Always Free allowances is billed. What
this deployment does is (a) size every limit so the *worst case* of normal operation fits inside
the Always Free allowances, and (b) bound the abnormal case (abuse, a bug, a misconfiguration) with
reserved concurrency, edge caching, a daily question quota and a budget-driven kill switch. The
numbers below say how large that bounded exposure is.

### The AWS account plan

New accounts choose between the **Free plan** and the **Paid plan**
([AWS docs: Free Tier plans](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html)):

- Free plan: "ensures you won't incur any charges", USD 100 sign-up credits (up to 100 more for
  activities), but it "ends after six months or when your credits are fully used - whichever occurs
  first". Then "your account closes automatically"; AWS keeps your content for 90 days and you can
  upgrade within those 90 days.
- Paid plan: pay-as-you-go for anything beyond the credits and the Always Free allowances. The
  Always Free allowances keep applying.

So a deployment that must run forever at $0 has to live on a **Paid plan account whose usage stays
inside the Always Free allowances**, protected by alarms and a kill switch. Recommended path:

1. Start on the Free plan (nothing can be charged while you set up and test).
2. Watch the Free Tier page for a few weeks: usage of this stack should show as Always Free usage,
   with credits barely touched.
3. **Before the 6 months end**, upgrade to the Paid plan (Billing > Free Tier > Upgrade plan),
   with the budget and kill switch from this stack already in place. Do not upgrade earlier than
   needed, and do not join AWS Organizations / Control Tower (that upgrades the account
   automatically).

### What the stack uses, against the Always Free allowances

| Service | Always Free allowance (per month) | This deployment | Source |
|---|---|---|---|
| Lambda | 1M requests, 400,000 GB-seconds, 100 GB response streaming, first 6 MB per streamed response free | worst case 60 questions/day x 31 days x 177 GB-s = ~329k GB-s, plus cold starts and cheap requests (see below) | [Lambda pricing](https://aws.amazon.com/lambda/pricing/) |
| Lambda ephemeral storage | 512 MB per function at no cost | 512 MB (/tmp: bundle + models) | Lambda pricing |
| DynamoDB | 25 GB storage, 25 RCU + 25 WCU provisioned, Standard table class | 1 table, 10 RCU / 10 WCU, kilobytes of data | [DynamoDB provisioned pricing](https://aws.amazon.com/dynamodb/pricing/provisioned/) |
| CloudFront | 1 TB data out, 10M HTTP(S) requests, 2M CloudFront Function invocations, free SSL certificates | a few GB, thousands of requests | [CloudFront pay-as-you-go pricing](https://aws.amazon.com/cloudfront/pricing/pay-as-you-go/) |
| ACM public certificate | free | 1 | CloudFront pricing ("Free SSL certificates") |
| CloudWatch Logs | 5 GB ingestion + storage | 1-day retention, small text logs | [CloudWatch pricing](https://aws.amazon.com/cloudwatch/pricing/) |
| SNS | free tier for publishes; no per-message charge for deliveries to Lambda | a handful of alerts | [SNS pricing](https://aws.amazon.com/sns/pricing/) |
| AWS Budgets | budget monitoring and notifications free; first 2 action-enabled budgets free | 1 cost budget with 3 notifications, no budget actions | [Budgets pricing](https://aws.amazon.com/aws-cost-management/aws-budgets/pricing/) |
| CloudFormation, IAM, STS (OIDC) | no charge for AWS-resource stacks | 2 stacks, 3 roles, 1 managed policy (permissions boundary) | |

Not used on purpose: S3 (deploys upload code and layers directly), ECR (no container images),
EC2, NAT gateways, load balancers, RDS, Route 53 (DNS stays at GoDaddy), elastic IPs, EBS,
provisioned concurrency, DynamoDB on-demand, CloudWatch custom metrics/alarms beyond the free ones.

### The Lambda budget (the one limit that matters)

Lambda bills memory x wall time, including the time spent waiting for the LLM, and (since August
2025) the INIT phase of cold starts. Prices used below (arm64, us-east-1): $0.0000133334 per GB-s
and $0.20 per 1M requests beyond the free allowance.

- Measured: peak RSS **~1.11 GB** answering one question with the onnxruntime CPU memory arena
  off. Hence `MemorySize=1536` (1.5 GB).
- Measured: a typical `/ask` with answer checking takes ~50 s with `gemma4:latest`, but the
  budget uses the **worst case**: the app closes every `/ask` stream by its 112 s hard deadline,
  so one question costs at most ~118 s x 1.5 GB = **177 GB-s** (the 120 s Lambda timeout is the
  absolute cap).
- Default `DailyQuestionQuota=60`: **60 x 31 days x 177 GB-s = ~329,000 GB-s** per month even if
  every single question runs to the deadline. That leaves ~71,000 GB-s of the 400,000 free for
  everything else:
  - cold starts: bundle download + model load, ~10-30 s x 1.5 GB = 15-45 GB-s each (a few per day
    -> a few thousand GB-s per month);
  - cheap requests that reach the function: `/papers`, `POST /feedback`, `/dashboard/data`,
    `/trace/*`, edge-cache misses of `/`, `/dashboard`, `/favicon.ico`, `/static/*` and `/health`, and direct
    function-URL hits rejected with 403. Each is ~0.15 GB-s (about 100 ms at 1.5 GB), so the
    headroom covers roughly **450,000 cheap requests per month**; the first 1M requests are free,
    then $0.20 per million.
- There is no "unlimited" setting: `DailyQuestionQuota=0` **pauses** `/ask` (every question gets
  HTTP 429 "paused"), any positive value is a hard daily cap. Changing memory? Re-run the
  arithmetic: `quota x 31 x 118 s x memory GB` must stay well under ~330,000 GB-s.

**Exposure beyond the quota (abuse, bugs) and the backstop.** Cheap requests are not counted by
the question quota, so a request flood against uncached endpoints is the remaining cost risk.
Reserved concurrency 1 caps it: one execution at a time, busy 24x7, is 1.5 GB x 86,400 s =
**129,600 GB-s per day (~$1.73/day once the free tier is used up)** plus at most ~0.9M requests per
day (~$0.17/day beyond the free 1M). Over a whole month that ceiling is ~4.0M GB-s + ~27M requests,
about **$53/month** - which is what the budget and kill switch exist to cut short: the first
budget alert (hours after the spend, Billing data lags) stops the function. Without a
reservation (`RESERVED_CONCURRENCY=0`, accounts with a concurrency quota of 10) the ceiling scales
with the account concurrency (x10) - request the quota increase instead (section 3.3).

**Reserved concurrency 1, what users see.** While one `/ask` streams (up to ~2 min), every other
request that reaches the function - a second `/ask`, `/papers`, `POST /feedback`, a cache miss -
is throttled and gets **HTTP 429** (the chat page shows an error; retry later). The CloudFront edge
cache keeps page loads (`/`, `/dashboard`, `/static/*`, `/health`) working during that time.

### Everything outside AWS is free too

- **GitHub**: public repository -> unlimited Actions minutes on standard runners, free release
  assets (index bundles and snapshots are public arXiv-derived data). Per push: ~1 min leak check,
  ~3 min tests, ~10 min Lambda package (arm64 import test under QEMU), ~5 min Docker image,
  ~10-30 min eval subset; daily index ~10-15 min. A private repo would get 2,000 min/month on the
  Free plan, which this does **not** fit (~60 min per push + ~400 min/month for the daily index).
- **DNS**: GoDaddy, where the domain already is (2 CNAME records).
- **LLM**: your organisation's Ollama server.

### What could ever cost money (and the guard for each)

| Risk | Guard |
|---|---|
| Lambda GB-seconds above 400k (traffic, abuse, very slow LLM) | daily question quota sized for the worst case, reserved concurrency 1, edge caching, 120 s timeout, budget -> kill switch |
| Request floods on uncached endpoints (not counted by the quota) | reserved concurrency 1 (ceiling ~$1.90/day), budget -> kill switch |
| `POST /feedback` floods: no app-level rate limit; each vote is at most 2 small WCU (one vote per trace, re-votes overwrite) and items expire after `FEEDBACK_TTL_DAYS` (default 180) | DynamoDB stays inside its fixed 10 WCU (excess writes are throttled, not billed); Lambda time is bounded only by reserved concurrency 1 and the budget -> kill switch, like any other flood |
| Streamed responses keep running after the client disconnects ("customers are billed for the full function duration", Lambda docs) | 120 s timeout, LLM timeout 90 s |
| Direct calls to the function URL bypassing CloudFront | the app rejects requests without the X-Origin-Verify secret immediately (~ms of compute; 1M requests/month free) |
| DynamoDB capacity above 25 RCU/WCU in the region | template max 25, default 10+10; no other tables in us-east-1; the retained table must be deleted before re-creating the stack (section 4, Teardown) |
| CloudWatch Logs above 5 GB | 1-day retention, no debug logging |
| Data transfer out above the free allowance | small JSON responses; LLM prompts are kilobytes |
| A second deployment / stray resources (EC2, NAT, EIP, snapshots, S3 buckets) | don't create any; the stack creates none; check Billing > Bills monthly |
| Free plan ending after 6 months | upgrade to Paid before then (section 1) or the account closes |
| Budget data lag (Billing updates a few times per day) | small worst-case exposure (hours of one function), kill switch acts on first alert |
| Budget alerts are sent once per threshold per month | second threshold at $0.50 actual; deploys refuse to run while the kill switch is engaged |

## 2. Guardrails (do these once)

1. Billing > **Free Tier**: confirm "Free plan", credits remaining, plan end date. Never click
   "Upgrade plan" until you deliberately move to the Paid plan (section 1).
2. Region **us-east-1** for everything (CloudFront certificates must be there; cheapest region).
3. The stack creates the budget **`researchpaper-agentic-rag-zero-spend`**: $0.01 monthly limit,
   credits excluded (gross usage), with three notifications: actual > $0.01, forecast > $0.01 and
   actual > $0.50. Alerts go to SNS, which triggers the kill switch and emails
   `BUDGET_ALERT_EMAIL` (confirm the subscription email). **AWS Budgets sends an actual-cost alert
   only once per threshold per budget period** ("Actual alerts are only sent out once per budget,
   per budget period", [Budgets best practices](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-best-practices.html)):
   after the $0.01 alert has fired and you re-enable the app in the same month, only the $0.50
   threshold (and the forecast alert, which can re-fire when the forecast crosses again) can stop
   it again before the next month. Optionally add your own account-wide "Zero spend budget"
   from the Budgets console template too (still within the free budgets).
4. Kill switch: sets the app function's reserved concurrency to 0 -> every request is throttled
   (CloudFront still serves cached pages; everything else errors), no more Lambda time is
   billed. To recover, find the cause in Billing > Bills, then
   `aws lambda put-function-concurrency --function-name researchpaper-agentic-rag --reserved-concurrent-executions 1`
   (or `delete-function-concurrency` if you run with `RESERVED_CONCURRENCY=0`). While it is
   engaged, `deploy/aws/deploy.sh` and `deploy/aws/set-index.sh` (so also the Deploy and Daily
   index workflows) refuse to run unless `ALLOW_KILLED=1`, and if the kill switch fires while
   they are updating the stack they set the concurrency back to 0 and fail, so a stack update
   never silently undoes it.
5. Monthly: Billing > Bills should show $0.00; Free Tier page should show usage under the limits.

## 3. Setup, step by step

Names: repo and stack `researchpaper-agentic-rag`, domain `researchpaper-agentic-rag.ganesh-valtule.in`.
The name lives in one place per system: `APP_NAME` (repository variable / script env; default in
`deploy/aws/template.yaml` and the scripts) and `DOMAIN_NAME`.

### 3.1 GitHub repository (public)

```bash
gh repo create researchpaper-agentic-rag --public --source . --remote origin
git push -u origin main
```

The `leak-check` CI job fails the build if a secret, your Ollama server address, `.env`, a key
or a snapshot archive is ever committed. Catch it before it leaves your machine:

```bash
make check-leaks      # = bash scripts/check-leaks.sh
make install-hooks    # = bash scripts/install-hooks.sh: pre-commit + pre-push hooks
```

`scripts/check-leaks.sh` reads `OLLAMA_URL`, `OLLAMA_URL_DOCKER` and `SEARXNG_SECRET` from your
`.env` (or the environment), derives the hostname and registrable domain of the URLs, and
searches case-insensitively, binary files included, every file git would commit
(`git ls-files -co --exclude-standard`) and, once commits exist, the whole history
(`git log -p --all`). It prints only `file:line` (or commit + file), never the values. The
pre-commit hook checks files only; the pre-push hook also checks history. Local-only values
(`localhost`, `host.docker.internal`, compose service names) and `.env.example` placeholders are
skipped. CI runs the same script with the `OLLAMA_URL` secret.

### 3.2 First index release (from your machine)

Ingesting needs GROBID (2-4 GB RAM), so the first corpus is built locally with the Docker dev
stack (README), then published:

```bash
make ingest                    # ~1 h+ for 400 papers
gh auth login
make publish-index             # snapshot + serverless bundle -> release index-YYYYMMDD
make pin-eval-snapshot FROM=index-YYYYMMDD   # copy -> release eval-YYYYMMDD, sets SNAPSHOT_SOURCE
```

The CI eval corpus lives in its own `eval-*` release because the daily workflow keeps only the
newest 14 `index-*` releases. Pruning and the newest-index lookups only match `index-YYYYMMDD*`,
and pruning additionally never deletes the release that `SNAPSHOT_SOURCE` points to, so an older
setup pinned to an `index-*` tag keeps working too.

Release assets are public and contain only the `papers` and `chunks` tables, the Qdrant `chunks`
collection and the exported bundle (vectors, chunk text, paper metadata, ONNX models). The snapshot
scripts dump exactly `--table=public.papers --table=public.chunks`; traces, feedback, the answer
cache and any configuration are never included.

### 3.3 AWS: one-time setup in CloudShell (no access keys on your laptop)

Sign in to the console in **us-east-1**, open **CloudShell** (free), then:

```bash
git clone https://github.com/<you>/researchpaper-agentic-rag.git && cd researchpaper-agentic-rag

# Lambda concurrency quota: new accounts often get 10 instead of 1,000. Lambda always keeps part of
# the quota unreserved, so with 10 you cannot reserve 1. Request an increase (Service Quotas >
# AWS Lambda > Concurrent executions; free, usually approved within a day) and keep reserved
# concurrency 1 - it is the cap on the worst-case cost (section 1). Only as a stopgap: GitHub
# variable RESERVED_CONCURRENCY=0 (no reservation; the cost ceiling then scales with the quota).
aws lambda get-account-settings --query AccountLimit.ConcurrentExecutions

# GitHub OIDC role (output RoleArn -> GitHub variable AWS_DEPLOY_ROLE_ARN). The stack also creates
# the permissions boundary researchpaper-agentic-rag-boundary: the deploy role can only create
# roles that carry it, cannot change itself, the boundary policy or any role's boundary.
# deploy/aws/deploy.sh passes it to the app stack (PermissionsBoundaryArn) automatically.
aws cloudformation deploy --region us-east-1 --stack-name researchpaper-agentic-rag-github \
  --template-file deploy/aws/github-oidc.yaml --capabilities CAPABILITY_NAMED_IAM \
  --parameter-overrides GitHubRepo=<you>/researchpaper-agentic-rag
aws cloudformation describe-stacks --region us-east-1 --stack-name researchpaper-agentic-rag-github \
  --query "Stacks[0].Outputs[?OutputKey=='RoleArn'].OutputValue" --output text

# Certificate for the custom domain (free; must be us-east-1 for CloudFront)
aws acm request-certificate --region us-east-1 --validation-method DNS \
  --domain-name researchpaper-agentic-rag.ganesh-valtule.in
aws acm describe-certificate --region us-east-1 --certificate-arn <arn> \
  --query 'Certificate.DomainValidationOptions[0].ResourceRecord'
```

### 3.4 GoDaddy record 1: certificate validation

GoDaddy > My Products > `ganesh-valtule.in` > DNS > Add New Record:

| Type | Name (host) | Value (points to) | TTL |
|---|---|---|---|
| CNAME | `_<hash>.researchpaper-agentic-rag` | `_<hash>.<...>.acm-validations.aws` | 600 s (or default 1 h) |

ACM shows the name as `_<hash>.researchpaper-agentic-rag.ganesh-valtule.in.`; GoDaddy appends
the domain itself, so enter only `_<hash>.researchpaper-agentic-rag` (no `.ganesh-valtule.in`, no
trailing dot). Keep the record afterwards: ACM uses it to renew the certificate automatically.

Wait for `ISSUED` (minutes to an hour):

```bash
aws acm describe-certificate --region us-east-1 --certificate-arn <arn> --query Certificate.Status
nslookup -type=CNAME _<hash>.researchpaper-agentic-rag.ganesh-valtule.in    # or: dig +short CNAME ...
```

### 3.5 GitHub secrets and variables

Settings > Secrets and variables > Actions (or `gh secret set` / `gh variable set`):

| Name | Kind | Value |
|---|---|---|
| `OLLAMA_URL` | secret | your Ollama server URL (never written anywhere else; also add it to your local `.env`) |
| `ORIGIN_VERIFY_SECRET` | secret | `openssl rand -hex 32` |
| `ADMIN_TOKEN` | secret | `openssl rand -hex 24` (bearer token for the operator pages) |
| `BUDGET_ALERT_EMAIL` | secret | your email for budget/kill-switch alerts (a secret so it is not public) |
| `AWS_DEPLOY_ROLE_ARN` | variable | RoleArn from 3.3 |
| `DOMAIN_NAME` | variable | `researchpaper-agentic-rag.ganesh-valtule.in` |
| `CERTIFICATE_ARN` | variable | the ISSUED certificate ARN (leave unset for a first deploy on the *.cloudfront.net URL) |
| `SNAPSHOT_SOURCE` | variable | `gh-release:eval-YYYYMMDD` (pinned corpus for the CI eval; set by `make pin-eval-snapshot`) |
| `RESERVED_CONCURRENCY` | variable, optional | `0` only while the account concurrency quota is 10 (3.3) |
| `LAMBDA_MEMORY_MB`, `DAILY_QUESTION_QUOTA` | variables, optional | defaults 1536 / 60; change them together (section 1). `DAILY_QUESTION_QUOTA=0` pauses `/ask`. Empty/unset: the template default on the first deploy, the previous value on later deploys |
| `FEEDBACK_TTL_DAYS` | variable, optional | days feedback is kept before DynamoDB TTL deletes it (default 180; empty/unset as above) |
| `CI_MODEL`, `EVAL_SYSTEM` | variables, optional | default `gemma4:latest` / `agent` |
| `APP_NAME` | variable, optional | default `researchpaper-agentic-rag` |

Then create the GitHub environment **production** (Settings > Environments); the deploy job runs in
it (the OIDC role trusts it), and you can add required reviewers there.

```bash
gh secret set OLLAMA_URL            # paste, not echoed
openssl rand -hex 32 | gh secret set ORIGIN_VERIFY_SECRET
openssl rand -hex 24 | gh secret set ADMIN_TOKEN
gh variable set AWS_DEPLOY_ROLE_ARN --body arn:aws:iam::<account>:role/researchpaper-agentic-rag-github-deploy
gh variable set DOMAIN_NAME --body researchpaper-agentic-rag.ganesh-valtule.in
gh variable set CERTIFICATE_ARN --body <arn>
```

### 3.6 Deploy

Actions > **Deploy (AWS serverless)** > Run workflow (later deploys run automatically after CI
passes on main). The job builds the zips, publishes the dependency layer if it changed, deploys
the stack (first time: CloudFront takes ~5-10 min), uploads the code, and checks `/health`.

```bash
aws cloudformation describe-stacks --region us-east-1 --stack-name researchpaper-agentic-rag \
  --query "Stacks[0].Outputs" --output table          # CloudFrontDomain = dxxxxxxxxxxxx.cloudfront.net
```

### 3.7 GoDaddy record 2: the site

| Type | Name (host) | Value (points to) | TTL |
|---|---|---|---|
| CNAME | `researchpaper-agentic-rag` | `dxxxxxxxxxxxx.cloudfront.net` | 600 s (or default 1 h) |

(GoDaddy cannot CNAME the bare `ganesh-valtule.in`; a subdomain is fine.) Check:

```bash
nslookup researchpaper-agentic-rag.ganesh-valtule.in           # -> CloudFront addresses
dig +short CNAME researchpaper-agentic-rag.ganesh-valtule.in    # -> dxxxxxxxxxxxx.cloudfront.net.
curl -sI https://researchpaper-agentic-rag.ganesh-valtule.in/ | head -n1
curl -s  https://researchpaper-agentic-rag.ganesh-valtule.in/health
```

A new CNAME usually resolves within minutes; caches can hold old answers up to the TTL.

### 3.8 Confirm and verify $0

Confirm the SNS subscription email ("AWS Notification - Subscription Confirmation"). After a day,
Billing > Bills shows $0.00 and the Free Tier page shows Lambda/DynamoDB/CloudFront usage inside
the limits. Move to the Paid plan before the Free plan's 6 months end (section 1).

## 4. How the pieces work

**Deploy without S3.** `aws cloudformation deploy` sends the template inline (it is < 51,200 bytes
and has no local artifacts; the function starts from a placeholder `InlineCode`). The code goes in
with `aws lambda update-function-code --zip-file` and the onnxruntime + numpy layer with
`publish-layer-version --zip-file` - both direct uploads are limited to 50 MB, so the build splits
them: `deps-layer.zip` 35.6 MB, `function.zip` 32.7 MB, 204 MB unzipped (limit 250 MB incl. the
Web Adapter layer). CI rebuilds them, checks the limits, and imports them inside the arm64 Lambda
Python 3.12 image. A layer is only republished when its dependency hash changes.

**Streaming.** Function URL `InvokeMode: RESPONSE_STREAM`, Lambda Web Adapter
`AWS_LWA_INVOKE_MODE=response_stream` (layer `LambdaAdapterLayerArm64:30`). CloudFront passes the
stream through with caching and compression off for everything except the edge-cacheable paths
`/`, `/dashboard`, `/favicon.ico`, `/static/*` and `/health`. Their cache policies only honour the
origin (MinTTL 0, DefaultTTL 0, no cookies/query strings/headers in the cache key): the app sends
`Cache-Control: public, max-age=300` (`/health`: `max-age=30`) on GET/HEAD 200 responses and
`no-store` on everything else, errors included, so nothing else is ever cached. CloudFront's
origin response timeout (60 s, the maximum without a quota increase) also applies *between packets*,
so `/ask` must write an NDJSON line (progress or heartbeat) at least every ~15 s.

**Origin protection.** The function URL is public (`AuthType NONE`: CloudFront origin access
control for Lambda URLs would require clients to sign POST bodies). CloudFront adds
`X-Origin-Verify: <ORIGIN_VERIFY_SECRET>` (overwriting any viewer-supplied value), and the app
rejects requests without it. Since October 2025 a public function URL needs both
`lambda:InvokeFunctionUrl` and `lambda:InvokeFunction` in its resource policy
([Lambda docs](https://docs.aws.amazon.com/lambda/latest/dg/urls-auth.html)); the SAM transform
generates both (`AppFunctionUrlPublicPermissions`, `AppFunctionURLInvokeAllowPublicAccess` with
`InvokedViaFunctionUrl`).

**Operator pages.** `/trace/*`, `/dashboard/data`, `/feedback/export`, `/docs`, `/redoc`,
`/openapi.json` need `Authorization: Bearer <ADMIN_TOKEN>`. The `/dashboard` HTML shell is public
(no data; it asks for the token). `/health` stays public and minimal.

**IAM.** The GitHub deploy role (`deploy/aws/github-oidc.yaml`) can create and change only roles
named `researchpaper-agentic-rag-*` that carry the `researchpaper-agentic-rag-boundary`
permissions boundary (logs of the app's log groups, items of the app's table, the kill switch's
`PutFunctionConcurrency`). Explicit denies stop it from touching its own role, removing or
replacing any role's boundary, or editing the boundary policy, so a stolen workflow token cannot
escalate beyond what the app stack itself needs.

**Index updates.** `.github/workflows/index-daily.yml` (04:17 UTC) runs two jobs. `index` has no
AWS credentials and only `contents: write`: it installs the hash-locked dependencies from
`ci/requirements-ingest.lock`, restores the newest snapshot into Postgres + Qdrant containers on
the runner, starts GROBID, runs `python -m paperqa.ingest --new-only` over the (untrusted) new
arXiv PDFs with no GitHub token in that step, and if anything new was indexed publishes
`index-YYYYMMDD` (snapshot + bundle + sha256) and keeps the newest 14 (never the
`SNAPSHOT_SOURCE` release). `point-lambda` (needs `index`, OIDC only, never sees a PDF) runs
`deploy/aws/set-index.sh`, a CloudFormation update that only changes
`IndexUrl/IndexVersion/IndexSha256` (previous template and secrets reused). The next cold start
downloads the new bundle. Regenerate the lock after changing dependencies (commands in its header).

**Rollback.** Code: Actions > Deploy > Run workflow with `ref` = an older commit SHA. Index:
`bash deploy/aws/set-index.sh index-YYYYMMDD https://github.com/<you>/researchpaper-agentic-rag/releases/download/index-YYYYMMDD/index-bundle.tar.gz <sha256>`.
DynamoDB data is untouched by both (the table is retained even if the stack is deleted).
Both refuse to run while the kill switch is engaged (section 2).

**Logs.** `aws logs tail /aws/lambda/researchpaper-agentic-rag --follow --region us-east-1`
(kept 1 day).

**Teardown.** `aws cloudformation delete-stack --stack-name researchpaper-agentic-rag`, delete the
layer versions (`aws lambda list-layer-versions --layer-name researchpaper-agentic-rag-deps`) and
the `-github` stack. The DynamoDB table **`researchpaper-agentic-rag-data` is retained**
(`DeletionPolicy: Retain`) and keeps its 10 RCU / 10 WCU of the 25 free per region: delete it
(`aws dynamodb delete-table --table-name researchpaper-agentic-rag-data`) unless you want its
traces and feedback. Re-creating the stack while it still exists fails with "already exists" on
purpose (the table has a fixed name), instead of silently creating a second table and pushing the
region to 20+20 provisioned units; delete or rename the old table first (export it with
`aws dynamodb scan` if you need the data).

### App contract (what `deploy/aws` expects from `paperqa.serverless`)

| Item | Value |
|---|---|
| ASGI app | `paperqa.serverless.lambda_app:app`, started by `deploy/aws/run.sh` on `127.0.0.1:$AWS_LWA_PORT` (8080) |
| Readiness | `GET /health` answers quickly without loading the bundle (statuses < 500 count as ready) |
| Dependencies | `deploy/aws/requirements-lambda.txt` (no psycopg / qdrant-client / lxml) |
| Env | `SERVING_BACKEND=serverless`, `INDEX_URL`, `INDEX_VERSION`, `INDEX_SHA256`, `BUNDLE_CACHE_DIR`, `OLLAMA_URL`, `SMALL_MODEL`, `STRONG_MODEL`, `DAILY_QUESTION_QUOTA` (0 = paused), `FEEDBACK_TTL_DAYS`, `ORIGIN_VERIFY_SECRET`, `ADMIN_TOKEN`, `DDB_TABLE` (single table, `pk`/`sk` strings, TTL attribute `expires_at`), `RERANK_MODEL`, `DATA_DIR=/tmp/paperqa`, `HF_HOME=/tmp/hf` |
| Streaming | `/ask` NDJSON with a line at least every ~15 s |
| Bundle | release asset `index-bundle.tar.gz` + `index-bundle.tar.gz.sha256` (`python -m paperqa.serverless.export --out DIR --archive gz --models`) |

## 5. CI

`.github/workflows/ci.yml` on every push to main and every pull request:

1. **Leak check**: gitleaks over the full history; `scripts/check-leaks.sh` with the `OLLAMA_URL`
   secret (skipped on forks): the URL, hostname and registrable domain, case-insensitive, binary
   files included, in every tracked file and every commit of the full history; fails if `.env`,
   keys, snapshot/bundle archives, `build/` or `.ci-cache/` are tracked. All third-party actions
   are pinned to full commit SHAs (version in a comment) and the gitleaks image by digest.
2. **Unit tests** with a Postgres service container.
3. **Lambda package**: build, size limits, arm64 import test, `sam validate --lint`, cfn-lint.
4. **Docker image** (optional path) + production compose and Caddyfile validation.
5. **Eval subset**: restores the pinned `SNAPSHOT_SOURCE` into Postgres + Qdrant containers, uses
   your Ollama server (`OLLAMA_URL` secret, `CI_MODEL` for both tiers, default `gemma4:latest`), and
   runs `python -m paperqa.eval.answers --system $SYSTEM --subset 20 --baseline ci/baseline.remote.json --margin 0.05`
   - exit 1 on a correctness drop > 0.05. Without the secret (forks) it falls back to a CPU Ollama
   with `qwen2.5:3b` and `ci/baseline.local.json`. Web fallback is off in CI. It skips with a notice
   when the test set or snapshot is missing and warns (no gate) until the baseline exists
   (`ci/README.md`).

## 6. Optional: self-hosted Docker deployment (paid)

`deploy/docker-compose.prod.yml` runs Caddy, the API, Postgres, Qdrant and SearxNG on one Docker
host (GROBID and the daily ingest only with `--profile ingest`, a local Ollama only with
`--profile local-llm`). This is **not** free on AWS beyond the 6-month Free plan.

Measured on the same corpus with the remote LLM (one question, `docker stats` + cgroup RSS):

| Service | Peak memory |
|---|---|
| api (uvicorn + fastembed + reranker) | ~2.1 GB (a 700 MB limit got it restarted) |
| qdrant (6.4k chunks; expect more for the full corpus) | ~370 MB |
| searxng | ~120 MB |
| postgres (tuned: shared_buffers 48 MB, 20 connections) | ~45 MB |
| caddy | ~20 MB |

So a 1-2 GB instance (t3.micro / t3.small) is **too small**; use >= 4 GB RAM (e.g. t3.medium or
m7i-flex.large; roughly $30-70/month on-demand in us-east-1 - approximate, check the EC2 pricing
page) plus a 30 GB gp3 volume. GPU and local-LLM: add `-f docker-compose.gpu.yml` and
`COMPOSE_PROFILES=local-llm` on a g4dn.xlarge (~$0.53/h, approximate).

```bash
sudo REPO_URL=https://github.com/<you>/researchpaper-agentic-rag.git DOMAIN=<host> bash deploy/ec2-bootstrap.sh
# later updates, on the host:
cd /opt/paperqa && git pull --ff-only && bash deploy/remote-deploy.sh
```

HTTPS options in `deploy/Caddyfile` (`DOMAIN`, `TLS_MODE`): a hostname with automatic Let's Encrypt
(`TLS_MODE=auto`; DNS A record straight to the host), a Cloudflare-proxied hostname with an origin
certificate in `CADDY_CERTS_DIR` (`TLS_MODE=origin`, SSL mode "Full (strict)"), `<ip-with-dashes>.sslip.io`
without owning a domain, or `DOMAIN=:80` for plain HTTP. The operator pages (`/dashboard/data`,
`/trace/*`, `/feedback/export`, `/docs`, `/redoc`, `/openapi.json`) fail closed: `ADMIN_AUTH=on`
(the compose default) + `ADMIN_PASSWORD_HASH` (from `caddy hash-password`, single-quoted in
`.env`) puts basic auth on them, and Caddy refuses to start when the hash is missing;
`ADMIN_AUTH=off` answers 404 on them. The `/dashboard` HTML shell stays public, as on serverless.
Postgres and Qdrant are published on 127.0.0.1 only (for `scripts/snapshot_*.sh` and SSH tunnels);
Caddy is the only public listener. Corpus moves between machines with
`scripts/snapshot_create.sh` / `scripts/snapshot_restore.sh` (`FORCE=1` to overwrite).
