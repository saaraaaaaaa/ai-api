
# AI API Benchmarking

## Services

- API: http://localhost:8000
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000
- Locust: http://localhost:8089

## Start the benchmark environment

From the repository root:

```bash
docker compose \
  -f compose.yaml \
  -f compose.benchmark.yaml \
  --profile benchmark \
  up --build -d
```

## Run an interactive test

Open http://localhost:8089.

Suggested initial test:
- Users: 10
- Spawn rate: 2 users/second
- Duration: 2 minutes

## Run a headless benchmark

```bash
docker compose \
  -f compose.yaml \
  -f compose.benchmark.yaml \
  --profile benchmark \
  run --rm locust \
  --headless \
  -u 10 \
  -r 2 \
  -t 2m \
  --csv=/mnt/locust/results/baseline \
  --html=/mnt/locust/results/baseline.html
```

The CSV and HTML results are saved under `benchmark-results/`.

## Important interpretation

The mock provider returns deterministic text. These tests measure the API, database, HTTP handling, streaming and mock-provider integration.

They do not measure real model inference speed, GPU throughput or production capacity.

Record the following for each experiment:
- User count and spawn rate
- Test duration
- Requests per second
- Median and 95th-percentile latency
- Failure rate

Keep the configuration identical when comparing before/after optimizations.
