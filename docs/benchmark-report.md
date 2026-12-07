# AI API Benchmark Report

## Summary

The API completed a Locust load test against the deterministic mock LLM
with zero failed requests.

## Results

| Metric | Result |
|---|---:|
| Total requests | 2,678 |
| Failed requests | 0 |
| Failure rate | 0% |
| Throughput | 22.33 requests/second |
| Average response time | 28.32 ms |
| Median response time | 25 ms |
| 90th percentile | 49 ms |
| 95th percentile | 60 ms |
| 99th percentile | 84 ms |
| Maximum response time | 294.11 ms |

## Endpoint results

| Endpoint | Requests | Failures | Average | Median |
|---|---:|---:|---:|---:|
| POST /chat | 1,492 | 0 | 35.07 ms | 31 ms |
| POST /chat/stream | 588 | 0 | 24.88 ms | 23 ms |
| GET /health | 298 | 0 | 12.29 ms | 8 ms |
| GET /ready | 300 | 0 | 17.41 ms | 13 ms |

## Interpretation

The API completed this test without reported request failures.
Both non-streaming and streaming endpoints remained responsive.
The results provide evidence that the API's request handling,
database persistence, and streaming path work under this tested load.

## Limitations

- The test used a deterministic mock LLM, not a production model.
- These measurements do not represent real model inference latency.
- Results depend on the test machine, workload, concurrency,
  and environment.
- GPU inference performance has not been benchmarked on this machine.

## Reproducibility

See [the benchmark instructions](../benchmarks/README.md) for
the Locust setup and commands used to run the benchmark.
