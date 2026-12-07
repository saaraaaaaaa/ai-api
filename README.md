
## Running with Docker

### Prerequisites

- Docker Desktop
- Docker Compose

### Configuration

Create a local environment file if you don't already have one:

```bash
cp .env.example .env
```

Configure your PostgreSQL credentials in `.env`.

### Start the application

```bash
docker compose up --build -d
```

### Check container status

```bash
docker compose ps
```

### View API logs

```bash
docker compose logs -f api
```

### Access the API

- API: http://localhost:8000
- Swagger documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health

### Stop the application

```bash
docker compose down
```

PostgreSQL data is stored in a persistent Docker volume.

To remove the database volume as well (destructive):

```bash
docker compose down -v
```

## Continuous Integration

GitHub Actions automatically runs:

- Ruff linting
- Ruff formatting checks
- Alembic migrations against PostgreSQL
- Pytest

The workflow runs on pushes and pull requests targeting `main`.
