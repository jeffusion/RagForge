#!/bin/bash
set -e

echo "Running database migrations..."
for f in /app/migrations/*.sql; do
  [ -f "$f" ] || continue
  echo "  Applying $(basename "$f")..."
  PGPASSWORD="${POSTGRES_PASSWORD:-devpassword}" psql \
    -h postgres -U rag -d rag_qa \
    -f "$f" 2>&1 | tail -1
done
echo "Migrations complete."

echo "Starting application..."
exec uvicorn app.main:app --host 0.0.0.0 --port 8000
