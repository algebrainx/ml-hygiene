FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/algebrainx/ml-hygiene"
LABEL org.opencontainers.image.licenses="MIT"

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory '*'

RUN useradd --create-home --uid 10001 app

COPY mlhygiene.py /app/mlhygiene.py

WORKDIR /work
USER app
ENTRYPOINT ["python", "/app/mlhygiene.py"]
