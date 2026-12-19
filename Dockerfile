# Digest of python:3.13-slim fetched from Docker Hub on 2026-12-19; refresh periodically for security patches
FROM python:3.13-slim@sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.txt requirements-real.txt pyproject.toml ./
RUN pip install -r requirements.txt
# Optional: docker build --build-arg WITH_REAL_PROVIDERS=1 . (UNTESTED; faster-whisper is not
# included, add it yourself if you want local STT)
ARG WITH_REAL_PROVIDERS=0
RUN if [ "$WITH_REAL_PROVIDERS" = "1" ]; then pip install -r requirements-real.txt; fi
COPY src ./src
RUN pip install --no-deps .

# Non-root, writable data dir for the SQLite calendar
RUN useradd --system --uid 10001 --home-dir /data app && mkdir /data && chown app /data
USER app
ENV VOICE_DB_PATH=/data/calendar.db
VOLUME /data

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"

# Container networking needs a non-loopback bind; the CLI refuses that without VOICE_WS_AUTH_TOKEN.
CMD ["voice-agent", "serve", "--host", "0.0.0.0", "--port", "8000"]
