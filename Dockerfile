FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH

# Dependencies first (cached layer), then the app.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY .streamlit ./.streamlit
COPY docker ./docker
RUN uv sync --frozen --no-dev

# All user data (raw downloads, database, settings, Garmin token) lives in the /data volume.
ENV TRAINING_LAB_DATA=/data GARMINTOKENS=/data/.garminconnect SYNC_HOUR=6
VOLUME /data
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')"
CMD ["sh", "/app/docker/entrypoint.sh"]
