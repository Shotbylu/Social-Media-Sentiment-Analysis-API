FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /bin/

WORKDIR /srv
ENV HF_HOME=/srv/models UV_COMPILE_BYTECODE=1 PATH="/srv/.venv/bin:$PATH"
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

COPY app app
# Put the model in the image so the container starts without a download.
RUN python -c "from app.model import load; load()"
ENV HF_HUB_OFFLINE=1

RUN useradd --system web
USER web
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
