FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY fixonce ./fixonce
RUN uv sync --frozen --no-dev
RUN useradd -m app && mkdir state && chown app state
USER app
EXPOSE 8080
CMD [".venv/bin/fixonce", "serve", "--host", "0.0.0.0", "--port", "8080"]
