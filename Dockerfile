FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml README.md ./
COPY agentrail ./agentrail
COPY evals ./evals
RUN pip install --no-cache-dir .
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
CMD ["uvicorn", "agentrail.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
