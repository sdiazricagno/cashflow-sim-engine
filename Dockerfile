FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts

RUN python -m pip install --no-cache-dir -r requirements.txt

ENTRYPOINT ["cashflow-sim"]
CMD ["--help"]
