FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN apt-get update && apt-get install --no-install-recommends -y libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/quantwalk
COPY requirements-linux.txt .
RUN pip install --no-cache-dir -c requirements-linux.txt torch==2.8.0 --extra-index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src src
RUN pip wheel --no-deps -w /opt/wheels . && pip install --no-cache-dir -c requirements-linux.txt /opt/wheels/*.whl
RUN useradd --create-home --uid 10001 researcher
COPY examples/*.sources.json /opt/quantwalk/examples/
USER researcher
ENTRYPOINT ["quantwalk"]
CMD ["--help"]

FROM runtime AS test
USER root
COPY tests tests
RUN pip install --no-cache-dir -c requirements-linux.txt pytest ruff
USER researcher
RUN ruff check --no-cache src tests && python -m pytest -q -p no:cacheprovider
