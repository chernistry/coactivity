FROM python:3.13-slim-bookworm@sha256:e7eb637a371cde6969075753238611dfda78dc9eeea4b5790708ebf4f1addee7
LABEL org.opencontainers.image.source="https://github.com/chernistry/coactivity" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.description="Offline Coactivity CLI for event analysis and evidence review"
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
COPY requirements.txt /tmp/
RUN python -m pip --disable-pip-version-check install --no-cache-dir --only-binary=:all: --require-hashes -r /tmp/requirements.txt
COPY coactivity-*.whl /tmp/
ARG WHEEL_SHA256
RUN echo "$WHEEL_SHA256  $(echo /tmp/coactivity-*.whl)" | sha256sum --strict -c - \
    && python -m pip --disable-pip-version-check install --no-index --no-deps /tmp/coactivity-*.whl \
    && python -m pip check
WORKDIR /work
USER 65532:65532
ENTRYPOINT ["coactivity"]
CMD ["--help"]
