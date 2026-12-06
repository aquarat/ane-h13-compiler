# Build userspace on AArch64. No device access is required.
FROM docker.io/library/python:3.12-slim@sha256:c61cffc3bacb94ed026ff8b45d5114b7693dd0420baca0a1ace0e3d0ce9035fd
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libc6-dev make libdrm-dev
COPY requirements.txt /opt/ane/requirements.txt
RUN pip install --no-cache-dir -r /opt/ane/requirements.txt
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /src
