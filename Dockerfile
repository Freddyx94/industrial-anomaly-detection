# The API and the demo of Stage 5 in one image.
#
#   docker compose up --build -d   build the image and start the API and the demo (compose.yaml)
#   scripts/check_docker.sh        build it and run the Postman collection against a container
#
# Not in the image: the dataset, the trained models and the ImageNet weights. They are mounted
# from this machine when a container starts. MVTec AD's licence (CC BY-NC-SA 4.0) allows only
# non-commercial use under the same licence, and an image is easily passed on, so this project
# publishes nothing built from the dataset except a few credited figures. It also keeps the image
# small. .dockerignore lets in only the files copied below.

# The same Python version as .venv. "slim" is Debian without compilers and documentation.
FROM python:3.11.18-slim-trixie

# PYTHONUNBUFFERED: log lines show up in `docker logs` at once. PIP_NO_CACHE_DIR: pip keeps no
# copy of the downloaded files in the image. PIP_ROOT_USER_ACTION: installing as root is fine
# here, the container itself keeps it apart from the rest of the machine. PYTHONPATH: our package
# is used from src/ without installing it, so config.py finds the project root (/app) from its
# own location.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONPATH=/app/src

WORKDIR /app

# Libraries first, code later: Docker reuses an unchanged step from its cache, so a code edit
# does not download PyTorch again. PyTorch comes from its CPU-only index. The default Linux wheel
# is about 500 MB and pulls in NVIDIA's CUDA libraries; the CPU-only one is about 200 MB. A
# container on a Mac cannot use the Apple GPU anyway.
# Then two PyTorch folders the app never uses are deleted (about 180 MB): torch/test (129 test
# programs of PyTorch itself) and torch/include (C++ headers for building extensions; the slim
# image has no compiler anyway). In the same step: a file deleted in a later step still takes
# space, because every step is stored as its own layer on top of the earlier ones.
COPY requirements-serving.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        $(grep -oE '^torch(vision)?==[^ ]+' requirements-serving.txt) \
 && pip install -r requirements-serving.txt \
 && rm -rf /usr/local/lib/python3.11/site-packages/torch/test \
           /usr/local/lib/python3.11/site-packages/torch/include

# The app runs as a user without admin rights: someone who broke into the service could not
# change the image's files or install programs.
RUN useradd --create-home --shell /usr/sbin/nologin appuser

# The code and the few files it reads. They belong to root, so appuser can read but not change them.
COPY config.yaml ./
COPY src/ src/
COPY api/ api/
COPY app/ app/
COPY .streamlit/ .streamlit/
COPY results/stage4_thresholds.csv results/
COPY postman/examples/generated_part.png postman/examples/

USER appuser
# Matplotlib builds a list of fonts on first use (a few seconds): do it now, not on the demo's first page.
RUN python -c "import matplotlib.pyplot"

EXPOSE 8000 8501

# Docker asks the app every 30 s whether it works and shows "healthy" or "unhealthy" (docker ps,
# Docker Desktop). For the first 2 minutes (loading the models) failures do not count, and it
# asks every 2 s, so "healthy" shows up soon after the start. The demo sets HEALTH_URL to
# Streamlit's own check (compose.yaml). urlopen fails on any error status, e.g. 503.
ENV HEALTH_URL=http://127.0.0.1:8000/health
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --start-interval=2s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(os.environ['HEALTH_URL'], timeout=4)"]

# 0.0.0.0: listen on the container's own network, where Docker delivers the published port.
# Who can reach it from outside is set where the port is published (127.0.0.1 in compose.yaml).
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
