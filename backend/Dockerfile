FROM python:3.12.11-slim

# to install uv
RUN pip install --default-timeout=1000 uv

# set working directory
WORKDIR /app

# This "activates" the virtual environment so uvicorn is found automatically
ENV PATH="/app/.venv/bin:$PATH"

# copy the environment dependency files
COPY ".python-version" "pyproject.toml" "uv.lock" ./

# installing the dependencies
RUN UV_HTTP_TIMEOUT=500 uv sync --locked

# scripts needed for inference
COPY "app.py" "config.py" "post_inference.py" "predict.py" "preprocessing.py" "drone_yolo11_v1.onnx" ./

# expose port 9012
EXPOSE 9012

# code to be run on starting up the container
ENTRYPOINT [ "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "9012" ]