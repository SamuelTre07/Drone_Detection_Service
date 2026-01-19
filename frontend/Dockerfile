FROM python:3.12.11-slim

# to install uv
RUN pip install --default-timeout=1000 uv

# set working directory
WORKDIR /app

# This "activates" the virtual environment
ENV PATH="/app/.venv/bin:$PATH"

# copy the environment dependency files
COPY ".python-version" "pyproject.toml" "uv.lock" ./

# installing the dependencies
RUN UV_HTTP_TIMEOUT=500 uv sync --locked

# scripts needed for visualization
COPY "frontend.py" "visualize.py" ./

# expose port 8501
EXPOSE 8501

# code to be run on starting up the container
ENTRYPOINT ["streamlit", "run", "frontend.py", "--server.port=8501", "--server.address=0.0.0.0"]