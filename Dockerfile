# Base image from Isaac Lab
ARG ISAACLAB_IMAGE=ghcr.io/isaac-sim/isaac-lab:latest
FROM ${ISAACLAB_IMAGE} AS base

# Set working directory
WORKDIR /workspace/GenNBV

# Copy project files
COPY . /workspace/GenNBV

# Install dependencies
RUN pip install -r requirements.txt

# Install the new environment package in editable mode
RUN pip install -e .

# Set python path to include the project root
ENV PYTHONPATH="${PYTHONPATH}:/workspace/GenNBV"

# Default command to run training
CMD ["python", "-m", "gennbv_lab.train", "--headless"]
