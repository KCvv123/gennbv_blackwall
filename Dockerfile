# Base image from local build (see Deployment Guide)
ARG ISAACLAB_IMAGE=isaac-lab-base:latest
FROM ${ISAACLAB_IMAGE} AS base

# Set working directory
WORKDIR /workspace/GenNBV

# Copy project files
COPY . /workspace/GenNBV

# Set CUDA environment variables
ENV CUDA_HOME="/usr/local/cuda-13.0"
ENV PATH="/usr/local/cuda-13.0/bin:${PATH}"

# Fix PyCUDA build: Symlink cuda.h to standard include path
# This bypasses issues with CFLAGS propagation in pip
USER root
RUN ln -sf /usr/local/cuda-13.0/targets/x86_64-linux/include/cuda.h /usr/include/cuda.h

# Install dependencies
RUN ${ISAACLAB_PATH}/_isaac_sim/python.sh -m pip install -r requirements.txt

# Install the new environment package in editable mode
RUN ${ISAACLAB_PATH}/_isaac_sim/python.sh -m pip install --no-build-isolation -e .

# (Optional) Set python path if needed, but pip install -e . handles this usually.
# ENV PYTHONPATH="${PYTHONPATH}:/workspace/GenNBV"

# Default command to run training
# Default command to run training
CMD ["/workspace/isaaclab/_isaac_sim/python.sh", "gennbv_lab/train.py", "--headless"]
