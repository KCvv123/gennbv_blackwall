# Base image from local build (see Deployment Guide)
ARG ISAACLAB_IMAGE=isaac-lab-base:latest
FROM ${ISAACLAB_IMAGE} AS base

# Set working directory
WORKDIR /workspace/GenNBV

# Copy project files
COPY . /workspace/GenNBV

# Set CUDA environment variables for PyCUDA build
# Explicitly set CFLAGS and LDFLAGS to help compiler find cuda.h and libraries
ENV CUDA_HOME="/usr/local/cuda-13.0"
ENV PATH="/usr/local/cuda-13.0/bin:${PATH}"
ENV CFLAGS="-I/usr/local/cuda-13.0/targets/x86_64-linux/include"
ENV CPPFLAGS="-I/usr/local/cuda-13.0/targets/x86_64-linux/include"
ENV LDFLAGS="-L/usr/local/cuda-13.0/lib64"
ENV LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH}"

# Install dependencies
RUN ${ISAACLAB_PATH}/_isaac_sim/python.sh -m pip install -r requirements.txt

# Install the new environment package in editable mode
RUN ${ISAACLAB_PATH}/_isaac_sim/python.sh -m pip install --no-build-isolation -e .

# (Optional) Set python path if needed, but pip install -e . handles this usually.
# ENV PYTHONPATH="${PYTHONPATH}:/workspace/GenNBV"

# Default command to run training
# Default command to run training
CMD ["/workspace/isaaclab/_isaac_sim/python.sh", "gennbv_lab/train.py", "--headless"]
