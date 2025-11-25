# Base image from local build (see Deployment Guide)
ARG ISAACLAB_IMAGE=isaac-lab-base:latest
FROM ${ISAACLAB_IMAGE} AS base

# Set working directory
WORKDIR /workspace/GenNBV

# Copy project files
COPY . /workspace/GenNBV

# Debug: Find where CUDA is installed
RUN ls -la /usr/local && find /usr -name cuda.h || true

# Ensure CUDA paths are set for PyCUDA build
# We will update these after seeing the debug output
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV CPATH=${CUDA_HOME}/include
ENV LIBRARY_PATH=${CUDA_HOME}/lib64
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64

# Install dependencies
RUN ${ISAACLAB_PATH}/_isaac_sim/python.sh -m pip install -r requirements.txt

# Install the new environment package in editable mode
RUN ${ISAACLAB_PATH}/_isaac_sim/python.sh -m pip install --no-build-isolation -e .

# (Optional) Set python path if needed, but pip install -e . handles this usually.
# ENV PYTHONPATH="${PYTHONPATH}:/workspace/GenNBV"

# Default command to run training
# Default command to run training
CMD ["/workspace/isaaclab/_isaac_sim/python.sh", "gennbv_lab/train.py", "--headless"]
