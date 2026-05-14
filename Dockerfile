# Use an official PyTorch image with Python 3.10
FROM nvcr.io/nvidia/pytorch:24.01-py3

# Set environment variables
ENV PYTHONDWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

ENV PIP_NO_BUILD_ISOLATION=1
ENV PIP_ONLY_BINARY=:all:
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
    

# Install system dependencies
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential \
    git \
    libsndfile1 \
    ffmpeg \
    libsm6 \
    libxext6 \
    screen \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage Docker cache
COPY requirements.txt /tmp/
COPY minimal_requirements.txt /tmp/


# Install Python dependencies in the virtual environment
RUN pip install --upgrade pip setuptools wheel && \
    # First install PyTorch with CUDA 12.1
    pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121 && \
    # Then install tokenizers with its dependencies
    pip install tokenizers==0.20.3 && \
    # Then install langchain-huggingface with no deps to prevent re-installing tokenizers
    pip install --no-deps langchain-huggingface==0.3.1 && \
    # Then install the rest of the requirements (excluding torch packages)
    pip install -r /tmp/requirements.txt && \
    pip install -r /tmp/minimal_requirements.txt && \
    pip install jupyter ipython

# Create a user and group
ARG USER=msc
ARG USER_ID=1000
ARG USER_GROUP=msc
ARG USER_GROUP_ID=1000
ARG USER_HOME=/home/${USER}
RUN addgroup --gid ${USER_GROUP_ID} ${USER_GROUP}
RUN adduser --gecos "" --disabled-password --uid ${USER_ID} -gid ${USER_GROUP_ID} ${USER}
USER $USER

# Copy project files to container
COPY . /tmp/

VOLUME /data
WORKDIR /data


# Set environment variables from .env file if it exists
RUN if [ -f .env ]; then \
        set -a && \
        . ./.env && \
        set +a \
    ; fi

