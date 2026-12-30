# Python base image
FROM python:3.13-slim

# Install system-level dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgomp1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user (required for HF Spaces)
RUN useradd -m -u 1000 user

# Configure working directory
ENV HOME=/home/user
ENV PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# Copy dependency file
COPY --chown=user:user requirements.txt .

# Install pip
RUN pip install --no-cache-dir --upgrade pip

# Install CPU-only PyTorch
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu


# Install remaining Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Verify CPU-only PyTorch installation
RUN python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); assert torch.version.cuda is None"

# Copy application source, including locally downloaded models
COPY --chown=user:user . .

USER user

# Run FastAPI
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]