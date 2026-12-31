FROM python:3.11.12
# Install system dependencies
RUN apt update && apt install -y \
    build-essential \
    ffmpeg \
    libsm6 \
    poppler-utils \
    && apt clean

WORKDIR /workspace

# Copy requirements and install
COPY requirements.txt .
RUN pip install --upgrade pip
# instal pytorch with gpu
RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
# Install python dependencies
RUN pip install -r requirements.txt