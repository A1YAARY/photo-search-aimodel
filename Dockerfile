FROM python:3.10-slim

# System dependencies for OpenCV / InsightFace
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Lambda Runtime Interface Client
RUN pip install awslambdaric

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app.py .
COPY test.py .


COPY insightface-models /tmp/insightface/models

# Lambda entrypoint
ENTRYPOINT ["python", "-m", "awslambdaric"]
CMD ["app.lambda_handler"]
