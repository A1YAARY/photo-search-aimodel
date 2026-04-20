FROM public.ecr.aws/lambda/python:3.10

# Install system dependencies required by OpenCV + insightface
RUN yum install -y \
    libglvnd-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && yum clean all

# Copy requirements
COPY requirements.txt .

# Install python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy function code
COPY app.py ${LAMBDA_TASK_ROOT}

# Set handler
CMD ["app.lambda_handler"]
