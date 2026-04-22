FROM public.ecr.aws/lambda/python:3.10

# System + build dependencies
RUN yum install -y \
    gcc \
    gcc-c++ \
    make \
    python3-devel \
    mesa-libGL \
    glib2 \
    && yum clean all

# Install Python deps
COPY requirements.txt .
RUN pip install --upgrade pip
RUN pip install --no-cache-dir --prefer-binary -r requirements.txt

# Copy code
COPY app.py .
COPY models/insightface /tmp/insightface/models

# Lambda handler
CMD ["app.lambda_handler"]