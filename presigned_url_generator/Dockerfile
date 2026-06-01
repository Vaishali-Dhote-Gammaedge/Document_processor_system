# Olympus - Presigned URL Generator Lambda
# Project: Olympus
# Owner: Deepak Kumar Singh

# Define custom function directory with default
ARG FUNCTION_DIR="/function"

# Define Chainguard registry with default (ADP Artifactory)
ARG CHAINGUARD_REGISTRY="docker.artifactory.us.caas.oneadp.com/innerspace/python"
ARG PYTHON_VERSION="3.12"

# ============================================
# STAGE 1: Build Stage (Heavy - with pip)
# ============================================
FROM ${CHAINGUARD_REGISTRY}:${PYTHON_VERSION}-chainguard-dev-uv AS build-image

# Include global args in this stage of the build
ARG FUNCTION_DIR

# Create work dir
WORKDIR ${FUNCTION_DIR}

# Copy requirements file
COPY requirements.txt .

# Install the function's dependencies
RUN uv pip install \
    --target ${FUNCTION_DIR} \
    --no-cache \
    -r requirements.txt

# Remove unnecessary files to reduce size
RUN find ${FUNCTION_DIR} -type d -name "tests" -exec rm -rf {} + 2>/dev/null || true && \
    find ${FUNCTION_DIR} -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true && \
    find ${FUNCTION_DIR} -type f -name "*.pyc" -delete && \
    find ${FUNCTION_DIR} -type f -name "*.pyo" -delete && \
    find ${FUNCTION_DIR} -type d -name "*.dist-info" -exec rm -rf {} + 2>/dev/null || true

# Copy function code and service modules
COPY app.py ${FUNCTION_DIR}/
COPY auth_service.py ${FUNCTION_DIR}/
COPY audit_service.py ${FUNCTION_DIR}/
COPY models.py ${FUNCTION_DIR}/

# ============================================
# STAGE 2: Production Stage (Minimal)
# ============================================
FROM ${CHAINGUARD_REGISTRY}:${PYTHON_VERSION}-chainguard-slim

# Include global args in this stage of the build
ARG FUNCTION_DIR
ARG CHAINGUARD_REGISTRY
ARG PYTHON_VERSION

# Set working directory to function root directory
WORKDIR ${FUNCTION_DIR}

# Copy ONLY the cleaned dependencies and code from build stage
COPY --from=build-image ${FUNCTION_DIR} ${FUNCTION_DIR}

# Set Azure AD Tenant ID (constant across all environments)
ENV AZURE_TENANT_ID="4c2c8480-d3f0-485b-b750-807ff693802f"

# Set allowed file types (both simple extensions and MIME types)
ENV ALLOWED_FILE_TYPES="pdf,jpg,jpeg,png,txt,doc,docx,xls,xlsx,csv,application/pdf,image/jpeg,image/jpg,image/png,text/plain,application/txt,text/txt,application/msword,application/vnd.openxmlformats-officedocument.wordprocessingml.document,application/vnd.ms-excel,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet,text/csv"

# Required permissions for presigned url generator authentication
ENV REQUIRED_PERMISSIONS="Document.Extract"

# Set runtime interface client as default command for the container runtime
ENTRYPOINT [ "/usr/bin/python", "-m", "awslambdaric" ]

# Pass the name of the function handler as an argument to the runtime
CMD [ "app.lambda_handler" ]