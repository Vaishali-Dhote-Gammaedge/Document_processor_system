# Olympus - Event Trigger Processor Lambda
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
    # --no-cache \
    -r requirements.txt

# Remove unnecessary files to reduce size
RUN find ${FUNCTION_DIR} -type d -name "tests" -exec rm -rf {} + 2>/dev/null || true && \
    find ${FUNCTION_DIR} -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true && \
    find ${FUNCTION_DIR} -type f -name "*.pyc" -delete && \
    find ${FUNCTION_DIR} -type f -name "*.pyo" -delete && \
    find ${FUNCTION_DIR} -type d -name "*.dist-info" -exec rm -rf {} + 2>/dev/null || true

# Copy application code
COPY app.py ${FUNCTION_DIR}/

# Copy all modules (models, services, utils, prompts, workflows)
COPY models/ ${FUNCTION_DIR}/models/
COPY services/ ${FUNCTION_DIR}/services/
COPY utils/ ${FUNCTION_DIR}/utils/
COPY prompts/ ${FUNCTION_DIR}/prompts/
COPY workflows/ ${FUNCTION_DIR}/workflows/

# Create certs directory explicitly
RUN mkdir -p ${FUNCTION_DIR}/certs

# Copy SSL certificate for ADP internal services
COPY ADP_Internal_Root_CA_GN2.pem ${FUNCTION_DIR}/certs/ADP_Internal_Root_CA_GN2.pem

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

# ENV AZURE_CLIENT_ID=807861fa-2ecf-4b90-b97c-c8387183ffa7
#ENV AZURE_CLIENT_ID=9ed27be6-eba9-4f54-95f5-0761244017bb
ENV AZURE_CLIENT_ID=94ac9f53-8445-4a9f-828f-3593a945c90b
ENV AZURE_TENANT_ID=4c2c8480-d3f0-485b-b750-807ff693802f
# ENV AZURE_CLIENT_SECRET=GOG8Q~ztR-pyiHt8eQ31poX_oGC.saZgyfWNPaom
# ENV AZURE_CLIENT_SECRET=wLh8Q~a~OcmyAmXEsB6Cb6jcU.Pf2qxwMH2oxcXH
#ENV AZURE_CLIENT_SECRET=c_.8Q~EQ~yl_RPvRBFNnRZUYS_EEsXxsyJJMrddb
ENV AZURE_CLIENT_SECRET=F_B8Q~AhkaC~ADnFcdkxJTehRlrHdhf5ySQbhcPA
ENV AZURE_BEARER_TOKEN_URL=https://login.microsoftonline.com/4c2c8480-d3f0-485b-b750-807ff693802f/oauth2/v2.0/token/


# Azure Text Analytics Configuration (Legacy - not used with Gateway)
ENV AZURE_TEXT_ANALYTICS_ENDPOINT=https://lang-rpa-blueprism-weu-nonprod.cognitiveservices.azure.com/

ENV AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT=https://form-rpa-blueprism-weu-nonprod.cognitiveservices.azure.com/
# Azure Gateway Configuration (NEW - network-accessible endpoint)
# If this is set, Gateway service will be used automatically
# ENV AZURE_GATEWAY_ENDPOINT=https://acgw.langservice.chatadp-inp.euwe3.scn.aws.adp/EU/REST/LANGSERVICE/language/:analyze-text?api-version=2025-05-15-preview
ENV AZURE_GATEWAY_ENDPOINT=https://internal-nonprod-alb-adpchat-gw-1464157745.eu-west-3.elb.amazonaws.com/EU/REST/LANGSERVICE/language/:analyze-text?api-version=2024-11-01

# Azure OpenAI Configuration (REQUIRED - ADD YOUR VALUES)
ENV AZURE_OPENAI_ENDPOINT=https://aigateway-emea-nonprod.oneadp.com/v0/r0
ENV AZURE_OPENAI_API_VERSION=2023-03-15-preview
ENV AZURE_OPENAI_DEPLOYMENT=gpt-4.1-mini_2025-04-14-pgo-emea
# ENV AZURE_OPENAI_DEPLOYMENT=gpt-5-mini_2025-08-07-pgo-emea

#AWS Bedrock Configuration
ENV LLM_PROVIDER=bedrock
ENV BEDROCK_ENDPOINT=https://aigateway-emea-nonprod.oneadp.com/v0/r1
ENV BEDROCK_API_VERSION=2025-05-14
#ENV BEDROCK_DEPLOYMENT=anthropic.claude-sonnet-4-20250514-v1:0-pgo
ENV BEDROCK_DEPLOYMENT=anthropic.claude-sonnet-4-5-20250929-v1:0-pgo
ENV BEDROCK_MAX_TOKENS=60000
ENV BEDROCK_TEMPERATURE=0.0

# Optional settings
ENV AZURE_LANGUAGE=en
ENV AZURE_MAX_RETRIES=3
ENV AZURE_TIMEOUT_SECONDS=200
ENV AZURE_ENABLE_CACHING=true
ENV AWS_REGION=eu-west-3
# ENV SSL_CERT_PATH=/var/task/certs/ADP_Internal_Root_CA_GN2.pem
# ENV SSL_CERT_FILE=/var/task/certs/ADP_Internal_Root_CA_GN2.pem

ENV SSL_CERT_PATH=/function/certs/ADP_Internal_Root_CA_GN2.pem
ENV SSL_CERT_FILE=/function/certs/ADP_Internal_Root_CA_GN2.pem

# ENV OCR_TECH=AWS
# ENV OCR_TECH=AZURE

#ENV for maximum pages allowed for LLM classification in welcome_pack node
ENV MAX_PAGES=3



# Set runtime interface client as default command for the container runtime
ENTRYPOINT [ "/usr/bin/python", "-m", "awslambdaric" ]

# Pass the name of the function handler as an argument to the runtime
CMD [ "app.lambda_handler" ]