# 1-Click Free Full-Stack Deployment (Hugging Face Spaces Docker / Render)
FROM python:3.10-slim

WORKDIR /app

# Copy requirements and install CPU PyTorch + ML stack
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt uvicorn starlette

# Copy source code, pre-computed MIMIC-IV Demo benchmark outputs, and built React SPA
COPY src ./src
COPY tests ./tests
COPY outputs ./outputs
COPY frontend/dist ./frontend/dist
COPY run_pipeline.py api_server.py app.py README.md INTERVIEW_GUIDE.md ./

EXPOSE 7860
ENV PORT=7860

CMD ["sh", "-c", "uvicorn api_server:app --host 0.0.0.0 --port ${PORT:-7860}"]
