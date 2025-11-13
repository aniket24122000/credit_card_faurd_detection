# =======================================================
# 💳 Credit Card Fraud Detection - FastAPI Dockerfile
# =======================================================

# Base Image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy all project files
COPY . /app

# Install dependencies
RUN pip install --upgrade pip
RUN pip install -r requirements.txt

# Expose FastAPI port
EXPOSE 8000

# Run FastAPI server
CMD ["uvicorn", "app.predict:app", "--host", "0.0.0.0", "--port", "8000"]
