FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

# Install CPU-only PyTorch
RUN pip install --no-cache-dir --timeout 1000 --retries 10 \
    torch \
    --index-url https://download.pytorch.org/whl/cpu

# Install remaining project dependencies
RUN pip install --no-cache-dir --timeout 1000 --retries 10 \
    -r requirements.txt

COPY . .

EXPOSE 8501
EXPOSE 8000

CMD ["python", "-m", "streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501"]