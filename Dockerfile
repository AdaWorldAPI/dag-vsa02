FROM python:3.11-slim
WORKDIR /app

# Install requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create data directory for LanceDB persistence
RUN mkdir -p /data/lancedb

# Copy application
COPY main.py .
COPY entrypoint.sh .
RUN chmod +x entrypoint.sh

# Entrypoint handles hydration before starting
ENTRYPOINT ["./entrypoint.sh"]
