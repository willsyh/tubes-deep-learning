# Image CPU untuk prototipe (API + Streamlit dalam satu container)
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" python-multipart streamlit requests \
    numpy pandas pillow matplotlib scikit-learn
COPY src ./src
COPY app ./app
COPY models/deploy ./models/deploy
EXPOSE 8000 8501
CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port 8000 & streamlit run app/streamlit_app.py --server.port 8501 --server.address 0.0.0.0"]
