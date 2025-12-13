FROM python:3.11-slim-bullseye
WORKDIR /app
COPY requirements.txt /app/
RUN apt-get update && \
    apt-get install -y git libgl1-mesa-glx libglib2.0-0 && \
    pip install --no-cache-dir -r requirements.txt
COPY . /app/
CMD [ "./run_infer_i2v_gguf.sh" ]
