FROM python:3.10-slim-bullseye

WORKDIR /usr/src

COPY . .

RUN pip install --upgrade pip
RUN pip install --no-cache-dir -U ".[docker]"

# legacy entrypoint (former package, archived in old/); /usr/src on the path for submission/
ENV PYTHONPATH=/usr/src
CMD ["python", "old/main.py", "--config_path", "./old/config.ini"]
