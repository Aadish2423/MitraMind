# MitraMind on a Hugging Face Docker Space (free CPU tier: 2 vCPU, 16 GB RAM).
# deploy.py uploads this file with the app under app/; Hugging Face builds and runs it on its own servers.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libsndfile1 ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -u 1000 user

# Python dependencies. requirements.txt pins the CUDA build of torch for local GPUs; a Space has none.
COPY app/requirements.txt app/requirements-phase1.txt /tmp/req/
RUN pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r /tmp/req/requirements.txt -r /tmp/req/requirements-phase1.txt

USER user
WORKDIR /home/user

# Trained cue models m1-m3 (about 2.6 GB, from the GitHub release) and Whisper-small for voice messages.
# Both layers stay cached until download_models.py changes.
COPY --chown=user app/src/download_models.py /home/user/cue-models/src/download_models.py
RUN mkdir -p /home/user/cue-models/models && python /home/user/cue-models/src/download_models.py
RUN python -c "from huggingface_hub import snapshot_download; \
snapshot_download('openai/whisper-small', allow_patterns=['*.json', '*.txt', 'model.safetensors'])"

# The app itself.
COPY --chown=user app/ /home/user/app/
RUN rm -rf /home/user/app/models \
 && ln -s /home/user/cue-models/models /home/user/app/models \
 && mkdir -p /home/user/app/var
COPY --chown=user start.sh /home/user/start.sh

# Defaults; Space variables and secrets override them at runtime.
ENV MITRAMIND_ENV=dev \
    MITRAMIND_DB=/home/user/app/var/mitramind.db \
    MITRAMIND_CHAT_LLM=openai:openai/gpt-oss-120b@https://api.groq.com/openai/v1 \
    MITRAMIND_LLM=openai:openai/gpt-oss-120b@https://api.groq.com/openai/v1

EXPOSE 7860
CMD ["sh", "/home/user/start.sh"]
