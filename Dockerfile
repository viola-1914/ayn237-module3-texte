# Service texte AllYouNeed 237 (contrat C3). Une seule image, deux usages :
#   docker build --build-arg MODE=doublure -t ayn237-texte:doublure .    (léger, réponses fabriquées)
#   docker build -t ayn237-texte:0.2.0 .                                  (vrais modèles, processeur)
# Paramètres par variables d'environnement seulement (voir README) ; les modèles ne sont pas dans
# l'image : on monte le dossier des artefacts sur /artefacts.
FROM python:3.12-slim

ARG MODE=reel
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    AYN_MODE=${MODE} \
    AYN_ARTEFACTS=/artefacts \
    HF_HOME=/artefacts/hf \
    PORT=8003

WORKDIR /app
COPY requirements-doublure.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements-doublure.txt \
 && if [ "$MODE" = "reel" ]; then \
      pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt; \
    fi

COPY src ./src
COPY contrats ./contrats
COPY config ./config

RUN useradd --create-home service && mkdir -p /artefacts && chown -R service /app /artefacts
USER service
EXPOSE 8003
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8003') + '/sante', timeout=4)"
CMD ["sh", "-c", "uvicorn ayn_texte.api:app --host 0.0.0.0 --port ${PORT}"]
