import os
import json
import cv2
import boto3
import psycopg
import numpy as np
import tempfile
from urllib.parse import unquote_plus
from insightface.app import FaceAnalysis

from pgvector.psycopg import register_vector

# =========================
# ENV VARIABLES
# =========================
PG_HOST = os.getenv("PG_HOST")
PG_DB = os.getenv("PG_DB")
PG_USER = os.getenv("PG_USER")
PG_PASSWORD = os.getenv("PG_PASSWORD")

MODEL_S3_BUCKET = os.getenv("MODEL_S3_BUCKET")
MODEL_S3_PREFIX = os.getenv("MODEL_S3_PREFIX")  # e.g. insightface-models/models/buffalo_l/

S3_BUCKET_PHOTO_SEARCH = os.getenv("S3_BUCKET_PHOTO_SEARCH")

TOP_K = int(os.getenv("TOP_K", "1000"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.40"))

# =========================
# CONSTANTS
# =========================
MODEL_BASE_PATH = "/tmp/insightface"
MODEL_NAME = "buffalo_l"

s3 = boto3.client("s3")
face_app = None

# =========================
# RESPONSE HELPERS
# =========================
def response(status, body):
    return {
        "statusCode": status,
        "body": json.dumps(body)
    }

def get_connection():
    return psycopg.connect(
        host=PG_HOST,
        dbname=PG_DB,
        user=PG_USER,
        password=PG_PASSWORD,
        sslmode="require"
    )

# =========================
# DOWNLOAD IMAGE
# =========================
def download_s3_image(bucket, key):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    s3.download_fileobj(bucket, key, tmp)
    tmp.close()
    return tmp.name

# =========================
# DOWNLOAD MODEL FROM S3
# =========================
def download_model_if_needed():

    model_root = os.path.join(MODEL_BASE_PATH, "models", MODEL_NAME)

    if os.path.exists(model_root) and len(os.listdir(model_root)) > 0:
        print("✔ Model already exists locally")
        return

    print("⬇ Downloading model from S3...")

    paginator = s3.get_paginator("list_objects_v2")

    for page in paginator.paginate(Bucket=MODEL_S3_BUCKET, Prefix=MODEL_S3_PREFIX):
        for obj in page.get("Contents", []):

            key = obj["Key"]

            # skip junk files
            if "._" in key or key.endswith("/"):
                continue

            relative_path = key.replace(MODEL_S3_PREFIX, "").lstrip("/")
            local_path = os.path.join(MODEL_BASE_PATH, "models", relative_path)

            os.makedirs(os.path.dirname(local_path), exist_ok=True)

            print(f"Downloading {key}")
            s3.download_file(MODEL_S3_BUCKET, key, local_path)

    print("✔ Model downloaded")

# =========================
# LOAD MODEL (LAZY)
# =========================
def get_model():
    global face_app

    if face_app:
        return face_app

    download_model_if_needed()

    print("🚀 Loading InsightFace model...")

    face_app = FaceAnalysis(
        name=MODEL_NAME,
        root=os.path.join(MODEL_BASE_PATH, "models"),
        providers=["CPUExecutionProvider"],
        det_size=(640, 640)
    )

    face_app.prepare(ctx_id=-1, det_thresh=0.6)

    print("✔ Model ready")

    return face_app

# =========================
# NORMALIZE EMBEDDING
# =========================
def normalize(emb):
    norm = np.linalg.norm(emb)
    return emb if norm == 0 else emb / norm

# =========================
# LAMBDA HANDLER
# =========================
def lambda_handler(event, context):

    try:
        body = json.loads(event.get("body", "{}")) if "body" in event else event

        s3_key = unquote_plus(body.get("s3_key"))
        event_code = body.get("event_code")

        if not s3_key or not event_code:
            return response(400, {"error": "missing params"})

        # ---------------- IMAGE ---------------- #
        image_path = download_s3_image(S3_BUCKET_PHOTO_SEARCH, s3_key)
        image = cv2.imread(image_path)

        if image is None:
            return response(400, {"error": "invalid image"})

        # ---------------- MODEL ---------------- #
        model = get_model()
        faces = model.get(image)

        if not faces:
            return response(200, {"matches": []})

        conn = get_connection()
        cur = conn.cursor()

        results = []

        # register pgvector
        register_vector(conn)

        # ---------------- SEARCH ---------------- #
        for i, face in enumerate(faces):

            emb = normalize(face.embedding)
            vec = emb.tolist()

            query = """
                SELECT s3_key, face_index,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM face_embeddings
                WHERE event_code = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
            """

            cur.execute(query, (vec, event_code, vec, TOP_K))

            for s3k, fidx, sim in cur.fetchall():

                if sim < SIMILARITY_THRESHOLD:
                    continue

                results.append({
                    "query_face_index": i,
                    "s3_key": s3k,
                    "face_index": fidx,
                    "similarity": float(sim)
                })

        cur.close()
        conn.close()

        return response(200, {"matches": results})

    except Exception as e:
        print("ERROR:", str(e))
        return response(500, {"error": str(e)})
