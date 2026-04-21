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
AWS_REGION = os.getenv("AWS_REGION")

MODEL_S3_BUCKET = os.getenv("MODEL_S3_BUCKET")
MODEL_S3_PREFIX = os.getenv("MODEL_S3_PREFIX")

S3_BUCKET_PHOTO_SEARCH = os.getenv("S3_BUCKET_PHOTO_SEARCH")

TOP_K = int(os.getenv("TOP_K", "1000"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.40"))

# =========================
# CONSTANTS
# =========================
MODEL_BASE_PATH = "/tmp/insightface"
MODEL_NAME = "buffalo_l"

s3 = boto3.client(
    "s3",
    region_name=AWS_REGION
    # aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    # aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
)

face_app = None

# =========================
# RESPONSE
# =========================
def response(status, body):
    return {
        "statusCode": status,
        "body": json.dumps(body)
    }

# =========================
# DB CONNECTION
# =========================
def get_connection():
    conn = psycopg.connect(
        host=PG_HOST,
        dbname=PG_DB,
        user=PG_USER,
        password=PG_PASSWORD,
        sslmode="require"
    )
    register_vector(conn)
    return conn

# =========================
# DOWNLOAD IMAGE
# =========================
def download_s3_image(bucket, key):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    s3.download_fileobj(bucket, key, tmp)
    tmp.close()
    return tmp.name

# =========================
# DOWNLOAD MODEL
# =========================
def download_model_if_needed():
    model_root = os.path.join(MODEL_BASE_PATH, "models", MODEL_NAME)

    if os.path.exists(model_root) and os.listdir(model_root):
        print("✔ Model already exists")
        return

    print("⬇ Downloading model from S3...")

    paginator = s3.get_paginator("list_objects_v2")

    for page in paginator.paginate(Bucket=MODEL_S3_BUCKET, Prefix=MODEL_S3_PREFIX):
        for obj in page.get("Contents", []):
            key = obj["Key"]

            if key.endswith("/") or "._" in key:
                continue

            relative_path = key[len(MODEL_S3_PREFIX):].lstrip("/")
            local_path = os.path.join(model_root, relative_path)

            os.makedirs(os.path.dirname(local_path), exist_ok=True)

            print(f"Downloading {key} -> {local_path}")
            s3.download_file(MODEL_S3_BUCKET, key, local_path)

    print("✔ Model downloaded successfully")

# =========================
# LOAD MODEL
# =========================
def get_model():
    global face_app

    if face_app:
        return face_app

    download_model_if_needed()

    print("🚀 Loading InsightFace model...")

    face_app = FaceAnalysis(
        name=MODEL_NAME,
        root=MODEL_BASE_PATH,
        providers=["CPUExecutionProvider"],
        det_size=(640, 640)
    )

    face_app.prepare(ctx_id=-1, det_thresh=0.6)

    print("✔ Model ready")

    return face_app

# =========================
# NORMALIZE
# =========================
def normalize(emb):
    if emb is None:
        return None
    norm = np.linalg.norm(emb)
    return emb if norm == 0 else emb / norm

# =========================
# LAMBDA HANDLER
# =========================
def lambda_handler(event, context):

    conn = None
    cur = None
    image_path = None

    try:
        # -------- BODY -------- #
        body_raw = event.get("body")

        if isinstance(body_raw, str):
            body = json.loads(body_raw)
        elif isinstance(body_raw, dict):
            body = body_raw
        else:
            body = {}

        print("Parsed body:", body)

        s3_key_raw = body.get("s3_key")
        event_code = body.get("event_code")

        if not isinstance(s3_key_raw, str) or not event_code:
            return response(400, {"error": "missing or invalid params"})

        s3_key = unquote_plus(s3_key_raw)

        # -------- IMAGE -------- #
        image_path = download_s3_image(S3_BUCKET_PHOTO_SEARCH, s3_key)
        image = cv2.imread(image_path)

        if image is None:
            return response(400, {"error": "invalid image"})

        # -------- MODEL -------- #
        model = get_model()
        faces = model.get(image)

        print("Faces detected:", len(faces))

        if not faces:
            return response(200, {"matches": []})

        # -------- DB -------- #
        conn = get_connection()
        cur = conn.cursor()

        results = []

        query = """
            SELECT s3_key, face_index,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM face_embeddings
            WHERE event_code = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """

        # -------- SEARCH -------- #
        for i, face in enumerate(faces):

            if face.embedding is None:
                print(f"Skipping face {i} (no embedding)")
                continue

            emb = normalize(face.embedding)
            if emb is None:
                continue

            emb = emb.tolist()

            cur.execute(query, (emb, event_code, emb, TOP_K))

            for s3k, fidx, sim in cur.fetchall():
                if sim >= SIMILARITY_THRESHOLD:
                    results.append({
                        "query_face_index": i,
                        "s3_key": s3k,
                        "face_index": fidx,
                        "similarity": float(sim)
                    })

        return response(200, {"matches": results})

    except Exception as e:
        print("ERROR:", str(e))
        return response(500, {"error": str(e)})

    finally:
        if cur:
            cur.close()
        if conn:
            conn.close()
        if image_path and os.path.exists(image_path):
            os.remove(image_path)
