import json
import os
import boto3
import psycopg2
import numpy as np
import cv2
import zipfile
from urllib.parse import unquote_plus
from insightface.app import FaceAnalysis

# ---------------- CONFIG ---------------- #

S3_BUCKET = os.getenv("S3_BUCKET")
AWS_REGION = os.getenv("AWS_REGION")

MODEL_BUCKET = os.getenv("MODEL_BUCKET")
MODEL_KEY = os.getenv("MODEL_KEY", "models/buffalo_l.zip")

SIMILARITY_THRESHOLD = 0.4
TOP_K = 20

MODEL_DIR = "/tmp/models"
MODEL_PATH = "/tmp/models/buffalo_l"

s3 = boto3.client("s3")

face_app = None  # lazy load

DB_CONFIG = {
    "host": os.getenv("DB_HOST"),
    "database": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "port": os.getenv("DB_PORT"),
}

# ---------------- MODEL LOADING ---------------- #

def download_model_from_s3():

    if os.path.exists(MODEL_DIR) and len(os.listdir(MODEL_DIR)) > 0:
        print("✔ Model already exists in /tmp")
        return

    print("⬇ Downloading model from S3...")

    paginator = s3.get_paginator("list_objects_v2")

    for page in paginator.paginate(Bucket=MODEL_BUCKET, Prefix=MODEL_PREFIX):
        for obj in page.get("Contents", []):

            key = obj["Key"]

            # skip junk files
            if "._" in key:
                continue
            if key.endswith("/"):
                continue

            relative_path = key.replace(MODEL_PREFIX, "").lstrip("/")
            local_path = os.path.join(MODEL_DIR, relative_path)

            os.makedirs(os.path.dirname(local_path), exist_ok=True)

            print(f"Downloading {key}")
            s3.download_file(MODEL_BUCKET, key, local_path)

    print("✔ S3 model ready")


def get_model():
    global face_app

    if face_app:
        return face_app

    download_and_extract_model()

    print("🚀 Loading InsightFace model...")

    face_app = FaceAnalysis(
        name="buffalo_l",
        root=MODEL_DIR,
        providers=["CPUExecutionProvider"],
        det_size=(640, 640)
    )

    face_app.prepare(ctx_id=-1, det_thresh=0.6)

    print("✔ Model loaded")

    return face_app

# ---------------- HELPERS ---------------- #

def get_connection():
    return psycopg2.connect(**DB_CONFIG, sslmode="require")


def download_image(key):
    obj = s3.get_object(Bucket=S3_BUCKET, Key=key)
    img = obj["Body"].read()
    np_arr = np.frombuffer(img, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)


def build_url(key):
    return f"https://{S3_BUCKET}.s3.{AWS_REGION}.amazonaws.com/{key}"


def response(status, body):
    return {
        "statusCode": status,
        "headers": {
            "Content-Type": "application/json"
        },
        "body": json.dumps(body)
    }

# ---------------- LAMBDA HANDLER ---------------- #

def lambda_handler(event, context):

    try:
        body = json.loads(event.get("body", "{}")) if "body" in event else event

        s3_key = unquote_plus(body.get("s3_key"))
        event_code = body.get("event_code")

        if not s3_key or not event_code:
            return response(400, {"error": "missing params"})

        # ---------------- IMAGE ---------------- #
        image = download_image(s3_key)

        # ---------------- MODEL ---------------- #
        model = get_model()
        faces = model.get(image)

        if not faces:
            return response(200, {"matches": []})

        conn = get_connection()
        cur = conn.cursor()

        results = []

        # ---------------- SEARCH ---------------- #
        for i, face in enumerate(faces):

            emb = face.embedding
            emb = emb / np.linalg.norm(emb)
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
                    "similarity": float(sim),
                    "url": build_url(s3k)
                })

        cur.close()
        conn.close()

        return response(200, {"matches": results})

    except Exception as e:
        print("ERROR:", str(e))
        return response(500, {"error": str(e)})
