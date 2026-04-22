import os
import json
import cv2
import boto3
import psycopg
import numpy as np
import tempfile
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
MODEL_S3_PREFIX = os.getenv("MODEL_S3_PREFIX")  # e.g., "insightface-models/"


TOP_K = int(os.getenv("TOP_K", "1000"))   # High TOP_K for accurate search
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.40"))

S3_BUCKET_PHOTO_SEARCH = os.getenv("S3_BUCKET_PHOTO_SEARCH")
PHOTO_SEARCH_PATH = os.getenv("PHOTO_SEARCH_PATH")

# =========================
# CONSTANTS
# =========================
MODEL_BASE_PATH = "/tmp/insightface"
MODEL_NAME = "buffalo_l"

s3 = boto3.client("s3")
face_app = None  # Lazy load InsightFace model

# =========================
# DOWNLOAD MODEL IF NEEDED
# =========================
def download_model_if_needed():
    model_root = os.path.join(MODEL_BASE_PATH, "models", MODEL_NAME)

    if os.path.exists(model_root) and any(os.scandir(model_root)):
        print("Model already exists in /tmp, skipping download")
        return

    print("Downloading model from S3...")
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=MODEL_S3_BUCKET, Prefix=MODEL_S3_PREFIX):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            relative_path = key[len(MODEL_S3_PREFIX):].lstrip("/")
            local_path = os.path.join(MODEL_BASE_PATH, relative_path)
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            print(f"Downloading {key} -> {local_path}")
            s3.download_file(MODEL_S3_BUCKET, key, local_path)
    print("Model downloaded successfully")

# =========================
# LOAD MODEL (LAZY)
# =========================

def model_exists_locally():
    model_root = os.path.join(MODEL_BASE_PATH, "models", MODEL_NAME)
    return os.path.exists(model_root) and any(os.scandir(model_root))


def get_model():
    global face_app
    if face_app:
        return face_app

    # 1️⃣ Check if model exists locally (baked into image or cached in /tmp)
    if model_exists_locally():
        print("Model found locally. Skipping S3 download.")
    else:
        print("Model not found locally. Downloading from S3...")
        download_model_if_needed()

    # 2️⃣ Initialize model
    print("Initializing InsightFace model...")
    face_app = FaceAnalysis(
        name=MODEL_NAME,
        root=MODEL_BASE_PATH,
        providers=["CPUExecutionProvider"],
        det_size=(640, 640)
    )
    face_app.prepare(ctx_id=-1, det_thresh=0.6)
    print("Model ready")

    return face_app



# =========================
# IMAGE DOWNLOAD
# =========================
def download_s3_image(bucket, key):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    s3.download_fileobj(bucket, key, tmp)
    tmp.close()
    return tmp.name

def generate_presigned_url(bucket, key):
    return s3.generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket, "Key": key},
        ExpiresIn=7200
    )

# =========================
# FACE PREPROCESSING
# =========================
def preprocess_face(img, face):
    # Select best face bounding box
    bbox = face.bbox.astype(int)
    x1, y1, x2, y2 = bbox
    face_crop = img[y1:y2, x1:x2]
    face_crop_resized = cv2.resize(face_crop, (112, 112))
    embedding = face.embedding.astype(np.float32)
    embedding /= np.linalg.norm(embedding)  # Normalize embedding
    return embedding

# =========================
# LAMBDA HANDLER
# =========================
def lambda_handler(event, context):
    conn = cur = None
    image_path = None

    try:
        body = event.get("body") if isinstance(event, dict) else event
        if isinstance(body, str):
            body = json.loads(body)

        query_params = event.get("queryStringParameters") or {}
        EVENT_CODE = query_params.get("event_code")


        event_data = body.get("event", {})
        s3_bucket = event_data.get("bucket")
        s3_key = event_data.get("name")

        if not s3_bucket or not s3_key:
            return {"statusCode": 400, "body": json.dumps({"error": "bucket and name required"})}
        if not EVENT_CODE:
            return {"statusCode": 500, "body": json.dumps({"error": "event_code is required"})}

        # Download image
        image_path = download_s3_image(s3_bucket, s3_key)
        img = cv2.imread(image_path)
        if img is None:
            raise RuntimeError("Invalid image")

        # Load model
        model = get_model()
        faces = model.get(img)
        if not faces:
            raise RuntimeError("No faces detected in the image")

        # Connect to PostgreSQL
        conn = psycopg.connect(
            host=PG_HOST, port=5432, dbname=PG_DB, user=PG_USER, password=PG_PASSWORD, sslmode="require"
        )
        register_vector(conn)
        cur = conn.cursor()

        matches = []
        urls = []

        # Embedding search for multiple faces
        for query_face_index, face in enumerate(faces):
            embedding = preprocess_face(img, face).tolist()
            query_sql = """
                SELECT s3_key, face_index,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM face_embeddings
            WHERE event_code = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
            """
            cur.execute(query_sql, (embedding, EVENT_CODE, embedding, TOP_K))
            for rank, (image_name, face_index, similarity) in enumerate(cur.fetchall(), start=1):
                if similarity < SIMILARITY_THRESHOLD:
                    continue
                image_path = os.path.join(PHOTO_SEARCH_PATH, image_name)
                matches.append({
                    "query_face_index": query_face_index,
                    "rank": rank,
                    "image_name": image_name,
                    "face_index": face_index,
                    "similarity": float(similarity)
                })
                urls.append(image_path)

                print(image_path)

        return {"statusCode": 200, "body": json.dumps({"matches": matches, "urls": urls})}

    except Exception as e:
        print("ERROR:", str(e))
        return {"statusCode": 500, "body": json.dumps({"error": str(e)})}

    finally:
        if cur:
            cur.close()
        if conn:
            conn.close()
        if image_path and os.path.exists(image_path):
            os.remove(image_path)