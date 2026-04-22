import os
import json
import boto3
import psycopg2
import numpy as np
import cv2
import re
from urllib.parse import unquote_plus
from dotenv import load_dotenv
from insightface.app import FaceAnalysis



# Load env
load_dotenv()

# --- CONFIG ---
S3_BUCKET = os.getenv("S3_BUCKET")
SQS_QUEUE_URL = os.getenv("SQS_QUEUE_URL")
AWS_REGION = os.getenv("AWS_REGION")




DB_CONFIG = {
    "host": os.getenv("PG_HOST"),
    "database": os.getenv("PG_DB"),
    "user": os.getenv("PG_USER"),
    "password": os.getenv("PG_PASSWORD"),
    "port": os.getenv("DB_PORT"),
    
}
print(DB_CONFIG)
sqs = boto3.client(
    "sqs",
    region_name=AWS_REGION,
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
)

s3 = boto3.client(
    "s3",
    region_name=AWS_REGION,
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
)

# --- INIT MODEL ---
app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=-1)  # CPU


# ---------------- UTIL ---------------- #

def get_connection():
    return psycopg2.connect(**DB_CONFIG)


def is_image_file(key):
    return key.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))



def extract_event_code(s3_key):
    parts = s3_key.split("/")

    if len(parts) < 2:
        raise ValueError("Invalid S3 key format")

    match = re.match(r"photosearch-m-(.+)", parts[1])

    if not match:
        raise ValueError(f"Invalid event format: {parts[1]}")

    return match.group(1)


def download_image(s3_key):
    obj = s3.get_object(Bucket=S3_BUCKET, Key=s3_key)
    img_bytes = obj['Body'].read()
    np_arr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)



def process_image(message):
    conn = get_connection()
    conn.autocommit = True
    cur = conn.cursor()

    try:
        body = json.loads(message['Body'])
        records = body.get("Records", [])

        for record in records:
            s3_info = record.get("s3", {})
            bucket = s3_info.get("bucket", {}).get("name")
            s3_key = s3_info.get("object", {}).get("key")

            if not bucket or not s3_key:
                print("[SKIP] Invalid record")
                continue

            s3_key = unquote_plus(s3_key)

            # ❌ skip non-images
            if not is_image_file(s3_key):
                print(f"[SKIP NON-IMAGE] {s3_key}")
                raise ValueError("Not an image file")

            print(f"[PROCESSING] {s3_key}")

            event_code = extract_event_code(s3_key)

            image = download_image(s3_key)
            faces = app.get(image)

            if not faces:
                print(f"[NO FACES] {s3_key}")
                continue

            #  batch insert per image
            values = []

            for idx, face in enumerate(faces):
                embedding = face.embedding
                embedding = embedding / np.linalg.norm(embedding)

                vector = "[" + ",".join(map(str, embedding.tolist())) + "]"

                values.append((
                    event_code,
                    s3_key,
                    idx,
                    vector
                ))

            cur.executemany("""
                INSERT INTO face_embeddings (event_code, s3_key, face_index, embedding)
                VALUES (%s, %s, %s, %s)
            """, values)

            print(f"[DONE] {s3_key} | faces: {len(faces)}")

        cur.close()
        conn.close()

    except Exception as e:
        conn.close()
        raise e



def main():
    print("Worker started...")

    while True:
        response = sqs.receive_message(
            QueueUrl=SQS_QUEUE_URL,
            MaxNumberOfMessages=5,
            WaitTimeSeconds=10
        )

        messages = response.get("Messages", [])

        for msg in messages:
            try:
                process_image(msg)

                # ✅ delete only on success
                sqs.delete_message(
                    QueueUrl=SQS_QUEUE_URL,
                    ReceiptHandle=msg["ReceiptHandle"]
                )

                print("[DELETED] success")

            except ValueError as e:
                # ❌ bad input → delete
                print("[SKIP & DELETE]", e)

                sqs.delete_message(
                    QueueUrl=SQS_QUEUE_URL,
                    ReceiptHandle=msg["ReceiptHandle"]
                )

            except Exception as e:
                # ❌ retry (don't delete)
                print("[ERROR RETRY]", e)


if __name__ == "__main__":
    main()
