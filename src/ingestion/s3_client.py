"""S3 client for ingesting session recordings from cloud storage."""

import json
import boto3
from botocore.exceptions import ClientError


class S3SessionClient:
    """Wraps boto3 S3 operations for session data upload, download, and listing."""

    def __init__(self, bucket_name: str, region: str = "us-east-1"):
        self.bucket_name = bucket_name
        self.region = region
        self.client = boto3.client("s3", region_name=region)

    def ensure_bucket(self) -> None:
        """Create the bucket if it does not already exist."""
        try:
            self.client.head_bucket(Bucket=self.bucket_name)
        except ClientError as e:
            error_code = e.response["Error"]["Code"]
            if error_code in ("404", "NoSuchBucket"):
                if self.region == "us-east-1":
                    self.client.create_bucket(Bucket=self.bucket_name)
                else:
                    self.client.create_bucket(
                        Bucket=self.bucket_name,
                        CreateBucketConfiguration={"LocationConstraint": self.region},
                    )
            else:
                raise

    def upload_sessions(self, sessions: list, key: str) -> str:
        """Serialize and upload a list of session dicts to S3. Returns the object key."""
        body = json.dumps(sessions, indent=2, default=str).encode("utf-8")
        self.client.put_object(
            Bucket=self.bucket_name,
            Key=key,
            Body=body,
            ContentType="application/json",
        )
        return key

    def download_sessions(self, key: str) -> list:
        """Download and deserialize session data from S3."""
        response = self.client.get_object(Bucket=self.bucket_name, Key=key)
        return json.loads(response["Body"].read().decode("utf-8"))

    def list_session_keys(self, prefix: str = "sessions/") -> list:
        """Return all object keys under the given prefix."""
        paginator = self.client.get_paginator("list_objects_v2")
        keys = []
        for page in paginator.paginate(Bucket=self.bucket_name, Prefix=prefix):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])
        return keys

    def delete_object(self, key: str) -> None:
        """Delete a single object from S3."""
        self.client.delete_object(Bucket=self.bucket_name, Key=key)

    def get_object_metadata(self, key: str) -> dict:
        """Return S3 object metadata (ContentLength, LastModified, ContentType)."""
        response = self.client.head_object(Bucket=self.bucket_name, Key=key)
        return {
            "content_length": response["ContentLength"],
            "last_modified": response["LastModified"],
            "content_type": response.get("ContentType", ""),
        }
