"""Collect PUBLIC top-level YouTube comments for one video using the YouTube Data API."""
import argparse
import csv
import os
from pathlib import Path
import requests

API_URL = "https://www.googleapis.com/youtube/v3/commentThreads"

def collect(video_id: str, max_comments: int, api_key: str):
    rows, token = [], None
    while len(rows) < max_comments:
        params = {
            "part": "snippet", "videoId": video_id, "key": api_key,
            "maxResults": min(100, max_comments - len(rows)),
            "order": "time", "textFormat": "plainText"
        }
        if token:
            params["pageToken"] = token
        response = requests.get(API_URL, params=params, timeout=30)
        if not response.ok:
            try:
                msg = response.json().get("error", {}).get("message", response.text)
            except ValueError:
                msg = response.text
            raise RuntimeError(f"YouTube API error ({response.status_code}): {msg}")
        result = response.json()
        for item in result.get("items", []):
            top = item["snippet"]["topLevelComment"]
            snip = top["snippet"]
            rows.append({
                "video_id": video_id,
                "comment_id": top["id"],
                "comment_text": snip.get("textDisplay", ""),
                "published_at": snip.get("publishedAt", ""),
                "likes": snip.get("likeCount", 0),
                "sentiment": "",  # leave blank: these are UNLABELED data
            })
        token = result.get("nextPageToken")
        if not token or not result.get("items"):
            break
    return rows


def main():
    parser = argparse.ArgumentParser(description="Export public top-level YouTube comments to CSV")
    parser.add_argument("--video-id", required=True, help="ID from youtube.com/watch?v=VIDEO_ID")
    parser.add_argument("--max-comments", type=int, default=200)
    parser.add_argument("--output", default="data/eddsworld_comments.csv")
    args = parser.parse_args()
    if args.max_comments < 1:
        parser.error("--max-comments must be at least 1")
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        parser.error("Set the YOUTUBE_API_KEY environment variable first (see README).")
    rows = collect(args.video_id, args.max_comments, api_key)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["video_id", "comment_id", "comment_text", "published_at", "likes", "sentiment"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} public top-level comments to {out}")
    print("These comments are NOT labeled. Review a sample manually before using predictions.")

if __name__ == "__main__":
    main()
