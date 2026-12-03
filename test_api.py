
# import os
# # import requests

# api_key = os.environ.get("YOUTUBE_API_KEY")

# if not api_key:
#     print("API key not found!")
#     exit()

# url = "https://www.googleapis.com/youtube/v3/videos"

# params = {
#     "part": "snippet",
#     "id": "jNQXAC9IVRw",
#     "key": api_key
# }

# # response = requests.get(url, params=params, timeout=15)

# # print("Status:", response.status_code)

# if response.status_code == 200:
#     print("YouTube API connection successful!")
# else:
#     print(response.json())
