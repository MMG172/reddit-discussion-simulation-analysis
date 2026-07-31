import requests
import pandas as pd
import time

def extract_comments(comment_list, subreddit, post_id):
    results = []
    
    for c in comment_list:
        if c["kind"] != "t1":
            continue
        
        data = c["data"]
        comment_id = data.get("id")
        author = data.get("author")
        text = data.get("body", "")
        
        if not comment_id or comment_id in seen_comments:
            continue
        
        if text in ["[deleted]", "[removed]"]:
            continue
        
        if author in [None, "[deleted]"]:
            continue
        
        if "i am a bot" in text.lower() or "automatically" in text.lower():
            continue
        
        seen_comments.add(comment_id)

        results.append({
            "comment_id": comment_id,
            "author": author,
            "comment": text,
            "score": data.get("score", 0),
            "timestamp": data.get("created_utc", 0),
            "parent_id": data.get("parent_id", None),
            "post_id": post_id,
            "subreddit": subreddit
        })
        
        replies = data.get("replies")
        if isinstance(replies, dict):
            results.extend(extract_comments(replies["data"]["children"], subreddit, post_id))
    
    return results

headers = {
    "User-Agent": "met_gala_project"
}
seen_posts = set()
seen_comments = set()
subreddits = ["fashion", "popculture", "entertainment"]
queries = ["Met Gala 2025", "met gala 2025", "celebrity met gala 2025", "Met Gala fashion 2025"]

rows = []

for subreddit in subreddits:
    for query in queries:
        print(f"Collecting from r/{subreddit} | Query: {query}")
    
        url = f"https://www.reddit.com/r/{subreddit}/search.json"
    
        params = {
        "q": query,
        "limit": 50,
        "sort": "new",
        "restrict_sr": 1}
    
    
        res = requests.get(url, headers=headers, params=params)
        time.sleep(1)
        
        if res.status_code != 200:
            print("Failed request")
            continue
        
        data = res.json()
        posts = data["data"]["children"]
        for post in posts:
            post_data = post["data"]
            post_id = post_data["id"]
            if post_id in seen_posts:
                continue
            
            seen_posts.add(post_id)
            post_text = post_data.get("title", "")
            selftext = post_data.get("selftext", "")
            full_post_text = (post_text + " " + selftext).strip()
            rows.append({
    "type": "post",
    "subreddit": subreddit,
    "post_id": post_id,
    "comment_id": None,
    "author": post_data.get("author"),
    "text": full_post_text,
    "score": post_data.get("score", 0),
    "timestamp": post_data.get("created_utc", 0),
    "parent_id": None
})
            comments_url = f"https://www.reddit.com/comments/{post_id}.json"
            comments_res = requests.get(comments_url, headers=headers)
            time.sleep(1)
        
            if comments_res.status_code != 200:
                continue
           
        
            comments_data = comments_res.json()
        
            if len(comments_data) < 2:
                continue
            
        
            all_comments = extract_comments(comments_data[1]["data"]["children"], subreddit, post_id)

            for comment_data in all_comments:
                rows.append({
        "type": "comment",
        "subreddit": comment_data["subreddit"],
        "post_id": comment_data["post_id"],
        "comment_id": comment_data["comment_id"],
        "author": comment_data["author"],
        "text": comment_data["comment"],
        "score": comment_data["score"],
        "timestamp": comment_data["timestamp"],
        "parent_id": comment_data["parent_id"]
    })
                
df = pd.DataFrame(rows)

df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
df.to_csv("met_gala_reddit_raw.csv", index=False)

print("Done. Rows collected:", len(df))

print(df.shape)
print(df.head())
print(df["type"].value_counts())
print(df["timestamp"].min(), df["timestamp"].max())
print(df[["author", "comment_id", "post_id", "parent_id"]].head(10))
