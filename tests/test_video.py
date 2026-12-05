import json
from pathlib import Path
from cv_core.video_sampler import extract_best_frames

def main():
    video_dir = Path("data/sample_videos")
    videos = list(video_dir.glob("*.mp4")) + list(video_dir.glob("*.mov"))
    if not videos:
        print("data/sample_videos klasöründe hiç video bulunamadı.")
        return

    target_video = str(videos[0])
    print(f"İşlenen video: {target_video}")
    res = extract_best_frames(video_path=target_video)
    print(json.dumps(res, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
