import json
from cv_core.quality_gate import validate_photo_set

def main():
    res = validate_photo_set(
        front_path="data/sample_images/on.jpg",
        right_45_path="data/sample_images/sag.jpg",
        left_45_path="data/sample_images/sol.jpg",
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
