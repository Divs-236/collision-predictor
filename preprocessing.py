"""Standalone script: run it as `python preprocessing.py` from the project folder. Never import it (the guard below makes
importing harmless; it used to run the whole job on import)."""
from pathlib import Path
import pandas as pd
import numpy as np
import subprocess


def main():
    CSV_dir = Path("Training/train.csv")
    videos_dir = Path("Training/train/")
    preprocess_dir = Path("Train_preprocess/")

    preprocess_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_dir, dtype={"id": str})
    processed_data = []

    np.random.seed(42)

    for file_path in videos_dir.iterdir():

        if file_path.is_file():

            vid_id = file_path.stem

            # Retrieve corresponding CSV row
            row = df.loc[df["id"] == vid_id]

            if row.empty:
                print(f"Skipping {vid_id}: No CSV entry")
                continue

            row = row.iloc[0]

            target = row["target"]

            # Get video duration
            result = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    str(file_path)
                ],
                capture_output=True,
                text=True,
                check=True
            )

            duration = float(result.stdout.strip())

            if duration < 10:
                print(f"Skipping {vid_id}: Video shorter than 10 seconds")
                continue

            if target == 1:

                alert = row["time_of_alert"]
                event = row["time_of_event"]

                earliest_start = max(0, alert - 4)

                latest_start = min(
                    alert - 3,
                    event,
                    duration - 10
                )

                if earliest_start > latest_start:
                    print(f"Skipping {vid_id}: Cannot satisfy constraints")
                    continue

                start = np.random.uniform(earliest_start, latest_start)

            else:
                start = np.random.uniform(0, duration - 10)

            output_path = preprocess_dir / f"{vid_id}{file_path.suffix}"

            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-ss", str(start),
                    "-i", str(file_path),
                    "-t", "10",
                    "-c:v", "libx264",
                    "-c:a", "aac",
                    str(output_path)
                ],
                check=True
            )

            processed_data.append({
            "id": vid_id,
            "time_of_event": row["time_of_event"] - start if target == 1 else np.nan,
            "time_of_alert": row["time_of_alert"] - start if target == 1 else np.nan,
            "target": target
            })

            print(f"Processed {vid_id}: {start:.2f}s - {start + 10:.2f}s")

    preprocess_df = pd.DataFrame(
        processed_data,
        columns=["id", "time_of_event", "time_of_alert", "target"]
    )

    preprocess_df.to_csv(preprocess_dir / "train.csv", index=False)


if __name__ == "__main__":
    main()
