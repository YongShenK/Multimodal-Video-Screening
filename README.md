# Video Screening for Windows

Screen a short video before publishing it. The app checks frames, speech and on-screen text locally, then shows where to start reviewing. You can replay flagged moments, inspect the evidence and export a JSON report.

## Quick start

1. Extract the full **Code & Software** ZIP on 64-bit Windows. Keep `Showcase` and `Source Code` beside `Video Screening.exe`.
2. Open `Video Screening.exe`. The first launch needs about 2.64 GB of additional disk space. The app runs offline without a separate Python installation.
3. Choose a video, keep **General audience** and **Picture, speech and text** selected, then click **Screen video**.

## Try the demo

The release includes five clips from the [TikHarm test set](https://www.kaggle.com/datasets/anhoangvo/tikharm-dataset). Two show the difference between a timed alert and a whole-video finding.

| Clip | Expected result |
| --- | --- |
| `04-outdoor-effects.mp4` | A visual alert spans 0.0–5.8 seconds. |
| `05-road-scene.mp4` | The app recommends reviewing the entire video without selecting a timestamp. |

## Review limits

The speech and text classifier supports English. **Under 16** requests closer review and does not assign an age rating. Check the surrounding context before deciding whether to publish.

To run the editable Python version, open `Source Code/Run from source.cmd`. The [source guide](Source%20Code/README.md) explains the project files and setup.
