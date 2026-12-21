# Video Screening source code

## Run the program

Extract the full showcase ZIP on a 64-bit Windows PC. Keep `Source Code` and `Showcase` beside `Video Screening.exe`. Double-click the EXE for a normal demonstration.

To run the editable Python files, double-click **Run from source.cmd**. It runs the EXE's setup check, then opens `app/app.py` with the included CPU interpreter, models and reference data. The first launch needs about 2.64 GB of free space for the local cache. No separate Python installation is needed. Restart the source version after making edits. The packaged EXE continues to run its original code.

Select **General audience** and **Picture, speech and text**. Choose `04-outdoor-effects.mp4` for a timed alert or `05-road-scene.mp4` for a whole-video finding. The five demonstration clips come from the existing test set. The independent evaluation tool excludes them.

## Find the implementation

| File under app | What it does |
| --- | --- |
| app.py and ui_*.py | Desktop controls, playback, result views and labelled video testing |
| screening_pipeline.py | Combines pictures, speech, captions and fighting cues into a report |
| model.py and video_head.py | Samples frames and blends selected frames with a whole-video classifier, shown in Figure 3.2 |
| text_branch.py | Transcribes speech, reads captions and checks supported English passages |
| violence_cue.py and calibrate_violence.py | Calculate the fight margin and select the threshold in Figure 3.3 |
| audience.py and review_policy.py | Apply the earlier and revised review rules in Figure 3.4 |
| train.py and train_video_head.py | Train the frame and whole-video classifiers |
| evaluate_uploads.py and external_eval.py | Check overlap and score independently labelled clips |

The source launcher supplies a path to the packaged reference data for the upload test. The source copy of `ui_upload_test.py` passes this location to the evaluator. The inference code and learned parameters are unchanged.

## Scope

The `packaging` directory contains the Windows launcher, build scripts and pinned runtime packages. The editable application reuses the supplied EXE. Training and calibration scripts are included for inspection. Repeating those experiments requires the original datasets, prepared features and development dependencies. No training media, individual benchmark predictions, private paths or development environment are included in the source folder.
