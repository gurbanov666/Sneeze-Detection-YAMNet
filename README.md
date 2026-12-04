# Sneeze Detection in Audio Using YAMNet

An audio event detection project that identifies sneeze sounds in WAV recordings using Google's pretrained YAMNet sound-event classifier.

## Project Overview

This project explores audio-based sneeze detection using a pretrained sound classification model. It processes an audio recording, extracts sneeze-class scores over time, groups consecutive positive frames into candidate events, and evaluates the detections against manually annotated ground-truth intervals.

The project focuses on event-level detection rather than treating every positive audio frame as a separate sneeze.

## Features

- Audio loading and preprocessing
- Sneeze-class score extraction using YAMNet
- Visualization of detection scores over time
- Configurable detection threshold
- Grouping adjacent positive frames into candidate events
- Frame-level and event-level evaluation
- Manual ground-truth comparison
- Inspection of detected audio segments

## Technologies

- Python
- TensorFlow
- TensorFlow Hub
- YAMNet
- Librosa
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Dataset and Test Setup

The project uses the ESC-50 dataset as its audio source.

The numerical evaluation was performed on one 48-second synthetic test recording assembled from three sneeze clips and five non-sneeze clips.

The recording contains three manually annotated sneeze events.

**Important:** This is a small demonstration dataset, not a representative benchmark of real-world sneeze detection performance.

## Evaluation Results

At the selected threshold of 0.3:

| Metric | Result |
|---|---:|
| True Positives | 2 |
| False Positives | 0 |
| False Negatives | 1 |
| Event Precision | 1.00 |
| Event Recall | 0.667 |

Two of the three annotated sneeze events were detected. One event was missed because its maximum YAMNet sneeze score was approximately 0.0195.

The results demonstrate the basic detection pipeline but are not sufficient to establish general real-world performance.

## Methodology

1. Load the pretrained YAMNet model.
2. Load and resample the audio to 16 kHz.
3. Extract the sneeze-class score for each model frame.
4. Apply a configurable score threshold.
5. Group nearby positive frames into candidate events.
6. Compare detected events with manually annotated intervals.
7. Calculate event-level precision, recall, false positives, and false negatives.

## Limitations

- Evaluation uses only one short synthetic test recording.
- Ground-truth event boundaries were manually estimated.
- The model is pretrained and was not fine-tuned specifically for sneeze detection.
- The selected threshold has not been validated on a large independent dataset.
- More recordings and diverse negative sounds are required to assess generalization.

## Reproducibility

The notebook expects the ESC-50 audio files, metadata, and the prepared test recording to be available locally.

The dataset and test recording are not embedded in the notebook. See the notebook's reproducibility section for the expected directory structure.

## Project Structure

```text
Sneeze-Detection-YAMNet/
├── README.md
└── Sneeze_Detection_YAMNet.ipynb
```

## Future Improvements

- Evaluate on a larger collection of real-world recordings.
- Improve ground-truth annotations.
- Compare different detection thresholds.
- Investigate false positives and missed events.
- Develop a reusable inference function for new audio recordings.

## Author

Raul Gurbanov
