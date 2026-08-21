\# Human Action Recognition Using YOLOv8-Pose and LSTM for Gesture-Based Subway Surfers Control



\## 📌 Overview



This project implements a \*\*human action recognition system\*\* for controlling a Subway Surfers-style game using body gestures. The system detects human body keypoints from video frames using \*\*YOLOv8-Pose\*\* and classifies sequences of body movements using an \*\*LSTM (Long Short-Term Memory)\*\* network.



The recognized gestures can be used as game controls, such as jumping, crouching, and moving left or right.



\## 🎯 Objectives



The main objectives of this project are:



\* Detect human body poses from video frames.

\* Extract relevant body keypoints using YOLOv8-Pose.

\* Process body movement sequences over time.

\* Classify human actions using an LSTM model.

\* Use recognized actions as gesture-based controls for a Subway Surfers-style game.



\## 🧠 Methodology



The system consists of two main stages:



\### 1. Pose Estimation



YOLOv8-Pose is used to detect the human body and extract body keypoints from each video frame.



The selected keypoints are converted into numerical features that represent the human pose.



\### 2. Temporal Action Recognition



The extracted keypoints from consecutive frames are arranged into sequences.



Each sequence consists of:



\* \*\*30 frames\*\*

\* \*\*12 selected keypoints\*\*

\* \*\*24 features per frame\*\*



The resulting sequence is then processed by an \*\*LSTM network\*\* to recognize the performed action.



\### 🔄 Processing Pipeline



```text

Input Video

&#x20;    ↓

YOLOv8-Pose

&#x20;    ↓

Human Detection \& Keypoint Extraction

&#x20;    ↓

Feature Preparation

&#x20;    ↓

30-Frame Sequence

&#x20;    ↓

LSTM

&#x20;    ↓

Action Classification

&#x20;    ↓

Game Control

```



\## 🎮 Recognized Actions



The system recognizes five different actions:



| Action ID | Action   |

| --------- | -------- |

| 0         | Standing |

| 1         | Jump     |

| 2         | Squat    |

| 3         | Left     |

| 4         | Right    |



These actions are intended to represent movement commands for a Subway Surfers-style game.



\## 📊 Dataset



The project uses a \*\*primary dataset\*\* collected specifically for this project.



The dataset contains video recordings of human actions performed by several participants under different backgrounds and lighting conditions.



The processed dataset uses sequences of 30 frames with 24 features per frame.



\### Number of Samples



| Action    | Samples |

| --------- | ------: |

| Standing  |      74 |

| Jump      |      73 |

| Squat     |      78 |

| Left      |      90 |

| Right     |      90 |

| \*\*Total\*\* | \*\*405\*\* |



Some videos were excluded during preprocessing because no human pose was detected.



\## 📈 Model Performance



The trained LSTM model achieved the following results on the test set:



| Metric        |     Result |

| ------------- | ---------: |

| Test Accuracy | \*\*83.95%\*\* |

| Test Loss     | \*\*0.5092\*\* |



The results indicate that the model is able to recognize the five target actions from sequences of human body keypoints.



\## 📁 Project Structure



```text

subway-controlled/

│

├── data/

│   └── primary/

│       └── ...

│

├── models/

│   └── ...

│

├── results/

│   └── ...

│

├── src/

│   └── ...

│

├── .gitignore

└── README.md

```



\### Folder Description



\* `data/` — Dataset and processed data.

\* `models/` — Trained model files.

\* `results/` — Training results, evaluation results, and visualizations.

\* `src/` — Source code for preprocessing, training, and prediction.

\* `.gitignore` — Files and folders excluded from Git tracking.

\* `README.md` — Project documentation.



\## 🛠️ Technologies



The project uses the following technologies:



\* Python

\* YOLOv8-Pose

\* LSTM

\* PyTorch

\* OpenCV

\* NumPy

\* Computer Vision

\* Deep Learning



\## ⚙️ Installation



Clone this repository:



```bash

git clone https://github.com/tides16/Human-Action-Recognition-Using-YOLOv8-Pose-and-LSTM-for-Gesture-Based-Subway-Sufers-control.git

```



Move into the project directory:



```bash

cd Human-Action-Recognition-Using-YOLOv8-Pose-and-LSTM-for-Gesture-Based-Subway-Sufers-control

```



Create a virtual environment:



```bash

python -m venv .venv

```



Activate the virtual environment on Windows:



```bash

.venv\\Scripts\\activate

```



Install the required dependencies:



```bash

pip install -r requirements.txt

```



\## ▶️ Running the Project



The project workflow generally consists of:



1\. Preparing the dataset.

2\. Extracting human pose keypoints using YOLOv8-Pose.

3\. Creating fixed-length frame sequences.

4\. Training the LSTM model.

5\. Evaluating the trained model.

6\. Performing action recognition using new video input.

7\. Connecting recognized actions to game controls.



The corresponding scripts are available in the `src/` directory.



\## 🔬 Experimental Setup



The experiment uses YOLOv8-Pose for spatial pose extraction and LSTM for temporal action classification.



YOLOv8-Pose focuses on identifying the spatial configuration of the human body in individual frames, while LSTM learns movement patterns across consecutive frames.



This combination allows the system to distinguish actions based not only on a single body posture but also on how the posture changes over time.



\## 🚀 Future Development



Possible improvements for future development include:



\* Increasing the size and diversity of the dataset.

\* Adding more participants and recording environments.

\* Improving recognition accuracy for similar actions.

\* Applying data augmentation techniques.

\* Optimizing real-time inference performance.

\* Integrating the action recognition model directly with the Subway Surfers-style game.

\* Adding additional gestures and game controls.



\## 👥 Project



\*\*Human Action Recognition Using YOLOv8-Pose and LSTM for Gesture-Based Subway Surfers Control\*\*



This project was developed as part of a \*\*Computer Vision / Artificial Intelligence project\*\*.



\---



