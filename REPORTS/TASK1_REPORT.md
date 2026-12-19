# Task 1: Environment Setup and Dataset Exploration

## 1. Project Title
Personalized TED Talks Recommendation System Using Machine Learning

## 2. Objective
The objective of this task is to set up the Python development environment, install the required libraries, obtain the TED Talks dataset, and perform initial data exploration.

## 3. Development Environment
- Programming language: Python
- IDE: Visual Studio Code
- Notebook environment: Jupyter Notebook
- Libraries: Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

## 4. Dataset Description
The project uses a TED Talks dataset containing information about talks, speakers, topics, descriptions, and transcripts. The dataset file is stored in the `data/raw/` directory.

## 5. Dataset Statistics
- Total records: 4,005
- Total columns: 19
- Duplicate rows: 0
- Unique talk IDs: 4,005
- Duplicate talk IDs: 0
- Unique URLs: 4,005
- Duplicate URLs: 0

## 6. Missing Value Analysis
The `occupations`, `about_speakers`, `comments`, and `all_speakers` columns contain missing values. One record has a missing `recorded_date`. The `talk_id`, `title`, `speaker_1`, `views`, `topics`, `description`, and `transcript` columns have no missing values in the initial inspection.

## 7. Recommendation-Relevant Features
The `title`, `topics`, `description`, and `transcript` columns can help identify talks with similar content. Speaker information and view counts may provide additional context.

## 8. Conclusion
The dataset contains 4,005 TED Talks and has no duplicate rows, duplicate talk IDs, or duplicate URLs. The availability of titles, topics, descriptions, and transcripts makes it suitable for developing an initial content-based recommendation system. Further checks will verify that transcripts are not empty, and preprocessing will be performed in a later task.