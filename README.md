# 🎬 Movie Recommendation System

A production-ready **Movie Recommendation System** built with **Python**, **Machine Learning**, and **Streamlit**. The application recommends movies using multiple recommendation techniques, including **Content-Based Filtering**, **Collaborative Filtering**, and **Matrix Factorization (SVD)**.

This project is designed as a portfolio-quality AI/ML application and demonstrates the complete machine learning workflow from data preprocessing to deployment.

---

# 🚀 Features

- 🎯 Content-Based Movie Recommendation
- 👥 User-Based Collaborative Filtering
- 🎥 Item-Based Collaborative Filtering
- 🤖 Matrix Factorization using Surprise SVD
- 📊 Exploratory Data Analysis (EDA)
- 📈 Model Evaluation Metrics
- 🎬 Interactive Streamlit Web Application
- 🔍 Movie Search
- ⭐ Favorite Movies
- 🕒 Recommendation History
- 🌍 Live Trending Movies using TMDb API
- 🎨 Modern Dark UI

---

# 🧠 Machine Learning Techniques

## Content-Based Filtering

Recommends movies based on movie metadata such as:

- Genres
- Movie Titles
- User Tags

Uses:

- TF-IDF Vectorizer
- Cosine Similarity

---

## Collaborative Filtering

Uses MovieLens user ratings to recommend movies.

Implemented methods:

- User-Based Collaborative Filtering
- Item-Based Collaborative Filtering

---

## Matrix Factorization

Uses **Surprise SVD** to learn hidden relationships between users and movies for more accurate recommendations.

---

# 📂 Project Structure

```text
Movie-Recommendation-System/
│
├── data/
│   ├── ml-latest-small/
│   └── processed_data/
│
├── models/
│   ├── content_based_model.pkl
│   ├── collaborative_models.pkl
│   ├── content_similarity_matrix.pkl
│   └── movies_metadata.pkl
│
├── images/
│
├── notebooks/
│
├── src/
│   ├── preprocessing.py
│   ├── content_based.py
│   ├── collaborative.py
│   ├── evaluation.py
│   ├── visualization.py
│   ├── trending.py
│   └── utils.py
│
├── app.py
├── train.py
├── download_dataset.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

# 📦 Technologies Used

- Python 3.12
- Pandas
- NumPy
- Scikit-Learn
- Scikit-Surprise
- Streamlit
- Matplotlib
- Requests

---

# 📥 Installation

Clone the repository

```bash
git clone https://github.com/Dish-103/Movie-Recommendation-System.git
```

Move into the project folder

```bash
cd Movie-Recommendation-System
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate it

### Windows

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# 📊 Dataset

This project uses the **MovieLens Latest Small** dataset.

Run:

```bash
python download_dataset.py
```

The dataset includes:

- movies.csv
- ratings.csv
- tags.csv

---

# ▶️ Train the Models

```bash
python train.py
```

To skip evaluation:

```bash
python train.py --skip-evaluation
```

---

# 🌐 Run the Application

```bash
streamlit run app.py
```

The application will open automatically in your browser.

---

# 📈 Evaluation Metrics

The project evaluates recommendation quality using:

- Precision@K
- Recall@K
- MAP@K
- RMSE

---

# 🎥 Live Trending Movies

The application supports live movie discovery using the **TMDb API**.

Features include:

- Hollywood Movies
- Bollywood Movies
- Worldwide Trending
- Popular Movies
- Top Rated Movies
- Genre Filtering
- Release Year Filtering

To use this feature, create a free TMDb API key and configure it in:

```text
.streamlit/secrets.toml
```

or set:

```powershell
$env:TMDB_API_KEY="YOUR_API_KEY"
```

---

# 📸 Screenshots

Add screenshots here after running the project.

Example:

- Dashboard
- Recommendation Page
- Trending Movies
- Favorites
- Data Visualizations

---

# 🔮 Future Improvements

- Movie Posters
- Movie Trailers
- User Authentication
- Database Integration
- Hybrid Recommendation Engine
- FastAPI Backend
- Docker Support
- CI/CD Deployment
- Cloud Deployment (Render, Streamlit Cloud, Railway)

---
# 👩‍💻 Author

**Aswini R I**

GitHub: [Aswini-ox](https://github.com/Aswini-ox)

Project: [ScikitLearn-Regression-Movie-Recommendation-App](https://github.com/Aswini-ox/ScikitLearn-Regression-Movie-Recommendation-App)

---

# 📄 License

This project is released under the **MIT License**.

MovieLens data is distributed under the GroupLens dataset license.
