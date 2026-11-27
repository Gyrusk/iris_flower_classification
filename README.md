<div align="center">

# 🪻 Iris Flower Classifier

### Four measurements in, one species out.

A clean, purple-themed **Streamlit** app that predicts the iris species (*setosa*, *versicolor* or *virginica*) from sepal and petal measurements, using a **Random Forest** trained on the classic Iris dataset.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

</div>

---

## ✨ Highlights

- **Exploration notebook:** `iris.ipynb` compares models and visualises the data
- **Random Forest** (100 trees), which scored perfectly in the notebook's evaluation
- **Instant predictions** in a minimal, custom-styled UI

## 🚀 Run it

```bash
pip install -r requirements.txt
python train_model.py     # writes model.pkl
streamlit run app.py
```

## 📁 Files

| File | Purpose |
|---|---|
| `iris.ipynb` | Data exploration and model comparison |
| `train_model.py` | Trains the Random Forest and saves `model.pkl` |
| `app.py` | Streamlit prediction app |