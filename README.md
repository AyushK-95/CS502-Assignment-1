# Assignment-1: Logistic Regression

## 📌 Objective
The goal of this assignment is to implement **Logistic Regression** without using built-in machine learning libraries (like `sklearn.linear_model`). Instead, we implement the algorithm from scratch using **NumPy**, and evaluate it on a real-world dataset.

---

## 📊 Dataset
We used the **Breast Cancer Wisconsin dataset**, which is available in `scikit-learn`.  
- **Features**: 30 real-valued features describing tumor characteristics  
- **Target**: Binary classification  
  - `0` → Malignant  
  - `1` → Benign  

---

## ⚙️ Algorithm
We implemented **Logistic Regression** with:
- Sigmoid activation function  
- Binary cross-entropy loss function  
- Gradient Descent optimization  


---

## 🖥️ Implementation
Code is implemented in **Python** using:
- `numpy` (matrix operations)  
- `pandas` (data handling)  
- `matplotlib` & `seaborn` (visualization)  
- `sklearn.datasets` (for loading dataset)  

Main file: `logistic_regression.py`

---

## 📈 Results
- **Accuracy**: ~98% on test data  
- **Classification Report**: High precision and recall for both classes  
- **Confusion Matrix**: Most predictions correct (diagonal dominance)  

---

## 🚀 How to Run
1. Clone this repository:
   ```bash
   git clone https://github.com/AyushK-95/CS502-Assignment-1.git

2. Install dependencies:
    ```bash
   pip install -r requirements.txt
3. Run the code:
    ```bash
    python logistic_regression.py


