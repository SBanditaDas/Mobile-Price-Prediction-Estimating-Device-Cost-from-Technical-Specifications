
---

## 📱 Mobile Phone Price Range Prediction

### Overview :
_This project builds a machine learning system to classify mobile phones into four pricing tiers — low, medium, high, and very high — based on their technical specifications.
The goal is to help manufacturers, retailers, or consumers estimate the price category of a device using its features._

---

### Dataset Description :
The dataset is sourced from `/kaggle/input/mobile-price-detail-dataset/dataset.csv` and includes detailed specs for various mobile phones.

```
Key columns:
```
- `battery_power`: Battery capacity in mAh  
- `blue`: Bluetooth support (0/1)  
- `clock_speed`: Processor speed in GHz  
- `dual_sim`: Dual SIM support (0/1)  
- `fc`, `pc`: Front and primary camera megapixels  
- `four_g`, `three_g`: 4G and 3G support (0/1)  
- `int_memory`: Internal memory in GB  
- `m_dep`: Mobile depth in cm  
- `mobile_wt`: Weight in grams  
- `n_cores`: Number of processor cores  
- `px_height`, `px_width`: Screen resolution  
- `ram`: RAM in MB  
- `sc_h`, `sc_w`: Screen height and width in cm  
- `talk_time`: Battery life in hours  
- `touch_screen`, `wifi`: Touchscreen and WiFi support (0/1)  
- `price_range`: Target label  
  - `0`: Low cost  
  - `1`: Medium cost  
  - `2`: High cost  
  - `3`: Very high cost

---

### Workflow Summary :

#### 1. **Data Loading**
```python
df = pd.read_csv('/kaggle/input/mobile-price-detail-dataset/dataset.csv')
```

#### 2. **Exploratory Analysis**
```python
df.info()
df.describe()
df['price_range'].value_counts()
```

#### 3. **Train-Test Split**
```python
X = df.drop('price_range', axis=1)
y = df['price_range']
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
```

#### 4. **Model Training**
```python
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
```

#### 5. **Evaluation**
```python
accuracy_score(y_test, model.predict(X_test))
classification_report(y_test, y_pred)
```

#### 6. **Prediction on New Mobile Specs**
```python
input_df = pd.DataFrame(np.zeros((1, len(X_train.columns))), columns=X_train.columns)
# Fill in values for a new mobile
model.predict(input_df)
```

---

### Performance Metrics :
- **Accuracy**: ~95% on test data
- **Balanced classification**: Strong performance across all price categories
- **Confusion Matrix**: Minimal misclassification between adjacent price tiers

---

### Dependencies :
```bash
numpy
pandas
scikit-learn
matplotlib
seaborn
```

---

### Author: Sushree Bandita Das 
<h3 align="left"></h3> 
<p align="left">
  <a href="https://twitter.com/S_Bandita_Das" target="blank">
    <img align="center" src="https://raw.githubusercontent.com/rahuldkjain/github-profile-readme-generator/master/src/images/icons/Social/twitter.svg" alt="S_Bandita_Das" height="30" width="40" />
  </a>
  <a href="http://www.linkedin.com/in/sushree-bandita-das-160651309" target="blank">
    <img align="center" src="https://raw.githubusercontent.com/rahuldkjain/github-profile-readme-generator/master/src/images/icons/Social/linked-in-alt.svg" alt="sushree-bandita-das-160651309" height="30" width="40" />
  </a>
  <a href="https://github.com/SBanditaDas" target="blank">
    <img align="center" src="https://raw.githubusercontent.com/rahuldkjain/github-profile-readme-generator/master/src/images/icons/Social/github.svg" alt="SBanditaDas" height="30" width="40" />
  </a>
  <a href="https://www.kaggle.com/dasbanditasushree" target="blank">
    <img align="center" src="https://raw.githubusercontent.com/rahuldkjain/github-profile-readme-generator/master/src/images/icons/Social/kaggle.svg" alt="dasbanditasushree" height="30" width="40" />
  </a>

</p>

---
