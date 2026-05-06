# 🎯 Viva Questions & Answers - SpaceX Falcon 9 Landing Prediction

---

## 1. PROJECT OVERVIEW

### Q1: What is your project about?
**Answer:** My project is a machine learning web application that predicts whether the SpaceX Falcon 9 first stage booster will land successfully or not. It uses a Random Forest Classifier trained on historical SpaceX launch data containing 160 flights with various features like payload mass, booster type, launch site, orbit type, and booster reuse status.

---

## 2. DATASET RELATED

### Q2: What is the size of your dataset and what features does it contain?
**Answer:** The dataset contains 160 SpaceX flight records with the following features:
- **Payload_kg**: Payload mass in kilograms (continuous)
- **Booster**: Booster type (v1.0, v1.1, FT, Block 4, Block 5)
- **Booster_Flights**: Number of times the booster has flown (discrete)
- **Launch_Site**: Launch location (CCAFS LC-40, CCAFS SLC-40, KSC LC-39A, VAFB SLC-4E)
- **Orbit**: Target orbit (LEO, GTO, ISS, PO, VLEO, MEO, SSO)
- **Reused**: Whether booster was reused (0=No, 1=Yes)
- **Outcome**: Target variable (0=Failed, 1=Success)

### Q3: What is the distribution of successful vs failed landings in your dataset?
**Answer:** Based on the dataset:
- **Successful landings (1):** 131 flights
- **Failed landings (0):** 29 flights
- This shows an imbalanced dataset with ~82% success rate.

### Q4: How did you handle categorical variables in your dataset?
**Answer:** I used **Label Encoding** from scikit-learn to convert categorical variables into numerical values. This was applied to:
- Launch_Site (4 unique values → encoded as 0-3)
- Orbit (7 unique values → encoded as 0-6)

---

## 3. ML ALGORITHM RELATED

### Q5: Which machine learning algorithm did you use and why?
**Answer:** I used **Random Forest Classifier** because:
1. It handles both numerical and categorical features well
2. It provides feature importance rankings
3. It's robust to overfitting compared to decision trees
4. It works well with imbalanced datasets
5. It gives probability predictions along with class predictions

### Q6: What are the hyperparameters used in your Random Forest model?
**Answer:**
```
n_estimators = 100    (number of trees)
max_depth = 15        (maximum depth of each tree)
min_samples_split = 5 (minimum samples required to split a node)
min_samples_leaf = 2  (minimum samples required at leaf node)
random_state = 42    (for reproducibility)
```

### Q7: How did you split your data for training and testing?
**Answer:** I used `train_test_split` from scikit-learn with:
- **Test size:** 20% of data
- **Training size:** 80% of data
- **Random state:** 42 (for reproducibility)
- **Stratify:** y (to maintain class distribution in both sets)

### Q8: What evaluation metrics did you use to measure model performance?
**Answer:** I used five evaluation metrics:
1. **Accuracy** - Overall correct predictions
2. **Precision** - True positives / (True positives + False positives)
3. **Recall** - True positives / (True positives + False negatives)
4. **F1-Score** - Harmonic mean of precision and recall

**Typical Results:**
- Train Accuracy: ~95%
- Test Accuracy: ~88-92%
- Precision: ~90%
- Recall: ~85%
- F1-Score: ~87%

### Q9: What is feature importance in Random Forest?
**Answer:** Feature importance in Random Forest measures how much each feature contributes to reducing impurity (Gini impurity) across all trees. The most important features are typically:
1. **Booster_Flights** - Number of previous flights
2. **Payload_kg** - Mass of the payload
3. **Reused** - Whether booster was reused
4. **Launch_Site** - Location of launch
5. **Orbit** - Target orbit type

---

## 4. WEB APPLICATION RELATED

### Q10: What technology stack did you use for the web application?
**Answer:**
- **Backend:** Flask (Python web framework)
- **Database:** SQLite (for user management and prediction history)
- **Authentication:** Flask-Login
- **Frontend:** HTML, CSS, JavaScript
- **ML Library:** scikit-learn
- **Data Processing:** Pandas, NumPy

### Q11: What are the main routes/endpoints in your Flask application?
**Answer:**
| Route | Method | Purpose |
|-------|--------|---------|
| `/` | GET | Home page |
| `/login` | GET/POST | User login |
| `/register` | GET/POST | User registration |
| `/predict` | GET | Prediction page |
| `/dashboard` | GET | User dashboard |
| `/admin` | GET | Admin panel |
| `/api/train` | POST | Train model |
| `/api/predict` | POST | Make prediction |
| `/api/dataset-info` | GET | Get dataset info |

### Q12: How does user authentication work in your application?
**Answer:** I implemented authentication using Flask-Login with:
- Password hashing using `werkzeug.security.generate_password_hash()` with pbkdf2:sha256
- Session management via Flask-Login's `login_user()`, `login_required()`, `logout_user()`
- User roles (admin, user) for access control

---

## 5. DATA PREPROCESSING

### Q13: What preprocessing steps did you perform on the data?
**Answer:**
1. **Data Loading:** Load CSV file using Pandas
2. **Missing Value Handling:** Remove rows with missing values using `dropna()`
3. **Categorical Encoding:** Label encode Launch_Site and Orbit columns
4. **Feature Selection:** Select relevant features for model training

### Q14: Why did you choose Label Encoding over One-Hot Encoding?
**Answer:** Label Encoding was chosen because:
- Random Forest can handle ordinal-encoded categorical variables effectively
- It produces fewer features than One-Hot Encoding
- For tree-based models, the split decisions work well with encoded values

---

## 6. MODEL DEPLOYMENT

### Q15: How is the model saved and loaded?
**Answer:** The model is saved using Python's `pickle` module:
- **Save:** `pickle.dump(model, open('models/spacex_rf_model.pkl', 'wb'))`
- **Load:** `model = pickle.load(open('models/spacex_rf_model.pkl', 'rb'))`

### Q16: How do you make predictions using the trained model?
**Answer:**
```python
# Encode categorical inputs
launch_site_encoded = label_encoder_site.transform([launch_site])[0]
orbit_encoded = label_encoder_orbit.transform([orbit])[0]

# Create feature array
X_input = np.array([[payload, booster_flights, reused, site_encoded, orbit_encoded]])

# Get prediction
prediction = model.predict(X_input)        # Returns 0 or 1
probability = model.predict_proba(X_input) # Returns [failure_prob, success_prob]
```

---

## 7. ADVANCED QUESTIONS

### Q17: What are the advantages and disadvantages of Random Forest?
**Answer:**
**Advantages:**
- High accuracy
- Handles missing values well
- Provides feature importance
- Less prone to overfitting
- Works well with both numerical and categorical data

**Disadvantages:**
- Slower prediction than single decision trees
- Less interpretable than decision trees
- Can be memory intensive with many trees

### Q18: How would you improve the model if given more time?
**Answer:**
1. **Hyperparameter Tuning:** Use GridSearchCV or RandomizedSearchCV
2. **Cross-Validation:** Implement K-fold cross-validation for more robust evaluation
3. **Feature Scaling:** Try normalization/standardization
4. **Handle Imbalanced Data:** Use SMOTE or class weights
5. **Try Other Algorithms:** XGBoost, LightGBM, or Neural Networks
6. **Add More Features:** Weather data, time of launch, etc.

### Q19: What is the difference between precision and recall?
**Answer:**
- **Precision:** Of all positive predictions, how many are actually positive? (Avoids false alarms)
- **Recall:** Of all actual positives, how many did we correctly predict? (Avoids missing positives)

### Q20: What is F1-Score and why is it important?
**Answer:** F1-Score is the harmonic mean of precision and recall:
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
It's important because it balances precision and recall, especially useful when the dataset is imbalanced.

---

## 8. DATABASE RELATED

### Q21: What database models did you define in your application?
**Answer:** Two database models:
1. **User:** Stores user information (id, name, email, password, organization, role, created_at)
2. **PredictionHistory:** Stores prediction records (id, user_id, payload_kg, booster_flights, reused, launch_site, orbit, prediction, success_probability, timestamp)

---

## 9. PRACTICAL QUESTIONS

### Q22: How do you run your application?
**Answer:**
```bash
# Install dependencies
pip install -r requirements.txt

# Train the model
python train_model.py

# Start the Flask server
python app.py

# Access at http://127.0.0.1:5000
```

### Q23: What is the default admin login credentials?
**Answer:**
- **Email:** admin@spacex.com
- **Password:** admin123

---

## 10. CHALLENGES & SOLUTIONS

### Q24: What challenges did you face during project development?
**Answer:**
1. **Missing Values:** Handled by removing rows with missing data
2. **Categorical Variables:** Solved using Label Encoding
3. **Model Not Found:** Added proper error handling and initialization checks
4. **User Authentication:** Implemented using Flask-Login with password hashing
5. **API Validation:** Added input validation for prediction requests

---

## 11. ADDITIONAL QUESTIONS

### Q25: What is the difference between classification and regression?
**Answer:** Classification predicts discrete categories (like Success/Failure), while regression predicts continuous values (like house prices). Since we're predicting landing success (0 or 1), it's a classification problem.

### Q26: Why is Random Forest called an "ensemble" method?
**Answer:** Random Forest is called an ensemble method because it combines multiple decision trees (typically 100 trees) to make predictions. Each tree is trained on a random subset of data (bagging), and the final prediction is made by majority voting across all trees.

### Q27: What is the purpose of the `stratify` parameter in train_test_split?
**Answer:** The stratify parameter ensures that the class distribution in the training and test sets matches the original dataset. This is especially important for imbalanced datasets like ours (131 success vs 29 failure) to ensure both sets have similar proportions of each class.

### Q28: How does your web interface communicate with the ML model?
**Answer:** The web interface sends input data to the Flask backend via a JSON API call (POST to /api/predict). The backend preprocesses the input, uses the loaded model to make predictions, and returns the result as JSON which is displayed on the frontend.

### Q29: What is the purpose of the admin panel?
**Answer:** The admin panel allows administrators to:
- View all registered users
- Delete users
- Change user roles (admin/user)
- Add new launch records to the dataset
- Delete launch records from the dataset
- View dataset statistics

### Q30: How do you ensure the security of user passwords?
**Answer:** Passwords are hashed using PBKDF2-SHA256 algorithm via Werkzeug's `generate_password_hash()` function before storing in the database. When logging in, we use `check_password_hash()` to verify the input password against the stored hash.

---

## 12. TARGET AUDIENCE & USE CASES

### Q31: Who would use your project and why?

**Answer:** My project can be used by several target groups:

**1. Space Agencies (NASA, ESA, ISRO, etc.)**
- To analyze and predict landing success rates for their own reusable rocket programs
- For mission planning and risk assessment
- To make data-driven decisions about payload assignments and launch schedules

**2. Commercial Space Companies (Blue Origin, SpaceX internal teams, Rocket Lab)**
- For pre-launch prediction and confidence assessment
- To optimize payload distribution across missions
- For booster reuse planning and scheduling

**3. Aerospace Researchers & Students**
- For learning machine learning applications in aerospace
- For studying patterns in rocket landing success
- As a baseline for more complex prediction models

**4. Insurance Companies**
- To assess risk levels for space missions
- For premium calculation of launch insurance

**5. Investment Firms**
- To evaluate SpaceX performance and reliability
- For risk assessment before investing in space companies

**6. Space Enthusiasts & Media**
- To understand launch success probabilities
- For educational purposes about space missions

### Q32: What is the real-world application of your project?

**Answer:** The real-world application includes:

1. **Mission Planning** - Helps mission planners decide whether to proceed with a launch based on predicted success probability
2. **Risk Assessment** - Provides quantitative risk analysis for stakeholders
3. **Resource Optimization** - Helps in deciding whether to use new or reused boosters
4. **Payload Planning** - Assists in determining optimal payload mass for different orbit types
5. **Decision Support** - Acts as a decision support tool for launch directors

### Q33: What is the business value of your project?

**Answer:**
- **Cost Reduction:** Successful booster landings save millions of dollars in rocket costs
- **Risk Mitigation:** Early identification of high-risk scenarios
- **Data-Driven Decisions:** Removes guesswork from launch decisions
- **Learning Tool:** Demonstrates ML applications in aerospace industry
- **Foundation:** Can be extended to predict other space mission outcomes

### Q34: How is your project different from existing solutions?

**Answer:**
- Simple, user-friendly web interface
- Open-source and customizable
- Specifically focused on Falcon 9 landings
- Combines ML predictions with user management
- Easy to deploy and use without ML expertise

---



