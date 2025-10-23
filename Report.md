# AI-Driven Bitcoin Price Direction Prediction

## 1. Introduction
This project builds an AI model to predict the **direction of Bitcoin's next-day price** (Up or Down), rather than its exact value.  

By focusing on **directional movement**, the model avoids the difficulty of precise price forecasting while still providing actionable signals for trading. The workflow involved:

1. **Data Preparation:** Cleaning historical Bitcoin data.  
2. **Feature Engineering:** Creating meaningful features from past prices, volume, and market metrics.  
3. **Modeling & Evaluation:** Training and assessing a predictive model.  

---

## 2. Methodology

### 2.1 Data Cleaning & Preparation
We processed raw historical Bitcoin data to ensure consistency:

- Loaded the CSV and converted datetime and numeric columns into usable formats.  
- Sorted data chronologically to respect time-ordering for prediction.  
- Removed duplicates and rows missing key information (like closing prices).  

### 2.2 Feature Engineering
Features were derived **solely from past data** to give the model context:

- **Price Change Metrics:** 1-, 3-, 7-day percentage returns (`ret_1`, `ret_3`, `ret_7`).  
- **Trend Indicators:** Rolling averages of closing price over 3, 7, 14 days (`ma_3`, `ma_7`, `ma_14`) to capture short-term trends.  
- **Volatility Measures:** Rolling standard deviations (`std_3`, `std_7`, `std_14`) to quantify recent fluctuations.  
- **Momentum Indicators:** Differences between current close and prior closes (`momentum_3`, `momentum_7`) to detect directional strength.  
- **Volume & Market Cap Changes:** Percentage changes to account for market activity.  

These features act as “clues” for the model to understand market behavior up to the prediction day.  

### 2.3 Target Variable
- `target = 1` (UP) if tomorrow’s close > today’s, else `0` (DOWN).  
- Computed with `shift(-1)` to create historical labels for supervised learning.  
- **Important:** The model never sees future prices during training; targets are used only for teaching historical patterns.  

---

## 3. Model Training & Evaluation
- **Time-Series Split:** 80% training (earlier data), 20% validation (later data) to simulate realistic future prediction.  
- **Algorithm:** LightGBM, a gradient boosting method optimized for tabular data, with hyperparameters tuned using **Optuna**.  
- **Metric:** Directional Accuracy – measures how often the model correctly predicts price movement.  

---

## 4. Results
- **Directional Accuracy:** 67.53% on the validation set.  
- The model correctly predicted the next-day movement about **two-thirds of the time**, outperforming random guessing (50%).  
- **Feature Importance:** Short-term returns (`ret_1`) and volatility indicators were most influential, suggesting the model relies on recent price behavior and fluctuations.  

---

## 5. Conclusion
This project demonstrates that **careful feature engineering + a robust LightGBM model** can successfully predict Bitcoin price direction.  

- Achieving 67.53% accuracy highlights that historical patterns carry predictive value.  
- This framework can serve as a foundation for more advanced, real-time trading strategies with live data.  

---

## 6. Visualization
*Plot showing actual Bitcoin closing prices vs predicted Up/Down directions on the validation set.*  

![Bitcoin Price Prediction](optuna_tuned_lightgbm_results.png)