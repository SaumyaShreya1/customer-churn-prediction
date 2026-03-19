# Customer Churn Prediction

This project is a customer churn prediction application built using Streamlit. It allows users to input customer data and predict whether a customer is likely to churn or stay based on a pre-trained machine learning model.

## Project Structure

- `app.py`: The main application code that provides the user interface and handles predictions.
- `model.pkl`: A serialized version of the trained machine learning model used for predicting customer churn.
- `features.pkl`: A list of features used by the model for making predictions.
- `requirements.txt`: A list of Python dependencies required to run the application.
- `README.md`: Documentation for the project.

## Setup Instructions

1. Clone the repository:
   ```
   git clone https://github.com/SaumyaShreya1/customer-churn-prediction.git
   cd customer-churn-prediction
   ```

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Run the application:
   ```
   streamlit run app.py
   ```

## Usage

- Open the application in your web browser.
- Input the required customer data, including age, total charges, and payment method.
- Click on the "Predict" button to see whether the customer is likely to churn or stay.

## License

This project is licensed under the MIT License.