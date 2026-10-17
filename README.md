\# An Intelligent Financial Fraud Detection System using Deep Learning



\## Project Overview

This project is a web-based financial fraud detection system developed using Python, Machine Learning, Deep Learning, and Flask. It helps identify suspicious financial transactions, fraudulent messages and links, and potential scam calls.



The system uses custom datasets and trained prediction models to assess fraud risks.



\## Main Modules

1\. \*\*Transaction Fraud Detection:\*\* Analyzes transaction details using a trained Deep Learning model.

2\. \*\*Message \& Link Fraud Detection:\*\* Analyzes submitted messages and URLs using TF-IDF and Logistic Regression.

3\. \*\*Scam Call Fraud Detection:\*\* Evaluates suspicious call indicators using Random Forest.



\## Technologies Used

\- Python

\- Flask

\- TensorFlow / Keras

\- Scikit-learn

\- Pandas and NumPy

\- SHAP

\- PyTorch (GNN experimentation)

\- SQLite

\- HTML and CSS



\## Features

\- User Login and Logout

\- Fraud Risk Prediction

\- Three Fraud Detection Modules

\- Dashboard Statistics

\- Prediction History

\- Custom Dataset-Based Model Training



\## Project Structure

\- `Dataset/` – Custom datasets

\- `Notebooks/` – Model development and evaluation

\- `Models/` – Saved trained models and preprocessing objects

\- `Web\_Application/` – Flask application and interface

\- `Database/` – Local SQLite database location

\- `Screenshots/` – Application screenshots and model outputs

\- `Documentation/` – Project reports and diagrams



\## Running the Application

1\. Install Python and the required dependencies.

2\. Open Command Prompt in the `Web\_Application` folder.

3\. Install dependencies using `pip install -r requirements.txt`.

4\. Ensure the required trained model files are available in their respective folders.

5\. Run `python app.py`.

6\. Open `http://127.0.0.1:5000` in a browser.



\## Limitations

This is an academic prototype that assesses manually submitted inputs. It does not automatically monitor real banking transactions, messages, or phone calls.



\## Conclusion

The project demonstrates how Machine Learning and Deep Learning can be integrated into a web application to support fraud-risk assessment across different types of suspicious activity.

