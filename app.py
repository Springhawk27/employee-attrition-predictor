import gradio as gr
import pandas as pd
import pickle
import numpy as np

# Load the model
with open("hr_employee_attrition_model.pkl", "rb") as f:
    model = pickle.load(f)

# Prediction function
def predict_attrition(age, business_travel, daily_rate, department, distance_from_home,
                      education, education_field, environment_satisfaction, gender,
                      hourly_rate, job_involvement, job_level, job_role, job_satisfaction,
                      marital_status, monthly_income, monthly_rate, num_companies_worked, overtime,
                      percent_salary_hike, performance_rating, relationship_satisfaction,
                      total_working_years, training_times_last_year, work_life_balance,
                      years_at_company, years_in_current_role, years_since_last_promotion,
                      years_with_curr_manager, stock_option_level):  # <--- added here
    
    input_dict = {
        "Age": age,
        "BusinessTravel": business_travel,
        "DailyRate": daily_rate,
        "Department": department,
        "DistanceFromHome": distance_from_home,
        "Education": education,
        "EducationField": education_field,
        "EnvironmentSatisfaction": environment_satisfaction,
        "Gender": gender,
        "HourlyRate": hourly_rate,
        "JobInvolvement": job_involvement,
        "JobLevel": job_level,
        "JobRole": job_role,
        "JobSatisfaction": job_satisfaction,
        "MaritalStatus": marital_status,
        "MonthlyIncome": monthly_income,
        "MonthlyRate": monthly_rate,
        "NumCompaniesWorked": num_companies_worked,
        "OverTime": overtime,
        "PercentSalaryHike": percent_salary_hike,
        "PerformanceRating": performance_rating,
        "RelationshipSatisfaction": relationship_satisfaction,
        "TotalWorkingYears": total_working_years,
        "TrainingTimesLastYear": training_times_last_year,
        "WorkLifeBalance": work_life_balance,
        "YearsAtCompany": years_at_company,
        "YearsInCurrentRole": years_in_current_role,
        "YearsSinceLastPromotion": years_since_last_promotion,
        "YearsWithCurrManager": years_with_curr_manager,
        "StockOptionLevel": stock_option_level  
    }
    
    input_df = pd.DataFrame([input_dict])
    
    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]
    
    return f"Attrition Prediction: {'Yes' if pred==1 else 'No'} (Probability: {proba:.2f})"

# Define inputs
inputs = [
    gr.Number(label="Age", value=30),
    gr.Dropdown(['Travel_Rarely','Travel_Frequently','Non-Travel'], label="Business Travel"),
    gr.Number(label="Daily Rate", value=1000),
    gr.Dropdown(['Sales','Research & Development','Human Resources'], label="Department"),
    gr.Number(label="Distance From Home", value=10),
    gr.Number(label="Education", value=3),
    gr.Dropdown(['Life Sciences','Medical','Marketing','Technical Degree','Other','Human Resources'], label="Education Field"),
    gr.Number(label="Environment Satisfaction", value=3),
    gr.Radio(['Male','Female'], label="Gender"),
    gr.Number(label="Hourly Rate", value=50),
    gr.Number(label="Job Involvement", value=3),
    gr.Number(label="Job Level", value=2),
    gr.Dropdown(
        [
            'Sales Executive', 'Research Scientist', 'Laboratory Technician',
            'Manufacturing Director', 'Healthcare Representative',
            'Manager', 'Sales Representative', 'Research Director',
            'Human Resources'
        ],
        label="Job Role"
    ),
    gr.Number(label="Job Satisfaction", value=3),
    gr.Dropdown(['Single','Married','Divorced'], label="Marital Status"),
    gr.Number(label="Monthly Income", value=5000),
    gr.Number(label="Monthly Rate", value=5000),  # Added
    gr.Number(label="Num Companies Worked", value=1),
    gr.Radio(['Yes','No'], label="OverTime"),
    gr.Number(label="Percent Salary Hike", value=15),
    gr.Number(label="Performance Rating", value=3),
    gr.Number(label="Relationship Satisfaction", value=3),
    gr.Number(label="Total Working Years", value=5),
    gr.Number(label="Training Times Last Year", value=2),
    gr.Number(label="Work Life Balance", value=3),
    gr.Number(label="Years At Company", value=5),
    gr.Number(label="Years In Current Role", value=3),
    gr.Number(label="Years Since Last Promotion", value=1),
    gr.Number(label="Years With Current Manager", value=3),
    gr.Number(label="Stock Option Level (0=None, 3=High)", value=0),

]

app = gr.Interface(fn=predict_attrition, inputs=inputs, outputs="text", title="Employee Attrition Predictor")
app.launch(share=False)
