import pandas as pd
import numpy as np

np.random.seed(42)

n = 500
employee_ids = [f"EMP{str(i).zfill(3)}" for i in range(1, n+1)]
names = [f"Employee_{i}" for i in range(1, n+1)]
experience = np.random.randint(0, 41, n)
age = experience + np.random.randint(20, 30, n)

education_levels = ['High School', 'Associate', 'Bachelor', 'Master', 'PhD']
education_weights = [0.2, 0.2, 0.35, 0.15, 0.1]
education = np.random.choice(education_levels, n, p=education_weights)

departments = ['IT', 'HR', 'Finance', 'Marketing', 'Sales', 'Operations']
department_weights = [0.25, 0.15, 0.15, 0.15, 0.15, 0.15]
department = np.random.choice(departments, n, p=department_weights)

skills_count = np.random.randint(0, 9, n)

def get_education_bonus(edu):
    bonuses = {'High School': 0, 'Associate': 5000, 'Bachelor': 15000, 'Master': 30000, 'PhD': 50000}
    return bonuses.get(edu, 0)

def get_department_bonus(dept):
    bonuses = {'IT': 15000, 'HR': 5000, 'Finance': 20000, 'Marketing': 10000, 'Sales': 12000, 'Operations': 8000}
    return bonuses.get(dept, 0)

base_salary = 30000
salaries = []
for exp, edu, skill, dept in zip(experience, education, skills_count, department):
    edu_bonus = get_education_bonus(edu)
    dept_bonus = get_department_bonus(dept)
    salary = base_salary + (exp * 2000) + edu_bonus + (skill * 1500) + dept_bonus + np.random.normal(0, 5000)
    salaries.append(max(25000, round(salary, 2)))

df = pd.DataFrame({
    'employee_id': employee_ids,
    'name': names,
    'age': age,
    'years_experience': experience,
    'education': education,
    'department': department,
    'skills_count': skills_count,
    'salary': salaries
})

df.to_csv('employee_salary.csv', index=False)
print(f"Dataset created: {len(df)} employees")
print(df.head())